#!/usr/bin/env python3
"""P7.2 延迟拆账（CPU/stub 基线；不替代 4090 真实 4B 与人工设备的门禁数字）。

从 P7 会话时间轴（timeline.jsonl）计算：
- ASR committed 延迟（相对 VAD speech_end 检测/声学边界）
- 用户说完 → speak 决策、决策 → 代理回合开始
- TTFT（回合开始 → 首 llm_token）、首 tts_text、服务端 TTS 首块/总合成
- 客户端 playback started 与首音频延迟（服务端观测口径）
- 打断/护栏：用户开口 → bargein 记录、用户开口 → 播放停止（客户端上报）
输出 p50/p95 与每个会话的明细，附 JSON 便于后续 4090/人工复测复用。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/p7_latency_report.py \
      --root .cache/p7/sessions --include 'smoke-*' --latest-per-scenario \
      --metrics reports/p7_latency_cpu_metrics.json \
      --report reports/p7_latency_cpu_report.md
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.gate import percentile  # noqa: E402
from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402

METRIC_DESCRIPTIONS: dict[str, str] = {
    "asr_commit_after_speech_end_detect_ms": "VAD speech_end 检测 → ASR committed 投递（含 ASR 转写/排队）",
    "asr_commit_after_speech_end_event_ms": "真实声学说完（event_t_ms）→ ASR committed 投递",
    "speech_end_to_speak_decision_event_ms": "真实声学说完（event_t_ms）→ speak 决策",
    "speech_end_to_speak_decision_detect_ms": "VAD speech_end 检测 → speak 决策",
    "decision_to_turn_start_ms": "speak 决策 → agent_turn_start",
    "ttft_ms": "agent_turn_start → 首 llm_token",
    "ttft_ms_first_turn_ms": "同会话第 1 轮 TTFT（旧版 4B 含模型加载；启动预加载+warmup 后应接近热态）",
    "ttft_ms_after_first_turn_ms": "同会话第 2 轮起 TTFT（模型已加载/预热；4B 热 TTFT）",
    "first_tts_text_ms": "agent_turn_start → 首 tts_text",
    "first_tts_text_ms_after_first_turn_ms": "同会话第 2 轮起首 tts_text（热态）",
    "first_tts_chunk_ms": "agent_turn_start → 首服务端 TTS chunk（含合成/重采样）",
    "tts_total_ms": "首 tts_request → 末 tts_done（服务端 TTS 总合成）",
    "playback_started_ms": "agent_turn_start → 首 playback_event started（服务端观测）",
    "speech_end_detect_to_first_audio_ms": "VAD speech_end 检测（墙钟 detect_t；duplex 已含约 300ms 尾静默）→ 首 playback started（墙钟口径，不受音频采样时钟漂移影响）",
    "ptt_release_to_first_audio_ms": "PTT 用户释放（client_event audio_end，墙钟）→ 首 playback started（仅 ptt 会话）",
    "first_audio_after_speech_end_event_ms": "真实声学说完（event_t_ms 音频采样时钟）→ 首 playback started（服务端观测；跨时钟相减，双工漂移下会失真，勿作墙钟结论）",
    "first_audio_after_speech_end_event_ms_after_first_turn_ms": "同会话第 2 轮起 真实声学说完 → 首 playback started（热态）",
    "turn_duration_ms": "agent_turn_start → agent_turn_end",
    "turn_duration_ms_after_first_turn_ms": "同会话第 2 轮起回合时长（热态）",
    "bargein_after_speech_start_event_ms": "用户开口（声学 event_t_ms）→ bargein 记录",
    "bargein_after_speech_start_detect_ms": "用户开口（VAD 检测）→ bargein 记录",
    "playback_stop_after_speech_start_detect_ms": "用户开口（VAD 检测）→ playback stopped（客户端上报，服务端接收时间）",
}

_SCENARIO_RE = re.compile(r"^(.*?)-\d{8}-\d{6}")


def scenario_of(session_id: str) -> str:
    m = _SCENARIO_RE.match(str(session_id))
    return m.group(1) if m else str(session_id)


def _first(records: list[dict[str, Any]], *, after: int | None = None, before: int | None = None,
           **match: Any) -> dict[str, Any] | None:
    for r in records:
        t = int(r.get("t_ms", -1))
        if after is not None and t < after:
            continue
        if before is not None and t > before:
            continue
        if all(r.get(k) == v for k, v in match.items()):
            return r
    return None


def _turns(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    starts = [r for r in records if r.get("type") == "agent_turn_start"]
    ends = [r for r in records if r.get("type") == "agent_turn_end"]
    turns: list[dict[str, Any]] = []
    for st in starts:
        tid = st.get("turn_id")
        end = next((e for e in ends if e.get("turn_id") == tid and int(e["t_ms"]) >= int(st["t_ms"])), None)
        turns.append({"turn_id": tid, "start": st, "end": end, "status": (end or {}).get("status", "incomplete")})
    return turns


def analyze_session(path: str | Path) -> dict[str, Any]:
    """读取一个会话时间轴，返回会话元数据 + 每回合/每消费事件延迟明细。"""
    p = Path(path)
    timeline_path = p / "timeline.jsonl" if p.is_dir() else p
    session_dir = timeline_path.parent
    records = load_timeline(timeline_path)
    verified, verify_msg = verify_timeline(records)
    start = next((r for r in records if r.get("type") == "session_start"), {})
    session_id = str(start.get("session_id") or session_dir.name)
    session: dict[str, Any] = {
        "session_id": session_id,
        "scenario": scenario_of(session_id),
        "timeline": str(timeline_path),
        "mode": start.get("mode"),
        "policy": start.get("policy"),
        "vad": start.get("vad"),
        "asr": start.get("asr"),
        "llm": start.get("llm"),
        "tts_mode": start.get("tts_mode"),
        "n_records": len(records),
        "timeline_verified": verified,
        "timeline_verify_message": verify_msg,
        "log_hash": records[-1].get("log_hash") if records else None,
        "n_decisions": sum(1 for r in records if r.get("type") == "decision"),
        "n_turns": 0,
        "n_bargein": 0,
        "n_guard_yields": 0,
        "n_user_speech_starts": 0,
        "bargein_sources": {},
        "turn_status": {},
        "metrics": {},
        "turns": [],
    }
    values: dict[str, list[float]] = {}

    def add(metric: str, value: float | int | None) -> None:
        if value is None:
            return
        values.setdefault(metric, []).append(float(value))

    vad_ends = [r for r in records if r.get("type") == "vad" and r.get("kind") == "speech_end"]
    vad_starts = [r for r in records if r.get("type") == "vad" and r.get("kind") == "speech_start"]
    session["n_user_speech_starts"] = len(vad_starts)

    # ASR committed 延迟（按每次语音段）
    for c in [r for r in records if r.get("type") == "asr_committed"]:
        prev_end = [v for v in vad_ends if int(v.get("detect_t_ms", v["t_ms"])) <= int(c["t_ms"])]
        if prev_end:
            v = max(prev_end, key=lambda x: int(x["t_ms"]))
            add("asr_commit_after_speech_end_detect_ms", int(c["t_ms"]) - int(v.get("detect_t_ms", v["t_ms"])))
            add("asr_commit_after_speech_end_event_ms", int(c["t_ms"]) - int(v.get("event_t_ms", v["t_ms"])))

    turns = _turns(records)
    session["n_turns"] = len(turns)
    for turn_index, turn in enumerate(turns):
        st, end = turn["start"], turn["end"]
        t0 = int(st["t_ms"])
        session["turn_status"][turn["status"]] = session["turn_status"].get(turn["status"], 0) + 1
        tid = turn["turn_id"]
        tm: dict[str, float] = {}
        # 触发该回合的 speak 决策（优先非 speaking 的决策；退而取最近 speak）
        speak_decisions = [
            d for d in records
            if d.get("type") == "decision" and d.get("action") == "speak"
            and int(d["t_ms"]) <= t0
            and (d.get("state_before") != "speaking" or int(d["t_ms"]) == t0)
        ]
        dec = max(speak_decisions, key=lambda d: int(d["t_ms"])) if speak_decisions else None
        prev_ends = [v for v in vad_ends if int(v.get("detect_t_ms", v["t_ms"])) <= (int(dec["t_ms"]) if dec else t0)]
        vs_end = max(prev_ends, key=lambda x: int(x["t_ms"])) if prev_ends else None
        if dec is not None:
            tm["decision_to_turn_start_ms"] = t0 - int(dec["t_ms"])
            add("decision_to_turn_start_ms", tm["decision_to_turn_start_ms"])
            if vs_end is not None:
                tm["speech_end_to_speak_decision_event_ms"] = int(dec["t_ms"]) - int(vs_end.get("event_t_ms", vs_end["t_ms"]))
                tm["speech_end_to_speak_decision_detect_ms"] = int(dec["t_ms"]) - int(vs_end.get("detect_t_ms", vs_end["t_ms"]))
                add("speech_end_to_speak_decision_event_ms", tm["speech_end_to_speak_decision_event_ms"])
                add("speech_end_to_speak_decision_detect_ms", tm["speech_end_to_speak_decision_detect_ms"])
        # LLM / TTS / 播放（限定 turn_id）
        tok = _first(records, after=t0, type="llm_token", turn_id=tid)
        if tok is not None:
            tm["ttft_ms"] = int(tok["t_ms"]) - t0
            add("ttft_ms", tm["ttft_ms"])
            if turn_index == 0:
                add("ttft_ms_first_turn_ms", tm["ttft_ms"])
            else:
                add("ttft_ms_after_first_turn_ms", tm["ttft_ms"])
        tts_text = _first(records, after=t0, type="tts_text", turn_id=tid)
        if tts_text is not None:
            tm["first_tts_text_ms"] = int(tts_text["t_ms"]) - t0
            add("first_tts_text_ms", tm["first_tts_text_ms"])
            if turn_index >= 1:
                add("first_tts_text_ms_after_first_turn_ms", tm["first_tts_text_ms"])
        chunk = _first(records, after=t0, type="tts_chunk", turn_id=tid)
        if chunk is not None:
            tm["first_tts_chunk_ms"] = int(chunk["t_ms"]) - t0
            add("first_tts_chunk_ms", tm["first_tts_chunk_ms"])
        reqs = [r for r in records if r.get("type") == "tts_request" and r.get("turn_id") == tid]
        dones = [r for r in records if r.get("type") == "tts_done" and r.get("turn_id") == tid]
        if reqs and dones:
            tm["tts_total_ms"] = int(dones[-1]["t_ms"]) - int(reqs[0]["t_ms"])
            add("tts_total_ms", tm["tts_total_ms"])
        play = _first(records, after=t0, type="playback_event", event="started", turn_id=tid)
        if play is None:
            play = _first(records, after=t0, type="playback_event", event="started")
        if play is not None:
            tm["playback_started_ms"] = int(play["t_ms"]) - t0
            add("playback_started_ms", tm["playback_started_ms"])
            if vs_end is not None:
                tm["first_audio_after_speech_end_event_ms"] = int(play["t_ms"]) - int(vs_end.get("event_t_ms", vs_end["t_ms"]))
                add("first_audio_after_speech_end_event_ms", tm["first_audio_after_speech_end_event_ms"])
                if turn_index >= 1:
                    add("first_audio_after_speech_end_event_ms_after_first_turn_ms",
                        tm["first_audio_after_speech_end_event_ms"])
                # 墙钟口径：VAD detect_t 与 playback t_ms 同为服务端墙钟（不受 event_t 采样时钟漂移影响）
                tm["speech_end_detect_to_first_audio_ms"] = int(play["t_ms"]) - int(vs_end.get("detect_t_ms", vs_end["t_ms"]))
                add("speech_end_detect_to_first_audio_ms", tm["speech_end_detect_to_first_audio_ms"])
            if session["mode"] == "ptt":
                releases = [
                    r for r in records
                    if r.get("type") == "client_event" and r.get("event") == "audio_end"
                    and int(r.get("t_ms", -1)) <= t0
                ]
                if releases:
                    rel = max(releases, key=lambda x: int(x["t_ms"]))
                    tm["ptt_release_to_first_audio_ms"] = int(play["t_ms"]) - int(rel["t_ms"])
                    add("ptt_release_to_first_audio_ms", tm["ptt_release_to_first_audio_ms"])
        if end is not None:
            tm["turn_duration_ms"] = int(end["t_ms"]) - t0
            add("turn_duration_ms", tm["turn_duration_ms"])
            if turn_index >= 1:
                add("turn_duration_ms_after_first_turn_ms", tm["turn_duration_ms"])
        session["turns"].append({"turn_id": tid, "status": turn["status"], **{k: round(v, 1) if isinstance(v, float) else v for k, v in tm.items()}})

    # 打断/护栏
    bargeins = [r for r in records if r.get("type") == "bargein"]
    session["n_bargein"] = len(bargeins)
    session["n_guard_yields"] = sum(
        1 for r in records
        if r.get("type") == "decision" and r.get("fallback_reason") == "sustained_user_speech"
    )
    for b in bargeins:
        source = str(b.get("source") or "unknown")
        session["bargein_sources"][source] = session["bargein_sources"].get(source, 0) + 1
        if not b.get("user_speaking"):
            # 客户端“停止播放”按钮等非语音打断：没有“用户开口→停播”的延迟含义
            continue
        t = int(b["t_ms"])
        prev_starts = [s for s in vad_starts if int(s.get("detect_t_ms", s["t_ms"])) <= t]
        if prev_starts:
            vs = max(prev_starts, key=lambda x: int(x["t_ms"]))
            add("bargein_after_speech_start_event_ms", t - int(vs.get("event_t_ms", vs["t_ms"])))
            add("bargein_after_speech_start_detect_ms", t - int(vs.get("detect_t_ms", vs["t_ms"])))
            stopped = _first(records, after=t, type="playback_event", event="stopped")
            if stopped is not None:
                add("playback_stop_after_speech_start_detect_ms",
                    int(stopped["t_ms"]) - int(vs.get("detect_t_ms", vs["t_ms"])))
    session["metrics"] = {k: [round(x, 1) for x in v] for k, v in values.items()}
    return session


def aggregate(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    values: dict[str, list[float]] = {}
    for s in sessions:
        for k, vals in s.get("metrics", {}).items():
            values.setdefault(k, []).extend(float(v) for v in vals)
    out: dict[str, Any] = {"n_sessions": len(sessions), "metrics": {}}
    for k in METRIC_DESCRIPTIONS:
        vals = values.get(k, [])
        if not vals:
            continue
        out["metrics"][k] = {
            "n": len(vals),
            "p50": round(percentile(vals, 0.5), 1),
            "p95": round(percentile(vals, 0.95), 1),
            "min": round(min(vals), 1),
            "max": round(max(vals), 1),
            "mean": round(sum(vals) / len(vals), 1),
            "description": METRIC_DESCRIPTIONS[k],
        }
    out["totals"] = {
        "turns": sum(s["n_turns"] for s in sessions),
        "bargein": sum(s["n_bargein"] for s in sessions),
        "guard_yields": sum(s["n_guard_yields"] for s in sessions),
        "user_speech_starts": sum(s["n_user_speech_starts"] for s in sessions),
    }
    return out


def select_sessions(args: argparse.Namespace) -> list[Path]:
    if args.session:
        return [Path(p) for p in args.session]
    root = Path(args.root)
    paths: list[Path] = []
    for name in sorted(glob.glob(str(root / args.include))):
        p = Path(name)
        if (p / "timeline.jsonl").exists():
            paths.append(p)
    if args.latest_per_scenario:
        latest: dict[str, Path] = {}
        for p in paths:
            key = scenario_of(p.name)
            if key not in latest or p.name > latest[key].name:
                latest[key] = p
        paths = sorted(latest.values(), key=lambda x: x.name)
    return paths


def render_report(result: dict[str, Any]) -> str:
    has_4b = any("Qwen3-4B" in str(s.get("llm") or "") for s in result["sessions"])
    title = (
        "# P7.2 延迟拆账报告（4090 Qwen3-4B 自动测量）"
        if has_4b
        else "# P7.2 延迟拆账报告（CPU/stub 基线，自动生成）"
    )
    lines = [title, ""]
    lines.append("> 生成：%s；会话数：%d" % (result["created_at"], len(result["sessions"])))
    if has_4b:
        lines.append("> **口径**：本报告来自 4090 上 Qwen3-4B 自动测量（`llm_local`，stub VAD/ASR + 浏览器 TTS 协议）；"
                     "用于 P7.2 4B 冷/热 TTFT 初值；真实麦克风/扬声器的播放/打断、更多样本与最终门禁仍待补测。"
                     "所有延迟为毫秒；playback 为服务端观测（客户端上报到达服务端的时间），非客户端精确波形时刻。")
    else:
        lines.append("> **口径**：本报告由所选会话时间轴自动生成（可为自动冒烟或真实设备会话，按 `--include`/`--session` 决定），不是 P7.2 正式门禁数字；"
                     "最终数字需 4090 上的 Qwen3-4B（可选 P5 LoRA）、真实麦克风/扬声器与人工验收后补测。"
                     "所有延迟为毫秒；playback 为服务端观测（浏览器上报到达服务端的时间），非客户端精确波形时刻。")
    lines.append("")
    lines.append("## 会话清单")
    lines.append("")
    lines.append("| 场景 | mode | policy | vad/asr/llm/tts | 回合 | bargein | 护栏让出 | 时间轴 | log_hash |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in result["sessions"]:
        lines.append("| %s | %s | %s | %s/%s/%s/%s | %d | %d | %d | %s | %s |" % (
            s["scenario"], s["mode"], s["policy"], s["vad"], s["asr"], s["llm"], s["tts_mode"],
            s["n_turns"], s["n_bargein"], s["n_guard_yields"],
            "通过" if s["timeline_verified"] else "未通过",
            str(s.get("log_hash") or "-")[:16] + "…",
        ))
    lines.append("")
    agg = result["aggregate"]
    lines.append("## 延迟拆账（跨会话，n / p50 / p95 / min / max）")
    lines.append("")
    llm_loads = [s.get("llm_load_ms") for s in result["sessions"] if s.get("llm_load_ms") is not None]
    llm_warmups = [s.get("llm_warmup_ms") for s in result["sessions"] if s.get("llm_warmup_ms") is not None]
    if llm_warmups:
        lines.append("- 服务端启动 warmup（`/health.llm_warmup_ms`）：n=%d，p50=%.0fms / p95=%.0fms / max=%.0fms（首轮一次性 kernel/warmup 开销已移出 TTFT）。" % (
            len(llm_warmups), percentile([float(x) for x in llm_warmups], 0.5),
            percentile([float(x) for x in llm_warmups], 0.95), max(float(x) for x in llm_warmups)))
    if llm_loads:
        lines.append("- 服务端启动预加载（`/health.llm_load_ms`）：n=%d，p50=%.0fms / p95=%.0fms / max=%.0fms（模型加载不计入会话 TTFT）。" % (
            len(llm_loads), percentile([float(x) for x in llm_loads], 0.5),
            percentile([float(x) for x in llm_loads], 0.95), max(float(x) for x in llm_loads)))
    if llm_loads or llm_warmups:
        lines.append("")
    lines.append("| 指标 | n | p50 | p95 | min | max | 说明 |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, m in agg["metrics"].items():
        lines.append("| %s | %d | %.1f | %.1f | %.1f | %.1f | %s |" % (
            k, m["n"], m["p50"], m["p95"], m["min"], m["max"], m["description"]))
    lines.append("")
    totals = agg["totals"]
    lines.append("## 打断/护栏统计")
    lines.append("")
    lines.append("- 回合总数：%d；bargein 记录：%d（来源：%s）；护栏让出（sustained_user_speech）：%d；用户 VAD speech_start：%d。" % (
        totals["turns"], totals["bargein"],
        json.dumps({k: sum(s["bargein_sources"].get(k, 0) for s in result["sessions"]) for k in sorted({k for s in result["sessions"] for k in s["bargein_sources"]})}, ensure_ascii=False),
        totals["guard_yields"], totals["user_speech_starts"]))
    lines.append("- 说明：自动场景里的 bargein 主要来自客户端停止按钮（`source=client`）；策略触发的打断/护栏由单测与人工验收覆盖，"
                 "P7.2 需用脚本化模拟用户补 N 次样本并统计误打断率（当前无标签真值，不做“误打断率”结论）。")
    lines.append("")
    lines.append("## 解读与边界")
    lines.append("")
    lines.append("- `stub_ptt` / `multi_turn` / `duplex_cancel` 的 LLM/TTS 均为 stub，TTFT/TTS 数值只反映协议与脚本延迟，不代表 4B/Piper 真实性能。")
    lines.append("- `real` 使用 Silero VAD + faster-whisper base(CPU)：`asr_commit_*` 与 `speech_end_to_speak_decision_*` 反映本机 CPU 的 ASR 延迟；GPU 上需用 4B + 模型重测。")
    lines.append("- `llm_local` 使用 `.cache/tiny_qwen3`（随机权重 tiny 模型，仅验证 Transformers 流式适配器/取消/服务端集成；其 TTFT/输出不具语义质量，4B 在 4090 用同一 `llm_local` 场景 + `--llm-device cuda --llm-dtype bfloat16` 复测）。")
    if has_4b:
        if llm_loads:
            lines.append("- 4B 服务端已启用启动预加载（`/health.llm_load_ms` 见会话元数据）：模型加载不在 TTFT 内；`ttft_ms_first_turn_ms` 与 `ttft_ms_after_first_turn_ms` 都应为热态（首轮若仍偏高，可能是首次 kernel/warmup 开销，保留服务端 warmup）。")
        else:
            lines.append("- 4B 测量脚本每个会话跑 2 轮：`ttft_ms` 同时包含第 1 轮（旧版可能含 4B 模型首次加载）与第 2 轮；**`ttft_ms_after_first_turn_ms` 是模型已加载后的热 TTFT**；旧版模型加载/冷启动时间 = 第 1 轮 TTFT − 同会话热 TTFT，需在 P7.2 报告中单列。")
    if has_4b and "ttft_ms_after_first_turn_ms" not in agg["metrics"]:
        lines.append("- 注意：本报告的 4B 会话没有 `ttft_ms_after_first_turn_ms`（旧版 1 轮测量），`ttft_ms` 含 4B 模型首次加载；请用 `--llm-turns 2`（`run_p7_4b_measure.sh` 默认）复测得到热 TTFT。")
    lines.append("- `tts_piper` 反映本机 CPU Piper 合成（22.05k→16k 重采样、40ms 分块）；`playback_position` 已验证 0ms 偏差（见对齐报告）。")
    lines.append("- `playback_started`/`first_audio_after_speech_end_event_ms` 的首播时刻由客户端 playback_event 上报；在自动脚本里是立即回执，真实浏览器/扬声器的实际首音频延迟需人工验收时另行测量并在 P7.2 报告中标注。")
    lines.append("- **时钟口径注意**：`*_after_speech_end_event_ms` / `first_audio_after_speech_end_event_ms` 等以 `event_t_ms`（音频采样时钟）为起点再与墙钟事件相减；双工会话的采样时钟/墙钟会漂移（可达秒级），数值可能明显偏高/偏低，**不能直接当墙钟延迟**。墙钟口径请用 `speech_end_to_speak_decision_detect_ms`、`playback_started_ms`，或用墙钟事件（VAD `detect_t_ms` → 首 `playback started`）另算。")
    lines.append("- 打断响应（停播）在真实设备上应以客户端播放停止时刻为准；本报告的服务端观测值只作 CPU/协议基线。")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("RUN_REAL=1 bash scripts/run_p7_smoke.sh      # 生成 smoke-* 会话")
    lines.append("P7_SKIP_SMOKE=1 bash scripts/run_p7_latency.sh")
    lines.append("# 或指定会话：")
    lines.append("PYTHONPATH=.cache/vendor:. python3 tools/p7_latency_report.py --session .cache/p7/sessions/<id>")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7.2 延迟拆账（会话时间轴）")
    ap.add_argument("--root", default=str(ROOT / ".cache" / "p7" / "sessions"))
    ap.add_argument("--include", default="smoke-*", help="会话目录名 glob（默认 smoke-*，避免混入人工录音会话）")
    ap.add_argument("--session", action="append", default=[], help="指定会话目录或 timeline.jsonl（可多次）")
    ap.add_argument("--latest-per-scenario", action="store_true", help="每个场景只取最新一个会话")
    ap.add_argument("--min-turns", type=int, default=0, help="只统计回合数 >= N 的会话（4B 2 轮测量用 2）")
    ap.add_argument("--llm-contains", default="", help="只统计 llm 名称包含该子串的会话（如 Qwen3-4B）")
    ap.add_argument("--since", default="", help="只统计会话 id 时间戳 >= YYYYmmdd-HHMMSS 的会话（隔离本次测量与旧会话）")
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    paths = select_sessions(args)
    sessions: list[dict[str, Any]] = []
    for p in paths:
        try:
            sessions.append(analyze_session(p))
        except Exception as exc:
            print("跳过 %s: %r" % (p, exc), file=sys.stderr)
    if args.min_turns:
        sessions = [s for s in sessions if int(s.get("n_turns", 0)) >= args.min_turns]
    if args.llm_contains:
        sessions = [s for s in sessions if args.llm_contains in str(s.get("llm") or "")]
    if args.since:
        def _ts(sid: str) -> str:
            import re as _re
            m = _re.search(r"(\d{8}-\d{6})", str(sid))
            return m.group(1) if m else ""
        sessions = [s for s in sessions if _ts(s["session_id"]) >= args.since]
    result = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(args.root),
        "include": args.include,
        "latest_per_scenario": bool(args.latest_per_scenario),
        "sessions": sessions,
        "aggregate": aggregate(sessions),
    }
    text = render_report(result)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("会话数:", len(sessions))
    for s in sessions:
        print("  %-24s turns=%d bargein=%d guard=%d verified=%s" % (
            s["scenario"], s["n_turns"], s["n_bargein"], s["n_guard_yields"], s["timeline_verified"]))
    for k, m in result["aggregate"]["metrics"].items():
        print("  %-42s n=%-3d p50=%-7.1f p95=%-7.1f" % (k, m["n"], m["p50"], m["p95"]))
    if args.metrics:
        print("metrics ->", args.metrics)
    if args.report:
        print("report  ->", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
