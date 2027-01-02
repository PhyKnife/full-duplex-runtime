#!/usr/bin/env python3
"""P7.2 真实设备 / 4090 门禁会话证据汇总（只读；不替代正式门禁）。

对给定会话目录输出：组件/UA、AEC 回环、时间轴校验与审计、align（非 strict 与 strict）、
墙钟首音频延迟等指标摘要（JSON + Markdown）。用于 4090 + 真机 P7.2 门禁执行后回收证据。

说明：
- 墙钟首音频优先看 `speech_end_detect_to_first_audio_ms`（VAD detect→首 playback started）与
  `ptt_release_to_first_audio_ms`（PTT audio_end→首音频）；`*_after_speech_end_event_ms` 使用
  event_t（音频采样时钟），双工漂移下会失真，只作诊断。
- align strict 下浏览器 TTS 的 playback_position 为“不适用”→ strict 判未通过，属口径选择；
  服务端 TTS（Piper）场景应要求 strict 通过。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/p7_2_device_evidence.py \
      --session .cache/p7/sessions/<id> [--session ...] \
      --metrics reports/p7_2_device_gate_metrics.json \
      --report reports/p7_2_device_gate_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.audio_session import audit_timeline  # noqa: E402
from runtime.audio.timeline import load_timeline  # noqa: E402
from tools.align_audio_timeline import run as align_run  # noqa: E402
from tools.p7_latency_report import analyze_session  # noqa: E402

WALL_KEYS = [
    "speech_end_detect_to_first_audio_ms",
    "ptt_release_to_first_audio_ms",
    "playback_started_ms",
    "first_tts_chunk_ms",
    "tts_total_ms",
    "ttft_ms",
    "first_tts_text_ms",
    "asr_commit_after_speech_end_detect_ms",
    "speech_end_to_speak_decision_detect_ms",
    "first_audio_after_speech_end_event_ms",
    "bargein_after_speech_start_detect_ms",
]


def _pcts(values: list[Any] | None) -> dict[str, Any] | None:
    vals = sorted(float(v) for v in (values or []))
    if not vals:
        return None

    def q(p: float) -> float:
        if len(vals) == 1:
            return vals[0]
        k = (len(vals) - 1) * p
        f = int(k)
        c = min(f + 1, len(vals) - 1)
        return vals[f] + (vals[c] - vals[f]) * (k - f)

    return {
        "n": len(vals),
        "p50": round(q(0.5), 1),
        "p95": round(q(0.95), 1),
        "min": round(vals[0], 1),
        "max": round(vals[-1], 1),
    }


def summarize_session(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    session_dir = p if p.is_dir() else p.parent
    timeline_path = p / "timeline.jsonl" if p.is_dir() else p
    records = load_timeline(timeline_path)
    start = next((r for r in records if r.get("type") == "session_start"), {})
    end = next((r for r in records if r.get("type") == "session_end"), {})
    align = align_run(session_dir, strict=False)
    align_strict = align_run(session_dir, strict=True)
    audit = audit_timeline(session_dir)
    aec = next((r for r in records if r.get("type") == "aec_result"), None)
    lat = analyze_session(session_dir)
    raw_metrics = {k: list(v) for k, v in (lat.get("metrics") or {}).items() if v}
    checks = {
        c.get("name"): {"status": c.get("status"), "detail": c.get("detail")}
        for c in (align.get("checks") or [])
    }
    return {
        "session_id": lat.get("session_id") or session_dir.name,
        "mode": start.get("mode"),
        "policy": start.get("policy"),
        "vad": start.get("vad"),
        "asr": start.get("asr"),
        "llm": start.get("llm"),
        "tts_mode": start.get("tts_mode"),
        "client_ua": (start.get("client") or {}).get("ua"),
        "log_hash": end.get("log_hash"),
        "n_records": len(records),
        "n_turns": lat.get("n_turns"),
        "turn_status": lat.get("turn_status"),
        "n_bargein": lat.get("n_bargein"),
        "n_guard_yields": lat.get("n_guard_yields"),
        "timeline_verified": lat.get("timeline_verified"),
        "aec": None if aec is None else {
            k: aec.get(k) for k in ("passed", "corr_max", "lag_ms", "echo_ratio", "bargein_allowed")
        },
        "align_status": align.get("status"),
        "align_strict_status": align_strict.get("status"),
        "align_checks": checks,
        "audit_ok": bool(audit.get("ok")),
        "audit_errors": audit.get("errors", [])[:5],
        "metric_values": raw_metrics,
        "metrics": {k: _pcts(v) for k, v in raw_metrics.items() if v},
    }


def aggregate(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    values: dict[str, list[float]] = {}
    for s in sessions:
        for k, vals in (s.get("metric_values") or {}).items():
            values.setdefault(k, []).extend(vals)
    return {
        "n_sessions": len(sessions),
        "n_turns": sum(int(s.get("n_turns") or 0) for s in sessions),
        "totals": {
            "bargein": sum(int(s.get("n_bargein") or 0) for s in sessions),
            "guard_yields": sum(int(s.get("n_guard_yields") or 0) for s in sessions),
        },
        "metrics": {k: _pcts(v) for k, v in sorted(values.items()) if v},
    }


def _components(s: dict[str, Any]) -> str:
    return "%s/%s/%s/%s" % (
        str(s.get("vad") or "-").split("-")[0], str(s.get("asr") or "-").split("-")[0],
        str(s.get("llm") or "-"), str(s.get("tts_mode") or "-"),
    )


def render_report(sessions: list[dict[str, Any]], agg: dict[str, Any], title: str = "") -> str:
    lines = ["# P7.2 真实设备会话证据汇总%s" % (("（%s）" % title) if title else ""), ""]
    lines.append("> 生成：%s；会话数：%d；回合数：%d。**自动汇总，不替代 P7.2 正式门禁结论**。"
                 % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), agg["n_sessions"], agg["n_turns"]))
    lines.append("> 墙钟口径优先看 `speech_end_detect_to_first_audio_ms` / `ptt_release_to_first_audio_ms`；"
                 "`*_after_speech_end_event_ms` 使用音频采样时钟 event_t，双工漂移下会失真，仅作诊断。")
    lines.append("> align strict 对浏览器 TTS 的 `playback_position` 为“不适用”→ strict 未通过属口径；"
                 "服务端 Piper TTS 场景应要求 strict 通过。")
    lines.append("")
    lines.append("## 会话清单")
    lines.append("")
    lines.append("| session_id | mode | vad/asr/llm/tts | 回合 | bargein/护栏让出 | AEC | align | strict | 审计 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in sessions:
        aec = s.get("aec")
        aec_txt = "-" if not aec else ("通过" if aec.get("passed") else "未通过")
        lines.append("| `%s` | %s | %s | %s | %s/%s | %s | %s | %s | %s |" % (
            s.get("session_id"), s.get("mode"), _components(s), s.get("n_turns"),
            s.get("n_bargein"), s.get("n_guard_yields"), aec_txt,
            s.get("align_status"), s.get("align_strict_status"),
            "通过" if s.get("audit_ok") else "未通过"))
    lines.append("")
    lines.append("## 关键指标（跨会话，ms）")
    lines.append("")
    lines.append("| 指标 | n | p50 | p95 | min | max |")
    lines.append("|---|---|---|---|---|---|")
    metrics = agg.get("metrics") or {}
    printed = False
    for key in WALL_KEYS:
        row = metrics.get(key)
        if not row:
            continue
        printed = True
        lines.append("| %s | %d | %s | %s | %s | %s |" % (
            key, row["n"], row["p50"], row["p95"], row["min"], row["max"]))
    if not printed:
        lines.append("（无指标）")
    lines.append("")
    lines.append("## 注意/限制")
    lines.append("")
    used = sorted({k for s in sessions for k in ("vad", "asr", "llm") if "stub" in str(s.get(k) or "")})
    if used:
        lines.append("- 本次会话含 stub 组件：%s；这些数字不是全真实组件的门禁结论。" % ", ".join(used))
    if any(s.get("tts_mode") == "browser" for s in sessions):
        lines.append("- 浏览器 TTS 无服务端 PCM/精确播放位置：`playback_position` 不适用、strict 未通过属口径。")
    lines.append("- 样本量：%d 会话/%d 回合；样本不足时只作方向性/管线证据，不当作统计门禁结论。"
                 % (agg["n_sessions"], agg["n_turns"]))
    lines.append("- 不覆盖真实网络抖动/丢包/WebRTC/真实扬声器听感；需人工/真实网络另行验证。")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=.cache/vendor:. python3 tools/p7_2_device_evidence.py \\")
    lines.append("  --session .cache/p7/sessions/<id> [--session ...] \\")
    lines.append("  --metrics reports/p7_2_device_gate_metrics.json --report reports/p7_2_device_gate_report.md")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7.2 真实设备/4090 门禁会话证据汇总（只读）")
    ap.add_argument("--session", action="append", default=[], help="会话目录（可多次）")
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--title", default="", help="报告标题附加（如“4090+真机 P7.2”）")
    args = ap.parse_args(argv)
    if not args.session:
        ap.error("至少需要一个 --session")
    sessions = [summarize_session(s) for s in args.session]
    agg = aggregate(sessions)
    result = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "title": args.title,
        "sessions": sessions,
        "aggregate": agg,
        "note": "自动汇总；非 P7.2 正式门禁结论。墙钟指标优先；event_t 口径受采样时钟漂移影响。",
    }
    text = render_report(sessions, agg, args.title)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("P7.2 证据汇总：%d 会话 / %d 回合" % (agg["n_sessions"], agg["n_turns"]))
    for s in sessions:
        print("  %-28s mode=%-6s align=%s strict=%s audit=%s AEC=%s" % (
            s["session_id"], s["mode"], s["align_status"], s["align_strict_status"],
            "通过" if s["audit_ok"] else "未通过",
            "-" if not s.get("aec") else ("通过" if s["aec"].get("passed") else "未通过")))
    for key in WALL_KEYS:
        row = (agg.get("metrics") or {}).get(key)
        if row:
            print("  %-42s n=%d p50=%s p95=%s" % (key, row["n"], row["p50"], row["p95"]))
    if args.metrics:
        print("  metrics ->", args.metrics)
    if args.report:
        print("  report  ->", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
