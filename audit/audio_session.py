"""P7.1/P7.2 会话审计：统一时间轴/决策/回合/AEC/取消路径的可审计性抽检。

与 P6 的离线 IR 审计互补：P7 在线日志没有 gold_action（不伪造金标），
本审计校验在线 schema、字段完整性、语义状态哈希、turn/bargein/AEC 一致性、
session_end.log_hash 可复算；默认只审计 smoke-* 自动会话，不读人工录音内容。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.online_ir import online_decision_field_errors, semantic_state_hash  # noqa: E402
from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402
from runtime.events.ir import ACTIONS, IR_VERSION, STATES  # noqa: E402

ALLOWED_TURN_END = frozenset({"completed", "cancelled", "error", "stopped"})
ALLOWED_PLAYBACK_EVENTS = frozenset({"started", "ended", "stopped"})
ALLOWED_VAD = frozenset({"speech_start", "speech_end"})
SESSION_REQUIRED = ("session_id", "mode", "policy", "vad", "asr", "llm", "tts_mode", "ir_version", "bargein_allowed", "aec_ok")


def _scenario(session_id: str) -> str:
    import re

    m = re.match(r"^(.*?)-\d{8}-\d{6}", str(session_id))
    return m.group(1) if m else str(session_id)


def audit_timeline(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    timeline_path = p / "timeline.jsonl" if p.is_dir() else p
    records = load_timeline(timeline_path)
    verified, verify_msg = verify_timeline(records)
    errors: list[str] = []
    if not verified:
        errors.append("时间轴完整性失败: " + verify_msg)
    starts = [r for r in records if r.get("type") == "session_start"]
    ends = [r for r in records if r.get("type") == "session_end"]
    start = starts[0] if starts else {}
    if not starts:
        errors.append("缺少 session_start")
    if len(starts) > 1:
        errors.append("存在多个 session_start")
    if not ends:
        errors.append("缺少 session_end")
    session_id = str(start.get("session_id") or timeline_path.parent.name)
    for k in SESSION_REQUIRED:
        if k not in start:
            errors.append("session_start 缺字段 " + k)
    if start.get("ir_version") not in (None, IR_VERSION):
        errors.append("session_start.ir_version 非法: %r" % (start.get("ir_version"),))
    start_policy = start.get("policy")

    def aec_allowed_before(t: int) -> bool:
        if bool(start.get("bargein_allowed")):
            return True
        return any(
            r.get("type") == "aec_result" and bool(r.get("passed")) and int(r.get("t_ms", 10**18)) <= t
            for r in records
        )

    open_probes: int = 0
    turn_starts: list[dict[str, Any]] = []
    turn_ends: list[dict[str, Any]] = []
    n_decisions = 0
    n_bargein = 0
    n_guard = 0
    for i, rec in enumerate(records):
        typ = rec.get("type")
        t = int(rec.get("t_ms", -1))
        tag = "%s#%s" % (typ, rec.get("seq"))
        if typ == "frame":
            if int(rec.get("n_bytes", 0)) <= 0:
                errors.append(tag + ": n_bytes 必须为正")
        elif typ == "vad":
            if rec.get("kind") not in ALLOWED_VAD:
                errors.append(tag + ": 未知 vad.kind %r" % (rec.get("kind"),))
            for k in ("event_t_ms", "detect_t_ms"):
                if not isinstance(rec.get(k), int):
                    errors.append(tag + ": 缺/非法 " + k)
        elif typ == "asr_committed":
            words = rec.get("words")
            if not isinstance(words, list):
                errors.append(tag + ": words 必须是数组")
            else:
                for w in words:
                    if not isinstance(w, dict) or not isinstance(w.get("start_ms"), int) or not isinstance(w.get("end_ms"), int):
                        errors.append(tag + ": 词时间戳非法 %r" % (w,))
                    elif w["end_ms"] < w["start_ms"]:
                        errors.append(tag + ": 词 end_ms < start_ms")
        elif typ == "decision":
            n_decisions += 1
            errs = online_decision_field_errors(rec)
            for e in errs:
                errors.append(tag + ": " + e)
            if rec.get("state_before") not in STATES:
                errors.append(tag + ": state_before 非法")
            if rec.get("action") not in ACTIONS:
                errors.append(tag + ": action 非法")
            if rec.get("policy") != start_policy and start_policy is not None:
                errors.append(tag + ": policy 与 session_start 不一致")
            ss = rec.get("semantic_state")
            if not isinstance(ss, dict):
                errors.append(tag + ": 缺 semantic_state（无法复算 hash）")
            elif rec.get("semantic_state_hash") != semantic_state_hash(ss):
                errors.append(tag + ": semantic_state_hash 不可复算")
            if rec.get("fallback_reason") == "sustained_user_speech":
                n_guard += 1
        elif typ == "agent_turn_start":
            if not rec.get("turn_id"):
                errors.append(tag + ": 缺 turn_id")
            else:
                turn_starts.append(rec)
        elif typ == "agent_turn_end":
            if not rec.get("turn_id"):
                errors.append(tag + ": 缺 turn_id")
            else:
                turn_ends.append(rec)
            if rec.get("status") not in ALLOWED_TURN_END:
                errors.append(tag + ": status 非法 %r" % (rec.get("status"),))
        elif typ == "playback_event":
            if rec.get("event") not in ALLOWED_PLAYBACK_EVENTS:
                errors.append(tag + ": event 非法 %r" % (rec.get("event"),))
            if not rec.get("turn_id"):
                errors.append(tag + ": 缺 turn_id")
        elif typ == "bargein":
            n_bargein += 1
            if not rec.get("reason") or not rec.get("source"):
                errors.append(tag + ": 缺 reason/source")
            if rec.get("source") == "policy" and not aec_allowed_before(t):
                errors.append(tag + ": policy bargein 发生在 AEC 未通过/未启用时")
            if not rec.get("turn_id"):
                errors.append(tag + ": 缺 turn_id")
        elif typ == "llm_cancel":
            if "dropped_text" not in rec:
                errors.append(tag + ": 缺 dropped_text")
            if not isinstance(rec.get("dropped_chars", 0), int):
                errors.append(tag + ": dropped_chars 非法")
        elif typ == "aec_probe_start":
            open_probes += 1
        elif typ == "aec_result":
            if open_probes <= 0:
                errors.append(tag + ": aec_result 无对应 aec_probe_start")
            else:
                open_probes -= 1
            if not isinstance(rec.get("passed"), bool):
                errors.append(tag + ": passed 必须为 bool")
            if not isinstance(rec.get("bargein_allowed"), bool):
                errors.append(tag + ": bargein_allowed 必须为 bool")
            for k in ("corr_max", "echo_ratio"):
                if k in rec and not isinstance(rec.get(k), (int, float)):
                    errors.append(tag + ": %s 必须为数值" % k)
        elif typ == "state_update":
            for k in ("state_before", "state_next"):
                if rec.get(k) not in STATES:
                    errors.append(tag + ": %s 非法" % k)
        elif typ == "tts_chunk":
            if int(rec.get("n_bytes", 0)) <= 0:
                errors.append(tag + ": n_bytes 必须为正")
    if open_probes:
        errors.append("有 %d 个 aec_probe_start 没有 aec_result" % open_probes)

    start_ids = {str(r.get("turn_id")): r for r in turn_starts}
    end_ids = {}
    for r in turn_ends:
        end_ids.setdefault(str(r.get("turn_id")), r)
    for tid, st in start_ids.items():
        en = end_ids.get(tid)
        if en is None:
            errors.append("回合 %s 缺 agent_turn_end" % tid)
        elif int(en.get("t_ms", 0)) < int(st.get("t_ms", 0)):
            errors.append("回合 %s 的 end 早于 start" % tid)
    for tid in end_ids:
        if tid not in start_ids:
            errors.append("agent_turn_end %s 无对应 start" % tid)
    # 取消路径：cancelled 回合应有 bargein 或 llm_cancel/tts_cancel 记录
    for tid, en in end_ids.items():
        if en.get("status") == "cancelled":
            has_cancel = any(
                r.get("type") in ("bargein", "llm_cancel")
                and (r.get("turn_id") == tid or r.get("turn_id") is None)
                for r in records
            )
            if not has_cancel:
                errors.append("回合 %s cancelled 但缺 bargein/llm_cancel 记录" % tid)

    return {
        "session_id": session_id,
        "scenario": _scenario(session_id),
        "timeline": str(timeline_path),
        "mode": start.get("mode"),
        "tts_mode": start.get("tts_mode"),
        "policy": start.get("policy"),
        "n_records": len(records),
        "n_decisions": n_decisions,
        "n_turns": len(start_ids),
        "n_bargein": n_bargein,
        "n_guard_yields": n_guard,
        "log_hash": records[-1].get("log_hash") if records else None,
        "timeline_verified": verified,
        "n_errors": len(errors),
        "errors": errors[:20],
        "ok": bool(verified) and not errors,
    }


def select_sessions(args: argparse.Namespace) -> list[Path]:
    if args.session:
        return [Path(p) for p in args.session]
    paths: list[Path] = []
    for name in sorted(glob.glob(str(Path(args.root) / args.include))):
        p = Path(name)
        if (p / "timeline.jsonl").exists():
            paths.append(p)
    if args.latest_per_scenario:
        latest: dict[str, Path] = {}
        for p in paths:
            key = _scenario(p.name)
            if key not in latest or p.name > latest[key].name:
                latest[key] = p
        paths = sorted(latest.values(), key=lambda x: x.name)
    return paths


def run_audit(
    root: str | Path,
    include: str = "smoke-*",
    latest_per_scenario: bool = False,
    sessions: list[str] | None = None,
) -> dict[str, Any]:
    args = argparse.Namespace(session=sessions or [], root=str(root), include=include,
                              latest_per_scenario=latest_per_scenario)
    paths = select_sessions(args)
    rows: list[dict[str, Any]] = []
    for p in paths:
        try:
            rows.append(audit_timeline(p))
        except Exception as exc:
            rows.append({"session_id": p.name, "scenario": _scenario(p.name), "timeline": str(p),
                         "ok": False, "n_errors": 1, "errors": ["audit exception: %r" % (exc,)]})
    return {
        "suite": "p7-audio-session-audit-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "include": include,
        "latest_per_scenario": bool(latest_per_scenario),
        "n_sessions": len(rows),
        "all_pass": bool(rows) and all(r.get("ok") for r in rows),
        "sessions": rows,
    }


def render_report(metrics: dict[str, Any]) -> str:
    lines = ["# P7 会话审计（时间轴 / 决策 / 回合 / AEC / 取消路径）", ""]
    lines.append("> 生成：%s；范围：`%s/%s`（latest_per_scenario=%s）；会话数：%d；**总体：%s**" % (
        metrics["created_at"], metrics["root"], metrics["include"], metrics["latest_per_scenario"],
        metrics["n_sessions"], "通过" if metrics["all_pass"] else "未通过"))
    lines.append("> 说明：默认只审计 `smoke-*` 自动会话（不读人工录音/人工验收记录）；审计只写会话 id/hash/计数与错误，不输出转写文本。")
    lines.append("")
    lines.append("| 场景 | session_id | mode/tts | 记录 | 决策 | 回合 | bargein | 护栏 | 时间轴 | 错误 | 判定 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in metrics["sessions"]:
        lines.append("| %s | %s | %s/%s | %d | %d | %d | %d | %d | %s | %d | %s |" % (
            r.get("scenario"), r.get("session_id"), r.get("mode"), r.get("tts_mode"),
            int(r.get("n_records", 0)), int(r.get("n_decisions", 0)), int(r.get("n_turns", 0)),
            int(r.get("n_bargein", 0)), int(r.get("n_guard_yields", 0)),
            "通过" if r.get("timeline_verified") else "未通过",
            int(r.get("n_errors", 0)), "通过" if r.get("ok") else "未通过"))
    lines.append("")
    bad = [r for r in metrics["sessions"] if not r.get("ok")]
    if bad:
        lines.append("## 错误明细")
        lines.append("")
        for r in bad:
            lines.append("- **%s**（%s）" % (r.get("session_id"), r.get("scenario")))
            for e in r.get("errors", []):
                lines.append("  - " + e)
        lines.append("")
    lines.append("## 检查项")
    lines.append("")
    lines.append("- `seq/t_ms` 单调与 `session_end.log_hash` 可复算；session_start 必填字段/`ir_version`。")
    lines.append("- 决策：在线字段完整（无 gold_action）、state/action 合法、policy 与 session_start 一致、`semantic_state_hash` 可由 `semantic_state` 复算。")
    lines.append("- 回合：每个 `agent_turn_start` 有对应 `agent_turn_end` 且状态合法；cancelled 回合有 bargein/llm_cancel 记录。")
    lines.append("- AEC：`aec_probe_start` 与 `aec_result` 配对，结果字段合法；policy 触发的 bargein 只在 AEC 通过/已启用时出现。")
    lines.append("- 音频/播放记录：VAD 事件合法、ASR 词时间戳合法、playback_event 带 turn_id、TTS 分块 n_bytes>0。")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=.cache/vendor:. python3 -m audit.audio_session \\")
    lines.append("  --root .cache/p7/sessions --include 'smoke-*' --latest-per-scenario \\")
    lines.append("  --report reports/p7_session_audit.md --metrics reports/p7_session_audit_metrics.json")
    lines.append("# 人工会话（自行决定是否审计；只输出计数/hash/错误，不输出转写文本）：")
    lines.append("# python3 -m audit.audio_session --root .cache/p7/sessions --include 'p7-*'")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7 会话审计（时间轴/决策/回合/AEC/取消路径）")
    ap.add_argument("--root", default=str(ROOT / ".cache" / "p7" / "sessions"))
    ap.add_argument("--include", default="smoke-*", help="会话目录名 glob（默认 smoke-*；人工会话用 p7-* 需显式指定）")
    ap.add_argument("--session", action="append", default=[], help="指定会话目录或 timeline.jsonl（可多次）")
    ap.add_argument("--latest-per-scenario", action="store_true")
    ap.add_argument("--report", default=None)
    ap.add_argument("--metrics", default=None)
    args = ap.parse_args(argv)
    metrics = run_audit(args.root, args.include, args.latest_per_scenario, args.session)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_report(metrics), encoding="utf-8")
    print("P7 会话审计:", "PASS" if metrics["all_pass"] else "FAIL",
          "| sessions=%d" % metrics["n_sessions"])
    for r in metrics["sessions"]:
        print("  %-22s decisions=%-4d turns=%-2d bargein=%-2d ok=%s errors=%d" % (
            r.get("scenario"), int(r.get("n_decisions", 0)), int(r.get("n_turns", 0)),
            int(r.get("n_bargein", 0)), r.get("ok"), int(r.get("n_errors", 0))))
    if args.report:
        print("report ->", args.report)
    if args.metrics:
        print("metrics ->", args.metrics)
    return 0 if metrics["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
