"""把 P7 会话时间轴（timeline.jsonl）渲染成可读时间线（音频时间线回放入口）。

用法：
  python3 -m replay.audio_render --session .cache/p7/sessions/<session_id>
  python3 -m replay.audio_render --timeline .cache/p7/sessions/<id>/timeline.jsonl --out out.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402

_SHOW_TYPES = {
    "session_start",
    "vad",
    "asr_partial",
    "asr_committed",
    "decision",
    "llm_token",
    "tts_text",
    "tts_request",
    "tts_chunk",
    "tts_done",
    "playback_event",
    "bargein",
    "agent_turn_start",
    "agent_turn_end",
    "llm_done",
    "llm_cancel",
    "session_end",
    "session_close",
    "error",
}


def _clip(text: Any, n: int = 70) -> str:
    s = str(text or "").replace("\n", " ").replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"


def _words_text(words: list[dict[str, Any]], limit: int = 8) -> str:
    parts = []
    for w in words[:limit]:
        parts.append("%s[%s-%s]" % (w.get("text"), w.get("start_ms"), w.get("end_ms")))
    if len(words) > limit:
        parts.append("…(+%d)" % (len(words) - limit))
    return " ".join(parts)


def render_timeline(records: list[dict[str, Any]], limit: int | None = None) -> str:
    ok, msg = verify_timeline(records)
    lines: list[str] = []
    lines.append("# P7 会话时间线回放")
    lines.append("")
    lines.append("- 时间轴完整性（seq/t_ms/log_hash）：**%s**（%s）" % ("通过" if ok else "未通过", msg))
    start = next((r for r in records if r.get("type") == "session_start"), {})
    if start:
        lines.append(
            "- session_id：%s | mode：%s | policy：%s | vad/asr/llm：%s/%s/%s | tts：%s | aec_ok：%s | bargein_allowed：%s"
            % (
                start.get("session_id"),
                start.get("mode"),
                start.get("policy"),
                start.get("vad"),
                start.get("asr"),
                start.get("llm"),
                start.get("tts_mode"),
                start.get("aec_ok"),
                start.get("bargein_allowed"),
            )
        )
    lines.append("")
    lines.append("## 时间轴")
    lines.append("")
    lines.append("| seq | t_ms | 类型 | 内容 |")
    lines.append("|---|---|---|---|")
    shown = 0
    for rec in records:
        typ = rec.get("type")
        if typ not in _SHOW_TYPES:
            continue
        if limit is not None and shown >= limit:
            lines.append("| … | | | （其余记录省略；--limit 可调） |")
            break
        detail = ""
        if typ == "vad":
            detail = "%s event_t_ms=%s detect_t_ms=%s prob=%s energy=%s" % (
                rec.get("kind"), rec.get("event_t_ms"), rec.get("detect_t_ms"),
                rec.get("prob"), rec.get("energy"))
        elif typ == "asr_partial":
            detail = _clip(rec.get("text"))
        elif typ == "asr_committed":
            detail = "%s | %s" % (_clip(rec.get("text")), _words_text(rec.get("words") or []))
        elif typ == "decision":
            detail = "state %s→%s action=%s conf=%.3f policy=%s%s%s | audio_event=%s@%s(detect %s)" % (
                rec.get("state_before"), rec.get("state_next"), rec.get("action"),
                float(rec.get("confidence", 0.0)), rec.get("policy"),
                " fallback=%s" % rec.get("fallback_reason") if rec.get("fallback_used") else "",
                " suppressed=%s" % rec.get("suppressed_action") if rec.get("suppressed_action") else "",
                rec.get("audio_event_type"), rec.get("audio_event_t_ms"), rec.get("audio_event_detect_t_ms"))
        elif typ == "llm_token":
            detail = _clip(rec.get("token"), 40)
        elif typ in ("tts_text", "tts_request"):
            detail = _clip(rec.get("text"))
        elif typ == "tts_chunk":
            detail = "turn=%s chunk#%s n_bytes=%s" % (
                rec.get("turn_id"), rec.get("n_chunks"), rec.get("n_bytes"))
        elif typ == "tts_done":
            detail = "turn=%s chunks=%s" % (rec.get("turn_id"), rec.get("n_chunks"))
        elif typ == "playback_event":
            detail = "event=%s text=%s client_t_ms=%s position_ms=%s" % (
                rec.get("event"), _clip(rec.get("text"), 40), rec.get("client_t_ms"), rec.get("position_ms"))
        elif typ == "bargein":
            detail = "reason=%s source=%s turn=%s" % (
                rec.get("reason"), rec.get("source"), rec.get("turn_id"))
        elif typ in ("agent_turn_start", "agent_turn_end"):
            detail = "turn=%s status=%s" % (rec.get("turn_id"), rec.get("status"))
        elif typ == "llm_done":
            detail = "turn=%s n_tokens=%s text=%s" % (
                rec.get("turn_id"), rec.get("n_tokens"), _clip(rec.get("text"), 50))
        elif typ == "llm_cancel":
            detail = "turn=%s dropped_chars=%s dropped=%s" % (
                rec.get("turn_id"), rec.get("dropped_chars"), _clip(rec.get("dropped_text"), 50))
        elif typ == "session_end":
            detail = "n_records=%s counts=%s log_hash=%s" % (
                rec.get("n_records"), json.dumps(rec.get("counts"), ensure_ascii=False), rec.get("log_hash"))
        elif typ == "session_start":
            detail = "session=%s mode=%s policy=%s tts=%s" % (
                rec.get("session_id"), rec.get("mode"), rec.get("policy"), rec.get("tts_mode"))
        elif typ == "error":
            detail = _clip(rec.get("message"))
        lines.append("| %s | %s | %s | %s |" % (
            rec.get("seq"), rec.get("t_ms"), typ, detail.replace("|", "/")))
        shown += 1
    lines.append("")
    return "\n".join(lines) + "\n"


def _path(arg: str | None, session: str | None) -> Path:
    if arg:
        return Path(arg)
    if session:
        p = Path(session)
        return p / "timeline.jsonl" if p.is_dir() else p
    raise SystemExit("需要 --session 或 --timeline")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7 音频时间线回放渲染")
    ap.add_argument("--session", default=None, help="会话目录或 timeline.jsonl")
    ap.add_argument("--timeline", default=None, help="timeline.jsonl 路径")
    ap.add_argument("--out", default=None, help="输出 Markdown 路径（默认打印到 stdout）")
    ap.add_argument("--limit", type=int, default=None, help="最多显示多少条记录")
    ap.add_argument("--summary", action="store_true", help="只输出末尾摘要（记录类型计数与 log_hash）")
    args = ap.parse_args(argv)
    path = _path(args.timeline, args.session)
    records = load_timeline(path)
    if args.summary:
        ok, msg = verify_timeline(records)
        counts: dict[str, int] = {}
        for r in records:
            counts[str(r.get("type"))] = counts.get(str(r.get("type")), 0) + 1
        end = records[-1] if records else {}
        print(json.dumps({
            "timeline": str(path),
            "n_records": len(records),
            "verified": ok,
            "verify_message": msg,
            "log_hash": end.get("log_hash"),
            "counts": counts,
        }, ensure_ascii=False, indent=2))
        return 0 if ok else 1
    text = render_timeline(records, limit=args.limit)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print("已写出:", args.out)
    else:
        print(text, end="")
    ok, _ = verify_timeline(records)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
