#!/usr/bin/env python3
"""P7 时间轴对齐核对：校验会话内各源时间戳（docs/P7.md §3.2 / §7）。

检查项与阈值：
1. 时间轴完整性：seq/t_ms 单调 + session_end.log_hash 可复算；决策审计字段齐全。
2. VAD speech_end 与 ASR committed 最后词 end 偏差 ≤ 150ms（event_t_ms 口径）。
3. 决策 tick 与音频边界事件（检测时刻）偏差 ≤ 150ms：
   只检查“响应型”决策（ready_to_speak 的 speak/hold；speaking 的打断 hold/continue_listen）。
4. 播放顺序：每个 tts_text 都有 playback_event（started→ended/stopped）；被 bargein/tts_cancel
   取消的段允许缺 ended；无对应记录则失败。
5. 播放位置 vs TTS chunk 累计时长 ≤ 100ms：仅当时间轴含服务端 TTS chunk 且客户端上报
   position_ms 时检查；P7.0 浏览器 SpeechSynthesis 无精确位置 → 记“不适用”（不冒充通过）。

`--strict` 时“不适用”也按失败计（P7.1/P7.2 门禁用）。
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

from runtime.audio.online_ir import online_decision_field_errors  # noqa: E402
from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402

PASS, FAIL, NA = "通过", "未通过", "不适用"
THRESHOLD_VAD_ASR_MS = 150
THRESHOLD_DECISION_AUDIO_MS = 150
THRESHOLD_PLAYBACK_POSITION_MS = 100


def _session_timeline_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir():
        return p / "timeline.jsonl"
    return p


def _check(name: str, status: str, detail: str, **extra: Any) -> dict[str, Any]:
    row = {"name": name, "status": status, "detail": detail}
    row.update(extra)
    return row


def check_timeline(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    # 1) 完整性 + 决策字段
    ok, detail = verify_timeline(records)
    field_errors: list[str] = []
    for rec in records:
        if rec.get("type") != "decision":
            continue
        dec = dict(rec)
        dec.setdefault("t_ms", rec.get("t_ms"))
        errs = online_decision_field_errors(dec)
        # 时间轴记录自带 t_ms；online_decision_field_errors 需要 decision 内 t_ms
        for e in errs:
            field_errors.append("%s: %s" % (rec.get("decision_id"), e))
    checks.append(
        _check(
            "timeline_integrity",
            PASS if ok and not field_errors else FAIL,
            detail if not field_errors else "%s；决策字段错误 %d 条" % (detail, len(field_errors)),
            n_decisions=sum(1 for r in records if r.get("type") == "decision"),
            field_errors=field_errors[:10],
        )
    )

    # 2) VAD speech_end ↔ ASR committed 最后词 end
    pending_ends: list[dict[str, Any]] = []
    max_dev = 0.0
    violations: list[dict[str, Any]] = []
    n_pairs = 0
    for rec in records:
        t = rec.get("type")
        if t == "vad" and rec.get("kind") == "speech_end":
            pending_ends.append(rec)
        elif t == "asr_committed":
            if not pending_ends:
                continue
            end_rec = pending_ends.pop(0)
            words = rec.get("words") or []
            if not words:
                violations.append(
                    {
                        "kind": "asr_empty",
                        "vad_event_t_ms": end_rec.get("event_t_ms"),
                        "asr_t_ms": rec.get("t_ms"),
                    }
                )
                continue
            last_end = int(words[-1].get("end_ms", 0))
            dev = abs(last_end - int(end_rec.get("event_t_ms", 0)))
            n_pairs += 1
            max_dev = max(max_dev, float(dev))
            if dev > THRESHOLD_VAD_ASR_MS:
                violations.append(
                    {
                        "kind": "end_mismatch",
                        "vad_event_t_ms": end_rec.get("event_t_ms"),
                        "asr_last_word_end_ms": last_end,
                        "deviation_ms": dev,
                    }
                )
    for end_rec in pending_ends:
        violations.append({"kind": "missing_committed", "vad_event_t_ms": end_rec.get("event_t_ms")})
    if n_pairs == 0 and not violations:
        checks.append(
            _check(
                "vad_asr_end",
                NA,
                "时间轴没有 speech_end + committed 配对（未产生语音或全为 stub 空段）",
                threshold_ms=THRESHOLD_VAD_ASR_MS,
                n_pairs=0,
            )
        )
    else:
        checks.append(
            _check(
                "vad_asr_end",
                PASS if not violations else FAIL,
                "n=%d，最大偏差 %.0fms，阈值 %dms" % (n_pairs, max_dev, THRESHOLD_VAD_ASR_MS),
                threshold_ms=THRESHOLD_VAD_ASR_MS,
                n_pairs=n_pairs,
                max_deviation_ms=round(max_dev, 1),
                violations=violations[:10],
            )
        )

    # 3) 决策 tick 与音频边界检测时刻
    n_dec = 0
    max_lag = 0.0
    dec_violations: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("type") != "decision":
            continue
        action = rec.get("action")
        state_before = rec.get("state_before")
        if rec.get("fallback_reason") == "sustained_user_speech":
            # 持续说话护栏按设计延迟到阈值后才让出，不属于“边界事件后的立即响应”
            continue
        is_response = (state_before == "ready_to_speak" and action == "speak") or (
            state_before == "speaking" and action in ("hold", "continue_listen")
        )
        if not is_response:
            continue
        detect = rec.get("audio_event_detect_t_ms")
        if detect is None:
            dec_violations.append(
                {
                    "decision_id": rec.get("decision_id"),
                    "kind": "missing_audio_event",
                    "state_before": state_before,
                    "action": action,
                }
            )
            continue
        lag = int(rec.get("t_ms", 0)) - int(detect)
        n_dec += 1
        max_lag = max(max_lag, float(lag))
        if lag < 0 or lag > THRESHOLD_DECISION_AUDIO_MS:
            dec_violations.append(
                {
                    "decision_id": rec.get("decision_id"),
                    "kind": "lag_out_of_range",
                    "state_before": state_before,
                    "action": action,
                    "lag_ms": lag,
                    "audio_event_type": rec.get("audio_event_type"),
                }
            )
    if n_dec == 0 and not dec_violations:
        checks.append(
            _check(
                "decision_audio_lag",
                NA,
                "没有响应型决策（speak/bargein hold）",
                threshold_ms=THRESHOLD_DECISION_AUDIO_MS,
                n_decisions=0,
            )
        )
    else:
        checks.append(
            _check(
                "decision_audio_lag",
                PASS if not dec_violations else FAIL,
                "n=%d，最大 tick 延迟 %.0fms，阈值 %dms" % (n_dec, max_lag, THRESHOLD_DECISION_AUDIO_MS),
                threshold_ms=THRESHOLD_DECISION_AUDIO_MS,
                n_decisions=n_dec,
                max_lag_ms=round(max_lag, 1),
                violations=dec_violations[:10],
            )
        )

    # 4) 播放顺序：tts_text ↔ playback_event
    tts_records = [r for r in records if r.get("type") == "tts_text"]
    play_records = [r for r in records if r.get("type") == "playback_event"]
    cancel_after: list[int] = [
        r["seq"] for r in records if r.get("type") in ("bargein", "tts_cancel")
    ]
    play_violations: list[dict[str, Any]] = []
    n_play = 0
    for tts in tts_records:
        text = tts.get("text")
        seq = tts.get("seq", 0)
        related = [
            p for p in play_records
            if p.get("seq", 0) > seq
            and (
                (p.get("text") is not None and p.get("text") == text)
                or (tts.get("turn_id") and p.get("turn_id") == tts.get("turn_id") and p.get("text") is None)
            )
        ]
        if not related:
            cancelled = any(c > seq and (tts.get("seq", 0) < c) for c in cancel_after)
            if cancelled:
                continue
            play_violations.append({"kind": "missing_playback", "tts_text": text, "seq": seq})
            continue
        n_play += 1
        started = [p for p in related if p.get("event") == "started"]
        ended = [p for p in related if p.get("event") in ("ended", "stopped")]
        if started:
            first_start = min(p["seq"] for p in started)
            if not any(p["seq"] > first_start and p.get("event") in ("ended", "stopped") for p in related):
                cancelled = any(c > seq for c in cancel_after)
                if not cancelled:
                    play_violations.append(
                        {"kind": "missing_end", "tts_text": text, "seq": seq}
                    )
        elif not ended:
            play_violations.append({"kind": "no_start_no_end", "tts_text": text, "seq": seq})
    if not tts_records:
        checks.append(
            _check("playback_order", NA, "时间轴没有 tts_text（未播放语音）", n_tts=0, n_matched=0)
        )
    else:
        checks.append(
            _check(
                "playback_order",
                PASS if not play_violations else FAIL,
                "tts_text=%d，配到 playback=%d，违规=%d"
                % (len(tts_records), n_play, len(play_violations)),
                n_tts=len(tts_records),
                n_matched=n_play,
                violations=play_violations[:10],
            )
        )

    # 5) 播放位置 vs TTS chunk 累计时长（仅服务端 TTS 且客户端上报位置时）
    chunk_ms_by_turn: dict[str, float] = {}
    for rec in records:
        if rec.get("type") == "tts_chunk":
            turn = str(rec.get("turn_id"))
            n_bytes = int(rec.get("n_bytes") or 0)
            chunk_ms_by_turn[turn] = chunk_ms_by_turn.get(turn, 0.0) + n_bytes / 2 * 1000.0 / 16000.0
    pos_events = [
        r for r in play_records if r.get("position_ms") is not None and r.get("turn_id") is not None
    ]
    if not chunk_ms_by_turn or not pos_events:
        checks.append(
            _check(
                "playback_position",
                NA,
                "无服务端 TTS chunk 或客户端未上报 position_ms（P7.0 浏览器 SpeechSynthesis 无精确播放位置；P7.1 服务端 TTS 再校）",
                threshold_ms=THRESHOLD_PLAYBACK_POSITION_MS,
            )
        )
    else:
        pos_violations: list[dict[str, Any]] = []
        max_dev = 0.0
        n_checked_turns = 0
        # 被打断/停止的回合：bargein/tts_cancel，或回合以 stopped/cancelled 结束。
        # 客户端“停止播放/打断”按钮在播放器上报 stopped 后直接结束回合（agent_turn_end=stopped、
        # client_event=client_stop），不一定产生 bargein/tts_cancel；这类回合同样不做整段位置比对。
        interrupted_turns = {
            str(r.get("turn_id"))
            for r in records
            if r.get("turn_id")
            and (
                r.get("type") in ("bargein", "tts_cancel")
                or (
                    r.get("type") == "agent_turn_end"
                    and r.get("status") in ("stopped", "cancelled")
                )
            )
        }
        for turn, total_ms in chunk_ms_by_turn.items():
            if turn in interrupted_turns:
                continue  # 被打断/停止的 TTS：播放位置按已播时长停止，不与整段累计时长比较
            last = [r for r in pos_events if str(r.get("turn_id")) == turn]
            if not last:
                continue
            n_checked_turns += 1
            recorded = float(last[-1].get("position_ms") or 0.0)
            dev = abs(recorded - total_ms)
            max_dev = max(max_dev, dev)
            if dev > THRESHOLD_PLAYBACK_POSITION_MS:
                pos_violations.append(
                    {
                        "turn_id": turn,
                        "reported_position_ms": recorded,
                        "tts_chunk_total_ms": round(total_ms, 1),
                        "deviation_ms": round(dev, 1),
                    }
                )
        if n_checked_turns == 0:
            checks.append(
                _check(
                    "playback_position",
                    NA,
                    "所有回合均被打断/停止或未上报 position_ms，无可校的完整播放回合",
                    threshold_ms=THRESHOLD_PLAYBACK_POSITION_MS,
                    n_turns=0,
                )
            )
        else:
            checks.append(
                _check(
                    "playback_position",
                    PASS if not pos_violations else FAIL,
                    "n=%d，最大偏差 %.0fms，阈值 %dms（被打断/停止回合跳过）"
                    % (n_checked_turns, max_dev, THRESHOLD_PLAYBACK_POSITION_MS),
                    threshold_ms=THRESHOLD_PLAYBACK_POSITION_MS,
                    n_turns=n_checked_turns,
                    max_deviation_ms=round(max_dev, 1),
                    violations=pos_violations[:10],
                )
            )
    return checks


def overall(checks: list[dict[str, Any]], strict: bool = False) -> str:
    statuses = [c["status"] for c in checks]
    if any(s == FAIL for s in statuses):
        return FAIL
    if any(s == NA for s in statuses):
        return FAIL if strict else "通过（含不适用项）"
    return PASS


def run(session_path: str | Path, strict: bool = False) -> dict[str, Any]:
    path = _session_timeline_path(session_path)
    records = load_timeline(path)
    checks = check_timeline(records)
    status = overall(checks, strict=strict)
    return {
        "timeline": str(path),
        "n_records": len(records),
        "status": status,
        "checks": checks,
        "thresholds_ms": {
            "vad_asr_end": THRESHOLD_VAD_ASR_MS,
            "decision_audio_lag": THRESHOLD_DECISION_AUDIO_MS,
            "playback_position": THRESHOLD_PLAYBACK_POSITION_MS,
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = ["# P7 时间轴对齐核对", ""]
    lines.append("> 时间轴：`%s`；记录数：%d；总体：**%s**" % (result["timeline"], result["n_records"], result["status"]))
    lines.append("")
    lines.append("| 检查项 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for c in result["checks"]:
        lines.append("| %s | %s | %s |" % (c["name"], c["status"], c["detail"]))
    lines.append("")
    violations = []
    for c in result["checks"]:
        for v in c.get("violations", []) or []:
            violations.append((c["name"], v))
    if violations:
        lines.append("## 违规明细")
        lines.append("")
        for name, v in violations[:30]:
            lines.append("- [%s] %s" % (name, json.dumps(v, ensure_ascii=False)))
        lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("- VAD speech_end 用 `event_t_ms`（真实声学边界），ASR 用 committed 最后词 `end_ms`；阈值 150ms。")
    lines.append("- 决策 tick 偏差 = `decision.t_ms - audio_event_detect_t_ms`（事件被检测到之后多久做出响应型决策）；阈值 150ms。")
    lines.append("- 播放顺序：`tts_text` 之后必须有 `playback_event`（started→ended/stopped）；被取消段允许缺 ended。")
    lines.append("- 播放位置：仅服务端 TTS（tts_chunk）且有客户端 `position_ms` 时检查（100ms）；P7.0 浏览器 SpeechSynthesis 记“不适用”。")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7 时间轴对齐核对")
    ap.add_argument("--session", required=True, help="会话目录（含 timeline.jsonl）或 timeline.jsonl 路径")
    ap.add_argument("--report", default=None, help="输出 Markdown 报告路径")
    ap.add_argument("--json", dest="json_out", default=None, help="输出 JSON 结果路径")
    ap.add_argument("--strict", action="store_true", help="不适用项也按失败计（P7.1/P7.2 门禁）")
    args = ap.parse_args(argv)
    result = run(args.session, strict=args.strict)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_markdown(result), encoding="utf-8")
    print("对齐核对:", result["status"])
    for c in result["checks"]:
        print("  %-20s %-4s %s" % (c["name"], c["status"], c["detail"]))
    return 0 if result["status"] in (PASS, "通过（含不适用项）") else 1


if __name__ == "__main__":
    sys.exit(main())
