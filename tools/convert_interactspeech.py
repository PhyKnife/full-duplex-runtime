"""把 InteractSpeech（HF: 1f/interactspeech）转换为事件 IR v0.1 JSONL。

用法：
  python3 tools/convert_interactspeech.py \
      --parquet-dir .cache/interactspeech --out-dir data/derived --val-ratio 0.2

输出：
  <out-dir>/interactspeech_train.jsonl
  <out-dir>/interactspeech_val.jsonl
  <out-dir>/stats.json

说明：仅生成派生 IR，原始数据集与派生数据均不入库（见 data/README.md）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VENDOR = ROOT / ".cache" / "vendor"
if VENDOR.exists() and str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

import pyarrow.parquet as pq  # noqa: E402

from runtime.events.ir import IR_VERSION, validate_episode  # noqa: E402

DATASET = "1f/interactspeech"
LICENSE = "unspecified (HF 数据集卡未声明许可证；再分发前需确认)"
URL = "https://huggingface.co/datasets/1f/interactspeech"
LATENCY = {"first_token_ms": 800, "interrupt_response_ms": 200, "yield_ms": 300}
READY_WINDOW_MS = 1500
MAX_TEXT = 200

TURN_KIND = {
    "full_turn": "speech",
    "supportive_backchannel": "backchannel",
    "competitive_interruption": "interruption",
}


def _merge(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(pairs):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _at(intervals: list[tuple[int, int]], t: int) -> bool:
    return any(s <= t < e for s, e in intervals)


def _active_start(intervals: list[tuple[int, int]], t: int) -> int | None:
    for s, e in intervals:
        if s <= t < e:
            return s
    return None


def _last_end(intervals: list[tuple[int, int]], t: int) -> int | None:
    ends = [e for _, e in intervals if e <= t]
    return max(ends) if ends else None


def _sem(
    t: int,
    user_all: list[tuple[int, int]],
    user_full: list[tuple[int, int, str]],
    agent_full: list[tuple[int, int, str]],
    requires_response: bool,
    cue: str,
    partial_text: str | None = None,
) -> dict:
    us = _at(user_all, t)
    start = _active_start(user_all, t) if us else None
    user_speech_ms = max(0, t - start) if start is not None else 0
    if us:
        silence_ms = 0
    else:
        last_end = _last_end(user_all, t)
        silence_ms = max(0, t - last_end) if last_end is not None else 0
    turn_index = sum(1 for s, _, _ in user_full if s <= t)
    last_user_text = None
    for _, e, text in user_full:
        if e <= t and text:
            last_user_text = text
    last_agent_text = None
    for _, e, text in agent_full:
        if e <= t and text:
            last_agent_text = text
    sem = {
        "turn_index": turn_index,
        "user_speaking": bool(us),
        "user_speech_ms": int(user_speech_ms),
        "silence_ms": int(silence_ms),
        "requires_response": bool(requires_response),
        "user_cue": cue,
    }
    if last_user_text:
        sem["last_user_text"] = last_user_text[:MAX_TEXT]
    if last_agent_text:
        sem["last_agent_text"] = last_agent_text[:MAX_TEXT]
    if partial_text:
        sem["user_partial_text"] = partial_text[:120]
    return sem


def _mk(did: str, t: int, state: str, action: str, conf: float, sem: dict) -> dict:
    return {
        "decision_id": did,
        "t_ms": int(t),
        "window_start_ms": max(0, int(t) - 300),
        "window_end_ms": int(t) + 300,
        "state_before": state,
        "gold_action": action,
        "gold_confidence": float(conf),
        "semantic_state": sem,
    }


def convert_record(rec: dict) -> dict | None:
    sr = rec.get("source_record") or {}
    raw_turns = sr.get("turns") or []
    turns = []
    for t in raw_turns:
        if t.get("start_time") is None or t.get("end_time") is None:
            continue
        st = int(round(float(t["start_time"]) * 1000))
        en = int(round(float(t["end_time"]) * 1000))
        if en <= st:
            continue
        turns.append((st, en, t))
    turns.sort(key=lambda x: (x[0], x[1]))

    events = []
    for i, (st, en, t) in enumerate(turns):
        actor = "user" if t.get("speaker") == "USER" else "agent"
        kind = TURN_KIND.get(t.get("event_type"), "speech")
        ev = {
            "event_id": "e" + str(i),
            "actor": actor,
            "kind": kind,
            "t_start_ms": st,
            "t_end_ms": en,
        }
        text = t.get("text")
        if text:
            ev["text"] = text
        events.append(ev)
    if not events:
        return None

    user_all = _merge([(e["t_start_ms"], e["t_end_ms"]) for e in events if e["actor"] == "user"])
    bargein = _merge(
        [
            (e["t_start_ms"], e["t_end_ms"])
            for e in events
            if e["actor"] == "user" and e["kind"] in ("speech", "interruption")
        ]
    )
    agent_all = _merge([(e["t_start_ms"], e["t_end_ms"]) for e in events if e["actor"] == "agent"])
    user_full = [
        (e["t_start_ms"], e["t_end_ms"], e.get("text", ""))
        for e in events
        if e["actor"] == "user" and e["kind"] == "speech"
    ]
    agent_full = [
        (e["t_start_ms"], e["t_end_ms"], e.get("text", ""))
        for e in events
        if e["actor"] == "agent" and e["kind"] == "speech"
    ]
    agent_full_iv = [(s, e) for s, e, _ in agent_full]

    # (t, priority, state, action, confidence, requires_response, cue, partial_text)
    cands: list[tuple[int, int, str, str, float, bool, str, str | None]] = []

    # 1) 用户完整话轮结束后，代理接话（说）
    for i, (us, ue, _) in enumerate(user_full):
        nxt = None
        for s2, e2, _ in agent_full:
            if s2 >= ue:
                nxt = s2
                break
        if nxt is None:
            continue
        t = min(ue + 100, nxt)
        if t <= ue:
            t = ue
        if t - ue <= READY_WINDOW_MS:
            cands.append((t, 2, "ready_to_speak", "speak", 0.8, True, "pause", None))

    # 2) 用户完整话轮中间，代理继续听
    for us, ue, _ in user_full:
        dur = ue - us
        if dur < 600:
            continue
        t = us + dur // 2
        if _at(agent_all, t):
            continue
        cands.append((t, 3, "listening", "continue_listen", 0.7, False, "none", None))

    # 3) 代理说话时用户开口：区分附和（继续说话=speak）与打断（让出=hold）
    #    这是本数据集上规则无法处理、需要语义信号的核心决策。
    for e in events:
        if e["actor"] != "user" or e["kind"] not in ("backchannel", "interruption"):
            continue
        st, en = e["t_start_ms"], e["t_end_ms"]
        t = min(st + 200, st + max(0, (en - st) // 2))
        if not _at(agent_full_iv, t):
            continue
        partial = " ".join((e.get("text") or "").split()[:5])
        gold = "speak" if e["kind"] == "backchannel" else "hold"
        conf = 0.85 if e["kind"] == "backchannel" else 0.8
        cands.append((t, 1, "speaking", gold, conf, False, "none", partial))

    # 5) 长静默 gap：hold
    all_iv = _merge([(e["t_start_ms"], e["t_end_ms"]) for e in events])
    for (s1, e1), (s2, e2) in zip(all_iv, all_iv[1:]):
        if s2 - e1 < 2500:
            continue
        t = e1 + 1600
        if t >= s2 - 100:
            continue
        if _at(user_all, t) or _at(agent_all, t):
            continue
        last_end = _last_end(user_all, t)
        if last_end is None or t - last_end <= READY_WINDOW_MS:
            continue
        cands.append((t, 4, "silence", "hold", 0.5, False, "none", None))

    if not cands:
        return None

    cands.sort(key=lambda x: (x[0], x[1]))
    decisions = []
    last_t = None
    for t, prio, state, action, conf, req, cue, partial in cands:
        if last_t is not None and t - last_t < 150:
            continue
        sem = _sem(t, user_all, user_full, agent_full, req, cue, partial)
        did = "d" + str(len(decisions) + 1)
        decisions.append(_mk(did, t, state, action, conf, sem))
        last_t = t
    if not decisions:
        return None

    key = rec.get("id") or sr.get("dialogue_id") or "unknown"
    eid = "is-" + hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:12]
    ep = {
        "ir_version": IR_VERSION,
        "episode_id": eid,
        "source": {
            "dataset": DATASET,
            "license": LICENSE,
            "url": URL,
            "note": "InteractSpeech source_record 转 IR；原文不含 agent 主动附和样本",
        },
        "language": "en",
        "latency_budget": dict(LATENCY),
        "events": events,
        "decision_points": decisions,
    }
    return ep


def _split_of(key: str, val_ratio: float) -> str:
    h = hashlib.sha1(str(key).encode("utf-8")).digest()[0] / 255.0
    return "val" if h < val_ratio else "train"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="InteractSpeech -> 事件 IR v0.1")
    ap.add_argument("--parquet-dir", default=str(ROOT / ".cache" / "interactspeech"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "derived"))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--max-records", type=int, default=0, help="0 表示全部")
    args = ap.parse_args(argv)

    pdir = Path(args.parquet_dir)
    files = sorted(pdir.glob("*.parquet"))
    if not files:
        print("未找到 parquet 文件: " + str(pdir), file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"train": [], "val": []}
    skipped = 0
    invalid = 0
    errors: list[str] = []
    n_records = 0
    for f in files:
        table = pq.read_table(f, columns=["id", "record_json"])
        for raw in table["record_json"].to_pylist():
            if args.max_records and n_records >= args.max_records:
                break
            n_records += 1
            rec = json.loads(raw)
            ep = convert_record(rec)
            if ep is None:
                skipped += 1
                continue
            errs = validate_episode(ep)
            if errs:
                invalid += 1
                if len(errors) < 5:
                    errors.append(ep["episode_id"] + ": " + "; ".join(errs[:3]))
                continue
            split = _split_of(ep["episode_id"], args.val_ratio)
            out[split].append(ep)
        if args.max_records and n_records >= args.max_records:
            break

    stats = {
        "dataset": DATASET,
        "records_read": n_records,
        "skipped_no_decisions": skipped,
        "invalid": invalid,
        "errors": errors,
        "splits": {},
    }
    for split, eps in out.items():
        path = out_dir / ("interactspeech_" + split + ".jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for ep in eps:
                fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
        acts: dict[str, int] = {}
        states: dict[str, int] = {}
        n_dp = 0
        for ep in eps:
            n_dp += len(ep["decision_points"])
            for dp in ep["decision_points"]:
                acts[dp["gold_action"]] = acts.get(dp["gold_action"], 0) + 1
                states[dp["state_before"]] = states.get(dp["state_before"], 0) + 1
        stats["splits"][split] = {
            "episodes": len(eps),
            "decision_points": n_dp,
            "gold_actions": dict(sorted(acts.items())),
            "states": dict(sorted(states.items())),
            "path": str(path),
        }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
