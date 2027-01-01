"""P5 prompt 构造（纯函数，方便单测）。

数据来源：
- dialogue：InteractSpeech train IR（本地派生数据，不入库）
- knowledge：MMLU validation（MIT）
- math：GSM8K train（MIT）

注意：不使用 MMLU/GSM8K 的 test split，避免污染 P0 基座基线评测。
"""
from __future__ import annotations

import hashlib
import json
import zlib
from typing import Any

from tools.run_p0_baseline import (
    build_gsm8k_prompt,
    build_mmlu_prompt,
    normalize_answer,
    parse_gold_answer,
)

def prompt_hash(prompt: dict[str, Any]) -> str:
    """按 prompt 内容（domain+messages+gold）做缓存键，避免扩量/改抽样后 prompt_id 错配。"""
    payload = json.dumps(
        {"domain": prompt.get("domain"), "messages": prompt.get("messages"),
         "gold": prompt.get("gold")},
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


DIALOGUE_SYSTEM = "你是一个简洁、乐于助人的对话助手。"
KNOWLEDGE_SYSTEM = (
    "You are a knowledgeable assistant. Answer multiple-choice questions with the "
    "correct option letter and a brief explanation."
)
MATH_SYSTEM = (
    "You are a helpful math assistant. Solve the problem step by step. "
    "At the end, write the final answer on its own line as: #### <number>"
)


def _text_events(ep: dict[str, Any]) -> list[tuple[int, str, str, Any]]:
    evs: list[tuple[int, str, str, Any]] = []
    for ev in ep.get("events", []):
        actor = ev.get("actor")
        if actor not in ("user", "agent"):
            continue
        text = str(ev.get("text") or "").strip()
        if not text:
            continue
        evs.append((int(ev.get("t_start_ms", 0)), str(actor), text, ev.get("event_id")))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    return evs


def build_dialogue_messages(
    ep: dict[str, Any], max_history_events: int = 6
) -> tuple[list[dict[str, str]], dict[str, Any]] | None:
    """取 episode 最后一个带文本的 user 事件作目标，前面若干文本事件作 history。"""
    evs = _text_events(ep)
    if not evs:
        return None
    target_idx = None
    for i in range(len(evs) - 1, -1, -1):
        if evs[i][1] == "user":
            target_idx = i
            break
    if target_idx is None:
        return None
    hist = evs[max(0, target_idx - max_history_events):target_idx]
    messages: list[dict[str, str]] = [{"role": "system", "content": DIALOGUE_SYSTEM}]
    for _, actor, text, _eid in hist:
        messages.append(
            {"role": "user" if actor == "user" else "assistant", "content": text}
        )
    t_ev = evs[target_idx]
    messages.append({"role": "user", "content": t_ev[2]})
    meta = {
        "source": "interactspeech_train",
        "episode_id": ep.get("episode_id"),
        "target_event_id": t_ev[3],
        "n_history": len(hist),
    }
    return messages, meta


def select_heldout_dialogue(
    candidates: list[dict[str, Any]],
    used_hashes: set[str],
    n: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """从候选对话 prompt 中排除训练集（按 prompt 内容哈希），确定性抽 n 条 held-out。"""
    import random as _random
    pool = []
    for c in candidates:
        payload = {"domain": "dialogue", "messages": c["messages"], "gold": None}
        h = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:32]
        if h in used_hashes:
            continue
        pool.append(c)
    pool.sort(key=lambda x: x["episode_id"])
    if n <= 0 or n >= len(pool):
        return pool
    chosen = _random.Random(seed).sample(pool, n)
    chosen.sort(key=lambda x: x["episode_id"])
    return chosen


def collect_dialogue_candidates(
    ir_path: str, mod: int = 20, max_history_events: int = 6
) -> list[dict[str, Any]]:
    """按 crc32(episode_id) % mod 预筛并构造对话候选（确定性）。"""
    out: list[dict[str, Any]] = []
    with open(ir_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            eid = str(ep.get("episode_id", ""))
            if zlib.crc32(eid.encode("utf-8")) % mod != 0:
                continue
            built = build_dialogue_messages(ep, max_history_events=max_history_events)
            if built is None:
                continue
            messages, meta = built
            out.append({"episode_id": eid, "messages": messages, "meta": meta})
    out.sort(key=lambda x: x["episode_id"])
    return out


def build_knowledge_messages(row: dict[str, Any]) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    user = build_mmlu_prompt(row["question"], list(row["choices"]))
    user += "\nFirst state the option letter, then give a brief explanation."
    messages = [
        {"role": "system", "content": KNOWLEDGE_SYSTEM},
        {"role": "user", "content": user},
    ]
    gold = "ABCD"[normalize_answer(row["answer"])]
    meta = {"source": "mmlu_validation", "subject": row.get("subject")}
    return messages, gold, meta


def build_math_messages(row: dict[str, Any]) -> tuple[list[dict[str, str]], str, dict[str, Any]]:
    messages = [
        {"role": "system", "content": MATH_SYSTEM},
        {"role": "user", "content": build_gsm8k_prompt(row["question"])},
    ]
    gold = parse_gold_answer(row["answer"])
    meta = {"source": "gsm8k_train"}
    return messages, gold, meta
