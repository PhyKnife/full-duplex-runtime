"""时机头特征：只依赖运行时可见的 state + semantic_state。

训练与运行时共用本模块（同源特征）。
"""
from __future__ import annotations

import math
import zlib
from typing import Any

from runtime.events.ir import STATES

CUES = ("none", "pause", "backchannel_cue", "long_monologue")
INTERRUPT_WORDS = frozenset(
    {"wait", "hold", "sorry", "actually", "no", "but", "excuse", "well", "hey", "hmm"}
)
HASH_DIM = 32

FEATURE_NAMES: list[str] = (
    ["state=" + s for s in STATES]
    + ["cue=" + c for c in CUES]
    + [
        "user_speaking",
        "requires_response",
        "log_user_speech_ms",
        "log_silence_ms",
        "log_turn_index",
        "partial_char_len",
        "partial_word_len",
        "partial_first_interrupt_word",
        "partial_has_interrupt_word",
        "partial_short",
        "last_user_words",
        "last_agent_words",
        "last_user_question",
    ]
    + ["w_hash_" + str(i) for i in range(HASH_DIM)]
)


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    toks: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == "-" or ch == "'":
            cur.append(ch)
        else:
            if cur:
                toks.append("".join(cur))
                cur = []
    if cur:
        toks.append("".join(cur))
    return toks


def featurize(state: str, semantic_state: dict[str, Any]) -> list[float]:
    partial = str(semantic_state.get("user_partial_text") or "")
    last_user = str(semantic_state.get("last_user_text") or "")
    last_agent = str(semantic_state.get("last_agent_text") or "")
    pt = tokenize(partial)
    lu = tokenize(last_user)
    la = tokenize(last_agent)
    cue = semantic_state.get("user_cue", "none")
    feats: list[float] = [1.0 if state == s else 0.0 for s in STATES]
    feats += [1.0 if cue == c else 0.0 for c in CUES]
    feats += [
        1.0 if semantic_state.get("user_speaking") else 0.0,
        1.0 if semantic_state.get("requires_response") else 0.0,
        math.log1p(max(0, int(semantic_state.get("user_speech_ms", 0)))) / 10.0,
        math.log1p(max(0, int(semantic_state.get("silence_ms", 0)))) / 10.0,
        math.log1p(max(0, int(semantic_state.get("turn_index", 0)))) / 5.0,
        min(len(partial), 200) / 50.0,
        min(len(pt), 20) / 5.0,
        1.0 if pt and pt[0] in INTERRUPT_WORDS else 0.0,
        1.0 if any(w in INTERRUPT_WORDS for w in pt) else 0.0,
        1.0 if 0 < len(pt) <= 2 else 0.0,
        min(len(lu), 200) / 50.0,
        min(len(la), 200) / 50.0,
        1.0 if last_user.strip().endswith("?") else 0.0,
    ]
    buckets = [0.0] * HASH_DIM
    for w in pt:
        buckets[zlib.crc32(w.encode("utf-8")) % HASH_DIM] += 1.0
    feats += [min(b, 3.0) / 3.0 for b in buckets]
    return feats
