"""在线事件/决策点与语义状态启发式（P7）。

与离线 IR 同源：状态/动作枚举、合法动作、状态转移全部复用 runtime.events.ir /
runtime.fsm.rule_fsm；在线不伪造 gold_action（金标只存在于离线 IR）。
在线 `requires_response` / `user_cue` 为规则启发式（标注 heuristic），后续可替换分类器。
"""
from __future__ import annotations

import re
from typing import Any

from runtime.audio.timeline import canonical_hash
from runtime.events.ir import ACTIONS, IR_VERSION, STATES, USER_CUES
from runtime.fsm.rule_fsm import LEGAL_ACTIONS

# 与 data/seed/episodes.jsonl、IR v0.1 的 decision_points.latency_budget 同口径
ONLINE_LATENCY_BUDGET: dict[str, int] = {
    "first_token_ms": 800,
    "interrupt_response_ms": 200,
    "yield_ms": 300,
}

ONLINE_DECISION_REQUIRED_FIELDS = (
    "decision_id",
    "t_ms",
    "state_before",
    "state_next",
    "action",
    "confidence",
    "latency_budget",
    "policy",
    "ir_version",
    "audio_ts_ms",
    "semantic_state_hash",
)

_BACKCHANNEL_WORDS = frozenset(
    {
        "嗯", "嗯嗯", "对", "对啊", "好", "好的", "行", "行吧", "ok", "okay", "yes",
        "yeah", "yep", "right", "明白", "知道了", "好嘞", "收到", "uh-huh", "mhm",
    }
)
_CJK = re.compile(r"[\u4e00-\u9fff]")
_QUESTION_WORDS = (
    "?", "？", "什么", "怎么", "为什么", "吗", "呢", "哪", "谁", "几", "多少", "能否", "可以",
    "what", "why", "how", "when", "where", "who", "which", "can you", "could you", "would you",
)


def _text_tokens(text: str) -> list[str]:
    text = (text or "").strip().lower()
    if not text:
        return []
    if _CJK.search(text):
        # 中文按字符 + 英文/数字词混合切分
        return re.findall(r"[\u4e00-\u9fff]|[a-z0-9']+", text)
    return re.findall(r"[a-z0-9']+", text)


def is_backchannel_text(text: str) -> bool:
    """是否只是简短附和（不需要代理继续回答）。

    除了单个附和词（嗯、好的、ok 等），也覆盖重复/拼接形式（嗯嗯嗯、好的好的、okok、
    嗯嗯好的）：中文按字符切分时“嗯嗯嗯”token 数为 3，不能因此被当成需要回答的内容。
    """
    text = (text or "").strip().lower()
    if not text:
        return False
    if text in _BACKCHANNEL_WORDS:
        return True
    toks = _text_tokens(text)
    if bool(toks) and len(toks) <= 4 and all(t in _BACKCHANNEL_WORDS for t in toks):
        return True
    # 去掉常见标点/空白后，检查能否完全由附和词拼成（如“嗯嗯好的”“好的好的”“okok”）
    stripped = "".join(
        ch for ch in text if ch not in " \t\n\r，,。.！!？?、；;：:"
    )
    if not stripped or len(stripped) > 8:
        return False
    n = len(stripped)
    reachable = [False] * (n + 1)
    reachable[0] = True
    for i in range(n):
        if not reachable[i]:
            continue
        for word in _BACKCHANNEL_WORDS:
            if stripped.startswith(word, i):
                reachable[i + len(word)] = True
    return reachable[n]


def requires_response_heuristic(
    text: str,
    *,
    user_speaking: bool = False,
    silence_ms: int = 0,
) -> bool:
    """MVP 启发式：用户说了非附和内容即需要回应；问句/指令优先。

    只使用运行时可见文本，不读取任何金标字段。
    """
    text = (text or "").strip()
    if not text:
        return False
    if is_backchannel_text(text):
        return False
    if user_speaking:
        # 用户还在说，通常由 listening→continue_listen 决定；这里只给 head 一个信号
        return False
    return True


def user_cue_heuristic(
    text: str,
    *,
    user_speaking: bool,
    speech_ms: int = 0,
    silence_ms: int = 0,
) -> str:
    """用户线索启发式，取值域与 IR 的 USER_CUES 一致。"""
    text = (text or "").strip()
    if user_speaking:
        if speech_ms >= 4000:
            return "long_monologue"
        if is_backchannel_text(text):
            return "backchannel_cue"
        return "none"
    if silence_ms > 0:
        return "pause"
    return "none"


def is_question(text: str) -> bool:
    t = (text or "").strip().lower()
    return any(w in t for w in _QUESTION_WORDS)


def build_semantic_state(
    *,
    user_speaking: bool,
    user_speech_ms: int,
    silence_ms: int,
    turn_index: int,
    user_partial_text: str = "",
    last_user_text: str = "",
    last_agent_text: str = "",
    user_cue: str | None = None,
    requires_response: bool | None = None,
) -> dict[str, Any]:
    """构造与 IR `semantic_state` 同字段的在线语义状态（必要字段齐全）。"""
    partial = str(user_partial_text or "")
    last_user = str(last_user_text or "")
    if requires_response is None:
        requires_response = requires_response_heuristic(
            partial or last_user, user_speaking=user_speaking, silence_ms=silence_ms
        )
    if user_cue is None:
        user_cue = user_cue_heuristic(
            partial or last_user,
            user_speaking=user_speaking,
            speech_ms=user_speech_ms,
            silence_ms=silence_ms,
        )
    if user_cue not in USER_CUES:
        user_cue = "none"
    return {
        "turn_index": int(turn_index),
        "user_speaking": bool(user_speaking),
        "user_speech_ms": max(0, int(user_speech_ms)),
        "silence_ms": max(0, int(silence_ms)),
        "requires_response": bool(requires_response),
        "user_cue": str(user_cue),
        "user_partial_text": partial,
        "last_user_text": last_user,
        "last_agent_text": str(last_agent_text or ""),
    }


def semantic_state_hash(semantic_state: dict[str, Any]) -> str:
    return canonical_hash(semantic_state)


def decide_with_fallback(
    primary: Any,
    fallback: Any,
    *,
    state: str,
    semantic_state: dict[str, Any],
    t_ms: int,
    history: list[dict[str, Any]],
    confidence_threshold: float = 0.6,
) -> tuple[str, float, dict[str, Any]]:
    """策略决策 + 合法动作校验 + 低置信度回退（不确定时继续听/让出）。

    返回 (action, confidence, info)；info 记录实际使用的策略与回退原因。
    """
    legal = LEGAL_ACTIONS.get(state, ACTIONS)
    action, conf = primary.decide(
        state=state, semantic_state=semantic_state, t_ms=t_ms, history=history
    )
    action = str(action)
    conf = float(conf)
    info: dict[str, Any] = {
        "policy_used": getattr(primary, "name", "unknown"),
        "fallback_used": False,
        "fallback_reason": None,
    }
    if action not in legal:
        info["fallback_reason"] = "illegal_action:%s" % action
        action, conf = _fallback_decision(
            fallback, legal, state=state, semantic_state=semantic_state, t_ms=t_ms, history=history
        )
        info["fallback_used"] = True
        info["policy_used"] = getattr(fallback, "name", "fallback")
    elif (
        action == "speak"
        and state != "speaking"
        and not semantic_state.get("requires_response")
    ):
        # 安全护栏：用户没说完/不需要回应时不说（避免抢话）；不确定 → 继续听/让出
        info["fallback_reason"] = "speak_without_requires_response"
        info["fallback_used"] = True
        info["policy_used"] = getattr(fallback, "name", "fallback")
        action, conf = _fallback_decision(
            fallback, legal, state=state, semantic_state=semantic_state, t_ms=t_ms, history=history
        )
    elif (
        fallback is not None
        and fallback is not primary
        and conf < confidence_threshold
    ):
        fb_action, fb_conf = _fallback_decision(
            fallback, legal, state=state, semantic_state=semantic_state, t_ms=t_ms, history=history
        )
        info["fallback_used"] = True
        info["fallback_reason"] = "low_confidence:%.3f" % conf
        info["policy_used"] = getattr(fallback, "name", "fallback")
        action, conf = fb_action, fb_conf
    return action, conf, info


def _fallback_decision(
    fallback: Any,
    legal: tuple[str, ...],
    *,
    state: str,
    semantic_state: dict[str, Any],
    t_ms: int,
    history: list[dict[str, Any]],
) -> tuple[str, float]:
    if fallback is not None:
        a, c = fallback.decide(
            state=state, semantic_state=semantic_state, t_ms=t_ms, history=history
        )
        if a in legal:
            return str(a), float(c)
    # 不确定时：继续听/让出，绝不抢话
    for candidate in ("continue_listen", "hold", "speak"):
        if candidate in legal:
            return candidate, 0.5
    return legal[0], 0.5


def online_decision_field_errors(dec: dict[str, Any]) -> list[str]:
    """在线决策审计字段检查（与离线审计同口径 + 在线扩展字段）。"""
    errs: list[str] = []
    for k in ONLINE_DECISION_REQUIRED_FIELDS:
        if k not in dec:
            errs.append("缺字段 " + k)
    if dec.get("action") not in ACTIONS:
        errs.append("action 非法: %r" % (dec.get("action"),))
    if dec.get("state_before") not in STATES:
        errs.append("state_before 非法: %r" % (dec.get("state_before"),))
    if dec.get("state_next") not in STATES:
        errs.append("state_next 非法: %r" % (dec.get("state_next"),))
    conf = dec.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        errs.append("confidence 非法: %r" % (conf,))
    if dec.get("ir_version") != IR_VERSION:
        errs.append("ir_version 非法: %r" % (dec.get("ir_version"),))
    t = dec.get("t_ms")
    if isinstance(t, bool) or not isinstance(t, int) or t < 0:
        errs.append("t_ms 非法: %r" % (t,))
    if dec.get("audio_ts_ms") != dec.get("t_ms"):
        errs.append("audio_ts_ms 与 t_ms 不一致")
    lat = dec.get("latency_budget")
    if not isinstance(lat, dict):
        errs.append("latency_budget 非对象")
    else:
        for k in ("first_token_ms", "interrupt_response_ms", "yield_ms"):
            v = lat.get(k)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                errs.append("latency_budget.%s 非法: %r" % (k, v))
    if "gold_action" in dec:
        errs.append("在线决策不应包含 gold_action")
    return errs
