"""回放引擎：把 IR episode 按时间重放，驱动状态机与策略，产出可审计决策日志。"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from runtime.events.ir import (
    IR_VERSION,
    agent_speech_intervals,
    user_bargein_intervals,
    user_speech_intervals,
)
from runtime.fsm.rule_fsm import RuleConfig, apply_action, normalize_state


def canonical_hash(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _speaking_at(intervals: list[tuple[int, int]], t_ms: int) -> bool:
    return any(s <= t_ms < e for s, e in intervals)


def _last_user_end_before(intervals: list[tuple[int, int]], t_ms: int) -> int | None:
    ends = [e for _, e in intervals if e <= t_ms]
    return max(ends) if ends else None


def replay_episode(episode: dict[str, Any], policy: Any, config: RuleConfig | None = None) -> dict[str, Any]:
    """按决策点时间顺序重放一个 episode。策略对象需提供 name 与 decide(...)。"""
    cfg = config or RuleConfig()
    intervals = user_speech_intervals(episode)
    bargein = user_bargein_intervals(episode)
    agent_intervals = agent_speech_intervals(episode)
    state = "silence"
    history: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for dp in sorted(episode["decision_points"], key=lambda d: (d["t_ms"], d["decision_id"])):
        t = int(dp["t_ms"])
        user_speaking = _speaking_at(intervals, t)
        user_bargein = _speaking_at(bargein, t)
        agent_speaking = _speaking_at(agent_intervals, t)
        last_end = _last_user_end_before(intervals, t)
        for _ in range(3):
            nxt = normalize_state(
                state,
                t_ms=t,
                user_speaking=user_speaking,
                last_user_end_ms=last_end,
                ready_window_ms=cfg.ready_window_ms,
                user_bargein=user_bargein,
                agent_speaking=agent_speaking,
            )
            if nxt == state:
                break
            state = nxt
        state_before = state
        action, confidence = policy.decide(
            state=state_before,
            semantic_state=dp["semantic_state"],
            t_ms=t,
            history=history,
        )
        next_state = apply_action(
            state_before, action, user_speaking=user_speaking, user_bargein=user_bargein
        )
        log = {
            "decision_id": dp["decision_id"],
            "t_ms": t,
            "state_before": state_before,
            "state_next": next_state,
            "action": action,
            "confidence": float(confidence),
            "gold_action": dp["gold_action"],
            "gold_state": dp.get("state_before"),
            "gold_confidence": dp.get("gold_confidence"),
            "latency_budget": dp.get("latency_budget") or episode["latency_budget"],
            "ir_version": IR_VERSION,
            "policy": policy.name,
        }
        history.append({"t_ms": t, "action": action})
        decisions.append(log)
        state = next_state
    result: dict[str, Any] = {
        "episode_id": episode["episode_id"],
        "policy": policy.name,
        "ir_version": IR_VERSION,
        "decisions": decisions,
    }
    result["log_hash"] = canonical_hash(result)
    return result


def replay_all(episodes: list[dict[str, Any]], policy: Any, config: RuleConfig | None = None) -> list[dict[str, Any]]:
    return [replay_episode(ep, policy, config) for ep in episodes]
