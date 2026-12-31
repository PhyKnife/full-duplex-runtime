"""规则版双流全双工状态机（v0.1）。

状态机同时被回放、训练（生成同源窗口）与运行时复用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from runtime.events.ir import ACTIONS


@dataclass
class RuleConfig:
    """规则状态机的阈值配置。"""

    ready_window_ms: int = 1500            # 用户说完后多久还处于“准备说”窗口
    backchannel_min_user_speech_ms: int = 800  # 用户连续说话超过该值才允许附和
    backchannel_cooldown_ms: int = 2500    # 两次附和的冷却时间
    allow_interrupt: bool = False          # 规则版默认不打断（不确定就继续听）
    interrupt_after_user_speech_ms: int = 4000


LEGAL_ACTIONS: dict[str, tuple[str, ...]] = {
    "silence": ("hold", "speak", "continue_listen"),
    "listening": ("continue_listen", "backchannel", "interrupt", "speak", "hold"),
    "ready_to_speak": ("speak", "hold", "continue_listen"),
    "speaking": ("speak", "hold", "continue_listen"),
    "interrupted": ("hold", "continue_listen"),
    "yielding": ("hold", "continue_listen"),
    "backchannel": ("continue_listen", "speak", "hold"),
}


def _in_ready(t_ms: int, last_user_end_ms: int | None, ready_window_ms: int) -> bool:
    if last_user_end_ms is None:
        return False
    delta = t_ms - last_user_end_ms
    return 0 <= delta <= ready_window_ms


def normalize_state(
    state: str,
    *,
    t_ms: int,
    user_speaking: bool,
    last_user_end_ms: int | None,
    ready_window_ms: int,
    user_bargein: bool | None = None,
    agent_speaking: bool = True,
) -> str:
    """在决策时刻把状态归一化（考虑用户是否在说话、是否在接话窗口内）。"""
    if user_bargein is None:
        user_bargein = user_speaking
    in_ready = _in_ready(t_ms, last_user_end_ms, ready_window_ms)
    if state == "speaking":
        if agent_speaking:
            return "speaking"
        if user_speaking:
            return "listening"
        return "ready_to_speak" if in_ready else "silence"
    if state in ("interrupted", "yielding"):
        if user_speaking:
            return "yielding" if state == "interrupted" else "listening"
        return "ready_to_speak" if in_ready else "silence"
    if state in ("silence", "listening", "backchannel"):
        if user_speaking:
            return "listening"
        return "ready_to_speak" if in_ready else "silence"
    if state == "ready_to_speak":
        if user_speaking:
            return "listening"
        return "ready_to_speak" if in_ready else "silence"
    return state


def apply_action(
    state: str, action: str, *, user_speaking: bool, user_bargein: bool | None = None
) -> str:
    """应用动作并返回下一状态。"""
    if user_bargein is None:
        user_bargein = user_speaking
    if state == "interrupted":
        if action in ("hold", "continue_listen"):
            return "yielding"
        return "listening"
    if state == "yielding":
        return "listening" if user_speaking else "silence"
    if state == "speaking":
        if action in ("hold", "continue_listen"):
            return "interrupted" if user_bargein else "silence"
        return "speaking"
    if state == "listening":
        if action == "backchannel":
            return "backchannel"
        if action in ("interrupt", "speak"):
            return "speaking"
        if action == "continue_listen":
            return "listening"
        return "listening" if user_speaking else "ready_to_speak"
    if state == "ready_to_speak":
        if action == "speak":
            return "speaking"
        if action == "hold":
            return "silence"
        if action == "continue_listen":
            return "listening"
        return "ready_to_speak"
    if state == "silence":
        if action == "speak":
            return "speaking"
        if action == "continue_listen":
            return "listening"
        return "silence"
    if state == "backchannel":
        if action == "speak":
            return "speaking"
        return "listening" if user_speaking else "ready_to_speak"
    return "silence"


class RulePolicy:
    """规则版时机策略：不确定时继续听/让出话轮，避免抢话。"""

    name = "rule-fsm-v0.1"

    def __init__(self, config: RuleConfig | None = None):
        self.config = config or RuleConfig()

    def decide(
        self,
        *,
        state: str,
        semantic_state: dict[str, Any],
        t_ms: int,
        history: list[dict[str, Any]],
    ) -> tuple[str, float]:
        cfg = self.config
        legal = LEGAL_ACTIONS.get(state, ACTIONS)
        action, conf = self._raw_decide(state, semantic_state, t_ms, history, cfg)
        if action not in legal:
            action, conf = "hold", 0.5
        return action, conf

    def _raw_decide(
        self,
        state: str,
        semantic_state: dict[str, Any],
        t_ms: int,
        history: list[dict[str, Any]],
        cfg: RuleConfig,
    ) -> tuple[str, float]:
        if state == "listening":
            cue = semantic_state.get("user_cue", "none")
            user_ms = int(semantic_state.get("user_speech_ms", 0))
            last_bc = [h["t_ms"] for h in history if h.get("action") == "backchannel"]
            cooldown_ok = not last_bc or (t_ms - max(last_bc)) >= cfg.backchannel_cooldown_ms
            if (
                cue == "backchannel_cue"
                and user_ms >= cfg.backchannel_min_user_speech_ms
                and cooldown_ok
            ):
                return "backchannel", 0.55
            if (
                cfg.allow_interrupt
                and cue == "long_monologue"
                and user_ms >= cfg.interrupt_after_user_speech_ms
            ):
                return "interrupt", 0.5
            return "continue_listen", 0.6
        if state == "ready_to_speak":
            if semantic_state.get("requires_response"):
                return "speak", 0.6
            return "hold", 0.55
        if state == "speaking":
            return "speak", 0.7
        if state == "interrupted":
            return "hold", 0.7
        if state == "yielding":
            return "hold", 0.7
        if state == "silence":
            return "hold", 0.5
        if state == "backchannel":
            return "continue_listen", 0.6
        return "hold", 0.5
