"""把时机头包装成与 RulePolicy 同接口的回放策略。"""
from __future__ import annotations

from typing import Any

from runtime.timing_head.model import TimingHead


class HeadPolicy:
    def __init__(self, head: TimingHead):
        self.head = head
        self.name = "timing-head-" + head.version

    def decide(
        self,
        *,
        state: str,
        semantic_state: dict[str, Any],
        t_ms: int,
        history: list[dict[str, Any]],
    ) -> tuple[str, float]:
        action, confidence = self.head.predict_one(state, semantic_state)
        return action, confidence
