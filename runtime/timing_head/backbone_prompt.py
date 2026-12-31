"""把事件 IR 决策点转成 backbone prompt 与可观测时序特征。

只用运行时可观测信息：状态、对话文本、时序、当前用户片段；不使用 gold 派生的 requires_response / user_cue。
"""
from __future__ import annotations

import math
from typing import Any

from runtime.events.ir import STATES

MAX_HISTORY_EVENTS = 6
MAX_TEXT_CHARS = 120


def _clip(text: str | None, n: int = MAX_TEXT_CHARS) -> str:
    t = (text or "").strip().replace("\n", " ")
    return t if len(t) <= n else t[: n - 1] + "…"


def build_prompt(episode: dict[str, Any], dp: dict[str, Any]) -> str:
    t = int(dp["t_ms"])
    ss = dp["semantic_state"]
    events = [ev for ev in episode.get("events", []) if int(ev["t_start_ms"]) < t]
    events.sort(key=lambda e: (int(e["t_start_ms"]), int(e["t_end_ms"])))
    recent = events[-MAX_HISTORY_EVENTS:]
    hist: list[str] = []
    for ev in recent:
        role = "user" if ev.get("actor") == "user" else "assistant"
        ongoing = int(ev["t_start_ms"]) <= t < int(ev["t_end_ms"])
        if ongoing:
            if role == "user":
                text = _clip(ss.get("user_partial_text"))
            else:
                text = ""
            suffix = "（进行中）"
        else:
            text = _clip(ev.get("text"))
            suffix = ""
        if text or suffix:
            hist.append(role + ": " + text + suffix)
    lines = ["以下是一次全双工对话在决策时刻的可观测信息。", "", "对话记录（截至当前时刻）："]
    if hist:
        lines.extend(hist)
    else:
        lines.append("（无）")
    lines.append("")
    lines.append("当前状态：" + str(dp["state_before"]))
    lines.append("用户正在说话：" + ("是" if ss.get("user_speaking") else "否"))
    lines.append("用户已连续说话：" + str(int(ss.get("user_speech_ms", 0))) + " ms")
    lines.append("距用户上次说话结束：" + str(int(ss.get("silence_ms", 0))) + " ms")
    lines.append("当前轮次：" + str(int(ss.get("turn_index", 0))))
    partial = (ss.get("user_partial_text") or "").strip()
    lines.append("用户当前发言片段：" + (partial or "无"))
    return "\n".join(lines)


OBSERVABLE_NAMES: list[str] = (
    ["state=" + s for s in STATES]
    + [
        "user_speaking",
        "log_user_speech_ms",
        "log_silence_ms",
        "log_turn_index",
        "partial_char_len",
        "last_user_len",
        "last_agent_len",
        "last_user_question",
    ]
)


def observable_features(state: str, semantic_state: dict[str, Any]) -> list[float]:
    ss = semantic_state
    feats = [1.0 if state == s else 0.0 for s in STATES]
    feats += [
        1.0 if ss.get("user_speaking") else 0.0,
        math.log1p(max(0, int(ss.get("user_speech_ms", 0)))) / 10.0,
        math.log1p(max(0, int(ss.get("silence_ms", 0)))) / 10.0,
        math.log1p(max(0, int(ss.get("turn_index", 0)))) / 5.0,
        min(len(str(ss.get("user_partial_text") or "")), 200) / 50.0,
        min(len(str(ss.get("last_user_text") or "")), 200) / 50.0,
        min(len(str(ss.get("last_agent_text") or "")), 200) / 50.0,
        1.0 if str(ss.get("last_user_text") or "").strip().endswith("?") else 0.0,
    ]
    return feats
