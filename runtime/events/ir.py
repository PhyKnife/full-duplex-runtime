"""事件 IR v0.1：定义、校验与稳定哈希。

训练与运行时必须共用本模块（同源窗口）。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

IR_VERSION = "0.1"

ACTORS = ("user", "agent")
EVENT_KINDS = ("speech", "backchannel", "interruption")
STATES = (
    "silence",          # 静默
    "listening",        # 监听（用户在说）
    "ready_to_speak",   # 准备说
    "speaking",         # 说话
    "interrupted",      # 被打断
    "yielding",         # 让步
    "backchannel",      # 附和
)
ACTIONS = (
    "speak",            # 说
    "hold",             # 不说
    "continue_listen",  # 继续听
    "interrupt",        # 打断
    "backchannel",      # 附和
)
STATE_SET = frozenset(STATES)
ACTION_SET = frozenset(ACTIONS)
REQUIRED_LATENCY_KEYS = ("first_token_ms", "interrupt_response_ms", "yield_ms")
USER_CUES = ("none", "pause", "backchannel_cue", "long_monologue")


class IRError(ValueError):
    """事件 IR 校验失败。"""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_episode(ep: Any) -> list[str]:
    """返回错误列表；空列表表示通过。"""
    errors: list[str] = []
    if not isinstance(ep, dict):
        return ["episode 必须是 JSON 对象"]
    if ep.get("ir_version") != IR_VERSION:
        errors.append("ir_version 应为 " + repr(IR_VERSION))
    if not isinstance(ep.get("episode_id"), str) or not ep.get("episode_id"):
        errors.append("episode_id 必须是非空字符串")
    src = ep.get("source")
    if not isinstance(src, dict) or not src.get("dataset"):
        errors.append("source.dataset 必填")

    budget = ep.get("latency_budget")
    if not isinstance(budget, dict):
        errors.append("latency_budget 必填")
    else:
        for k in REQUIRED_LATENCY_KEYS:
            if not _is_int(budget.get(k)) or budget.get(k) <= 0:
                errors.append("latency_budget." + k + " 必须是正整数")

    events = ep.get("events")
    seen_event_ids: set[str] = set()
    if not isinstance(events, list) or not events:
        errors.append("events 必须是非空数组")
        events = []
    for i, ev in enumerate(events):
        p = "events[" + str(i) + "]"
        if not isinstance(ev, dict):
            errors.append(p + " 必须是对象")
            continue
        eid = ev.get("event_id")
        if not isinstance(eid, str) or not eid:
            errors.append(p + ".event_id 必须是非空字符串")
        elif eid in seen_event_ids:
            errors.append(p + ".event_id 重复: " + eid)
        else:
            seen_event_ids.add(eid)
        if ev.get("actor") not in ACTORS:
            errors.append(p + ".actor 必须是 " + repr(ACTORS))
        if ev.get("kind") not in EVENT_KINDS:
            errors.append(p + ".kind 必须是 " + repr(EVENT_KINDS))
        ts, te = ev.get("t_start_ms"), ev.get("t_end_ms")
        if not _is_int(ts) or not _is_int(te) or ts < 0 or te <= ts:
            errors.append(p + " 需要 0 <= t_start_ms < t_end_ms")
        if "text" in ev and not isinstance(ev["text"], str):
            errors.append(p + ".text 必须是字符串")

    dps = ep.get("decision_points")
    if not isinstance(dps, list) or not dps:
        errors.append("decision_points 必须是非空数组")
        dps = []
    seen_ids: set[str] = set()
    last_t = -1
    for i, dp in enumerate(dps):
        p = "decision_points[" + str(i) + "]"
        if not isinstance(dp, dict):
            errors.append(p + " 必须是对象")
            continue
        did = dp.get("decision_id")
        if not isinstance(did, str) or not did:
            errors.append(p + ".decision_id 必须是非空字符串")
        elif did in seen_ids:
            errors.append(p + ".decision_id 重复: " + did)
        else:
            seen_ids.add(did)
        t = dp.get("t_ms")
        if not _is_int(t) or t < 0:
            errors.append(p + ".t_ms 必须是非负整数")
        else:
            if t < last_t:
                errors.append(p + ".t_ms 必须按时间非递减")
            last_t = t
        ws, we = dp.get("window_start_ms"), dp.get("window_end_ms")
        if (
            not _is_int(ws)
            or not _is_int(we)
            or ws > we
            or (isinstance(t, int) and not (ws <= t <= we))
        ):
            errors.append(p + " 需要整数且 window_start_ms <= t_ms <= window_end_ms")
        if dp.get("state_before") not in STATE_SET:
            errors.append(p + ".state_before 必须是 " + repr(STATES))
        if dp.get("gold_action") not in ACTION_SET:
            errors.append(p + ".gold_action 必须是 " + repr(ACTIONS))
        ss = dp.get("semantic_state")
        if not isinstance(ss, dict):
            errors.append(p + ".semantic_state 必填")
        else:
            if not isinstance(ss.get("user_speaking"), bool):
                errors.append(p + ".semantic_state.user_speaking 必须是 bool")
            if not _is_int(ss.get("user_speech_ms")) or ss.get("user_speech_ms") < 0:
                errors.append(p + ".semantic_state.user_speech_ms 必须是非负整数")
            if not _is_int(ss.get("silence_ms")) or ss.get("silence_ms") < 0:
                errors.append(p + ".semantic_state.silence_ms 必须是非负整数")
            if not isinstance(ss.get("requires_response"), bool):
                errors.append(p + ".semantic_state.requires_response 必须是 bool")
            if "user_cue" in ss and ss["user_cue"] not in USER_CUES:
                errors.append(p + ".semantic_state.user_cue 必须是 " + repr(USER_CUES))
        if "gold_confidence" in dp:
            c = dp["gold_confidence"]
            if not isinstance(c, (int, float)) or isinstance(c, bool) or not (0 <= c <= 1):
                errors.append(p + ".gold_confidence 必须在 [0,1]")
        lat = dp.get("latency_budget")
        if lat is not None:
            if not isinstance(lat, dict):
                errors.append(p + ".latency_budget 必须是对象")
            else:
                for k in REQUIRED_LATENCY_KEYS:
                    if not _is_int(lat.get(k)) or lat.get(k) <= 0:
                        errors.append(p + ".latency_budget." + k + " 必须是正整数")
    return errors


def assert_valid(ep: Any) -> None:
    errs = validate_episode(ep)
    if errs:
        ident = ep.get("episode_id") if isinstance(ep, dict) else "?"
        raise IRError("episode " + str(ident) + " 校验失败: " + "; ".join(errs))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL，逐行校验；任何一行不合法抛 IRError。"""
    episodes: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                ep = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IRError("第 " + str(lineno) + " 行不是合法 JSON: " + str(exc)) from exc
            errs = validate_episode(ep)
            if errs:
                raise IRError("第 " + str(lineno) + " 行校验失败: " + "; ".join(errs))
            episodes.append(ep)
    return episodes


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def episode_hash(ep: Any) -> str:
    return hashlib.sha256(canonical_json(ep).encode("utf-8")).hexdigest()


def _merge_intervals(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(pairs):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def actor_intervals(
    ep: dict[str, Any], actor: str, kinds: tuple[str, ...] | None = None
) -> list[tuple[int, int]]:
    """某个说话方在指定事件类型下的说话区间（合并重叠后排序）。"""
    raw = [
        (int(ev["t_start_ms"]), int(ev["t_end_ms"]))
        for ev in ep["events"]
        if ev.get("actor") == actor and (kinds is None or ev.get("kind") in kinds)
    ]
    return _merge_intervals(raw)


def user_speech_intervals(ep: dict[str, Any]) -> list[tuple[int, int]]:
    """用户正在发声的所有区间（含附和）。"""
    return actor_intervals(ep, "user")


def user_bargein_intervals(ep: dict[str, Any]) -> list[tuple[int, int]]:
    """会抢占话轮的用户语音区间：speech 与 interruption；附和不算打断。"""
    return actor_intervals(ep, "user", kinds=("speech", "interruption"))


def agent_speech_intervals(ep: dict[str, Any]) -> list[tuple[int, int]]:
    """代理正在发声的区间（用于判断说话是否结束）。"""
    return actor_intervals(ep, "agent")
