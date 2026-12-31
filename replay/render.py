"""把回放结果渲染成可读的时间线（文本/表格）。"""
from __future__ import annotations

import json
from typing import Any


def _clip(text: str | None, n: int = 60) -> str:
    t = (text or "").replace("\n", " ").replace("|", "/")
    return t if len(t) <= n else t[: n - 1] + "…"


def render_episode(episode: dict[str, Any], result: dict[str, Any]) -> str:
    lines: list[str] = []
    src = episode.get("source") or {}
    lines.append("# episode: " + str(episode.get("episode_id")))
    lines.append("")
    lines.append("- dataset: " + str(src.get("dataset")) + " | license: " + str(src.get("license")))
    lines.append("- ir_version: " + str(episode.get("ir_version")) + " | policy: " + str(result.get("policy")))
    lines.append("- latency_budget: " + json.dumps(episode.get("latency_budget"), ensure_ascii=False))
    lines.append("")
    lines.append("## events")
    lines.append("")
    lines.append("| t_start | t_end | actor | kind | text |")
    lines.append("|---|---|---|---|---|")
    for ev in episode["events"]:
        lines.append(
            "| %d | %d | %s | %s | %s |"
            % (
                int(ev["t_start_ms"]),
                int(ev["t_end_ms"]),
                ev["actor"],
                ev["kind"],
                _clip(ev.get("text")),
            )
        )
    lines.append("")
    lines.append("## decisions（" + str(result.get("policy")) + "）")
    lines.append("")
    lines.append("| t_ms | state_before | action | gold | ok | conf | yield_ms |")
    lines.append("|---|---|---|---|---|---|---|")
    for d in result["decisions"]:
        ok = "yes" if d["action"] == d["gold_action"] else "NO"
        budget = d.get("latency_budget") or {}
        lines.append(
            "| %d | %s | %s | %s | %s | %.2f | %s |"
            % (
                int(d["t_ms"]),
                d["state_before"],
                d["action"],
                d["gold_action"],
                ok,
                float(d["confidence"]),
                str(budget.get("yield_ms")),
            )
        )
    lines.append("")
    lines.append("- log_hash: " + str(result.get("log_hash")))
    return "\n".join(lines) + "\n"
