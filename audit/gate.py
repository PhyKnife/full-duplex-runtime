"""P6 门禁辅助：分位数、总判定、时机头本地延迟基准。"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.timing_head.model import TimingHead  # noqa: E402


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def overall_status(statuses: list[str]) -> str:
    if not statuses:
        return "待测"
    if any(s == "未通过" for s in statuses):
        return "未通过"
    if all(s == "通过" for s in statuses):
        return "通过"
    return "部分通过"


def timing_head_benchmark(
    ir_path: str | Path,
    weights_path: str | Path,
    max_decisions: int = 2000,
) -> dict[str, Any]:
    """本地 CPU 测量时机头单决策延迟（featurize + 线性头 + softmax），对比 P2 TTFT。"""
    head = TimingHead.load(weights_path)
    lat_ms: list[float] = []
    states: dict[str, int] = {}
    n = 0
    with open(ir_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            for dp in ep["decision_points"]:
                t0 = time.perf_counter_ns()
                head.predict_one(dp["state_before"], dp["semantic_state"])
                t1 = time.perf_counter_ns()
                lat_ms.append((t1 - t0) / 1e6)
                states[dp["state_before"]] = states.get(dp["state_before"], 0) + 1
                n += 1
                if n >= max_decisions:
                    break
            if n >= max_decisions:
                break
    return {
        "n_decisions": n,
        "latency_ms_p50": percentile(lat_ms, 0.5),
        "latency_ms_p95": percentile(lat_ms, 0.95),
        "latency_ms_mean": sum(lat_ms) / max(1, len(lat_ms)),
        "platform": "CPU: %s; %d cores" % (platform.platform(), os.cpu_count() or 0),
        "weights": str(weights_path),
        "states": states,
    }
