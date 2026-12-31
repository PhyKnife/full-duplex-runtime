"""轻量时机头：线性 softmax + 温度校准（推理只依赖 numpy）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # 开发环境：允许使用工作区内的 vendor 目录
    import sys
    from pathlib import Path as _Path

    _vendor = _Path(__file__).resolve().parents[2] / ".cache" / "vendor"
    if _vendor.exists() and str(_vendor) not in sys.path:
        sys.path.insert(0, str(_vendor))
    import numpy as np

from runtime.timing_head.features import featurize


class TimingHead:
    """从 JSON 权重加载的时机头；特征名与顺序来自 features.FEATURE_NAMES。"""

    def __init__(self, weights: dict[str, Any]):
        self.classes: list[str] = [str(c) for c in weights["classes"]]
        self.mean = np.array(weights["mean"], dtype=float)
        self.std = np.array(weights["std"], dtype=float)
        self.coef = np.array(weights["coef"], dtype=float)
        self.intercept = np.array(weights["intercept"], dtype=float)
        self.temperature = float(weights.get("temperature", 1.0))
        self.version = str(weights.get("version", "timing-head-v0.1"))

    @classmethod
    def load(cls, path: str | Path) -> "TimingHead":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        m = float(np.max(logits))
        e = np.exp(logits - m)
        return e / e.sum()

    def predict_proba_one(
        self, state: str, semantic_state: dict[str, Any], temperature: float | None = None
    ) -> np.ndarray:
        x = np.array(featurize(state, semantic_state), dtype=float)
        z = (x - self.mean) / self.std
        logits = self.coef @ z + self.intercept
        t = self.temperature if temperature is None else float(temperature)
        return self._softmax(logits / t)

    def predict_one(self, state: str, semantic_state: dict[str, Any]) -> tuple[str, float]:
        p = self.predict_proba_one(state, semantic_state)
        idx = int(np.argmax(p))
        return self.classes[idx], float(p[idx])
