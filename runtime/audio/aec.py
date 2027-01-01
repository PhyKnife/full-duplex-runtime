"""AEC 回环检查（P7.1）：参考播放信号 vs 麦克风采集的归一化互相关与回采能量比。

用途：在 duplex 模式下，先播放一段已知参考音（默认 440Hz 音调），同时采集麦克风；
若麦克风里出现与参考信号高度相关且能量可观的成分（说明浏览器 AEC 没压住系统自己的声音），
则判定回环检查失败 → 保持 push-to-talk，禁用打断判定（docs/P7.md §3.3 / PLAN §5 风险表）。
"""
from __future__ import annotations

import math
from typing import Any

try:
    import numpy as np
except ImportError:  # 开发环境允许使用工作区 vendor 目录
    import sys
    from pathlib import Path as _Path

    _vendor = _Path(__file__).resolve().parents[2] / ".cache" / "vendor"
    if _vendor.exists() and str(_vendor) not in sys.path:
        sys.path.insert(0, str(_vendor))
    import numpy as np

SAMPLE_RATE = 16000
DEFAULT_FREQ = 440.0
DEFAULT_AMP = 0.25
DEFAULT_DURATION_MS = 1500


def pcm16_to_float(pcm: bytes) -> "np.ndarray":
    if not pcm:
        return np.zeros(0, dtype="float32")
    n = len(pcm) // 2
    return np.frombuffer(pcm[: n * 2], dtype="<i2").astype("float32") / 32768.0


def tone_pcm(
    duration_ms: int = DEFAULT_DURATION_MS,
    freq: float = DEFAULT_FREQ,
    amp: float = DEFAULT_AMP,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    t = np.arange(n, dtype="float64") / float(sample_rate)
    wave = np.clip(amp, 0.0, 1.0) * np.sin(2.0 * math.pi * float(freq) * t)
    return (wave * 32767.0).astype("<i2").tobytes()


def _positive_lags_corr(ref: "np.ndarray", mic: "np.ndarray", max_lag: int) -> tuple["np.ndarray", "np.ndarray"]:
    """返回 (lags, 归一化相关)；corr[k] = sum ref[i]*mic[i+k]（k>=0）。"""
    n = len(ref) + len(mic) - 1
    nfft = 1 << (n - 1).bit_length()
    R = np.fft.rfft(ref, nfft)
    M = np.fft.rfft(mic, nfft)
    c = np.fft.irfft(np.conj(R) * M, nfft)
    lags = np.arange(0, min(max_lag, len(mic) - 1) + 1)
    full = lags + len(ref) <= len(mic)
    lags = lags[full]
    if len(lags) == 0:
        return lags, np.zeros(0, dtype="float64")
    c = c[lags]
    ref_energy = float(np.sum(ref.astype("float64") * ref.astype("float64")))
    mic2 = np.concatenate([[0.0], np.cumsum(mic.astype("float64") * mic.astype("float64"))])
    seg_energy = mic2[lags + len(ref)] - mic2[lags]
    denom = np.sqrt(np.maximum(ref_energy * seg_energy, 1e-18))
    return lags, np.abs(c) / denom


def analyze_loopback(
    reference_pcm: bytes,
    mic_pcm: bytes,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_lag_ms: int = 400,
    corr_threshold: float = 0.5,
    echo_ratio_threshold: float = 0.2,
    min_capture_ratio: float = 0.5,
) -> dict[str, Any]:
    """分析回环。返回 passed、corr_max、lag_ms、echo_ratio 与判定阈值。"""
    ref = pcm16_to_float(reference_pcm)
    mic = pcm16_to_float(mic_pcm)
    out: dict[str, Any] = {
        "passed": False,
        "reason": "ok",
        "corr_max": 0.0,
        "lag_ms": 0.0,
        "echo_ratio": 0.0,
        "reference_ms": round(len(ref) * 1000.0 / sample_rate, 1),
        "mic_ms": round(len(mic) * 1000.0 / sample_rate, 1),
        "corr_threshold": corr_threshold,
        "echo_ratio_threshold": echo_ratio_threshold,
    }
    if len(ref) == 0 or len(mic) == 0:
        out["reason"] = "empty_reference_or_mic"
        return out
    if len(mic) < max(1, int(len(ref) * min_capture_ratio)):
        out["reason"] = "insufficient_capture"
        return out
    max_lag = int(sample_rate * max_lag_ms / 1000)
    lags, norm = _positive_lags_corr(ref, mic, max_lag)
    if len(lags) == 0:
        out["reason"] = "mic_shorter_than_reference"
        return out
    best = int(np.argmax(norm))
    lag = int(lags[best])
    corr = float(norm[best])
    mic_seg = mic[lag: lag + len(ref)]
    ref_rms = float(np.sqrt(np.mean(ref.astype("float64") ** 2)))
    mic_rms = float(np.sqrt(np.mean(mic_seg.astype("float64") ** 2)))
    echo_ratio = mic_rms / (ref_rms + 1e-12)
    passed = not (corr >= corr_threshold and echo_ratio >= echo_ratio_threshold)
    out.update(
        {
            "passed": bool(passed),
            "reason": "ok" if passed else "echo_detected",
            "corr_max": round(corr, 4),
            "lag_ms": round(lag * 1000.0 / sample_rate, 1),
            "echo_ratio": round(echo_ratio, 4),
        }
    )
    return out
