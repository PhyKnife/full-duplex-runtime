"""P7 可切换适配器接口与 stub 实现（VAD / ASR / LLM / TTS / Transport）。

音频统一 16kHz mono PCM16 little-endian，帧长 40ms（640 samples / 1280 bytes）。
接口按 docs/P7.md §1.2，额外传入会话时间戳 `t_ms`（帧结束时间）用于统一时间轴。
真实实现（Silero VAD / faster-whisper）延迟加载依赖，stub 实现零重型依赖。
"""
from __future__ import annotations

import abc
import array
import asyncio
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterable

SAMPLE_RATE = 16000
FRAME_MS = 40
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 640
FRAME_BYTES = FRAME_SAMPLES * 2  # 1280
VAD_CHUNK_SAMPLES = 512  # Silero 16k 要求 512 samples（32ms）
VAD_CHUNK_BYTES = VAD_CHUNK_SAMPLES * 2


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def frame_duration_ms(frame: bytes) -> int:
    """PCM16 帧时长（毫秒，四舍五入）。"""
    samples = len(frame) // 2
    return int(round(samples * 1000.0 / SAMPLE_RATE))


def pcm16_rms(frame: bytes) -> float:
    """归一化 RMS 能量（0..1）。"""
    n = len(frame) // 2
    if n <= 0:
        return 0.0
    pcm = array.array("h")
    pcm.frombytes(frame[: n * 2])
    if sys.byteorder != "little":
        pcm.byteswap()
    total = 0
    for v in pcm:
        total += v * v
    return math.sqrt(total / n) / 32768.0


def silence_frame(ms: int = FRAME_MS) -> bytes:
    samples = int(SAMPLE_RATE * ms / 1000)
    return b"\x00\x00" * samples


@dataclass
class VadEvent:
    kind: str  # speech_start | speech_end
    t_ms: int  # 真实声学边界（帧级精度）
    detect_t_ms: int = 0  # 检测/确认时间
    prob: float = 0.0
    energy: float = 0.0


@dataclass
class AsrWord:
    text: str
    start_ms: int
    end_ms: int
    prob: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "text": self.text,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
        }
        if self.prob is not None:
            d["prob"] = round(float(self.prob), 4)
        return d


@dataclass
class AsrEvent:
    kind: str  # partial | committed
    t_ms: int  # 检测/产出时间（会话时钟）
    event_t_ms: int  # 真实声学边界（词尾时间）
    text: str = ""
    words: list[AsrWord] = field(default_factory=list)
    language: str | None = None
    raw_last_word_end_ms: int | None = None  # 能量校正前的末词 end（审计用）
    energy_refined: bool = False


def refine_last_word_end(
    pcm16k: bytes,
    base_ms: int,
    end_ms_abs: int,
    *,
    energy_floor: float = 0.015,
    max_extend_ms: int = 300,
    frame_ms: int = 20,
    max_gap_ms: int = 40,
) -> int:
    """ASR 末词 end 的能量校正（只向后延伸，最多 max_extend_ms）。

    背景（2027-01-02 手动 Case C 录音诊断）：真实中文语音下 faster-whisper base 的末词
    end 系统性偏早约 120–165ms，而末词之后仍有明显语音能量。这里以 20ms 帧 RMS、
    噪声自适应门槛（max(energy_floor, 2.5*P10)）把末词 end 延伸到连续语音能量尾；
    只延伸不缩短，若末词 end 已落在静音帧则不改。原始 end 会记录到时间轴
    (`raw_last_word_end_ms`/`energy_refined`) 供审计。对齐阈值与口径不变。
    """
    import numpy as np

    if not pcm16k or max_extend_ms <= 0 or frame_ms <= 0:
        return int(end_ms_abs)
    samples = np.frombuffer(pcm16k, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(SAMPLE_RATE * frame_ms / 1000)
    if n <= 0:
        return int(end_ms_abs)
    n_frames = len(samples) // n
    if n_frames <= 0:
        return int(end_ms_abs)
    rms = np.sqrt(np.mean(samples[: n_frames * n].reshape(n_frames, n) ** 2, axis=1))
    noise = float(np.percentile(rms, 10))
    floor = max(float(energy_floor), 2.5 * noise)
    idx = int((int(end_ms_abs) - int(base_ms)) // frame_ms)
    if idx < 0 or idx >= n_frames:
        return int(end_ms_abs)
    max_end_abs = int(end_ms_abs) + int(max_extend_ms)
    max_gap_frames = max(1, int(max_gap_ms) // frame_ms)
    start = None
    for k in range(idx, min(n_frames, idx + max_gap_frames + 1)):
        if int(base_ms + (k + 1) * frame_ms) > max_end_abs:
            break
        if rms[k] >= floor:
            start = k
            break
    if start is None:
        return int(end_ms_abs)
    last = start
    j = start + 1
    while j < n_frames and int(base_ms + (j + 1) * frame_ms) <= max_end_abs:
        if rms[j] < floor:
            break
        last = j
        j += 1
    refined = int(base_ms + (last + 1) * frame_ms)
    return max(int(end_ms_abs), refined)


# --------------------------------------------------------------------------- #
# VAD
# --------------------------------------------------------------------------- #
class VADAdapter(abc.ABC):
    name = "vad-base"

    @abc.abstractmethod
    def push(self, frame: bytes, t_ms: int, audio_t_ms: int | None = None) -> list[VadEvent]:
        """喂一帧音频（t_ms 为帧结束的墙钟会话时间；audio_t_ms 为同源音频采样时钟，
        用于 event_t_ms，避免双工长会话中采样时钟与墙钟漂移混用）。"""

    def flush(self, t_ms: int) -> list[VadEvent]:
        """音频流结束/按键抬起时强制结束当前语音段。"""
        return []

    def reset(self) -> None:
        pass

    def last_voiced_audio_ms(self) -> int | None:
        """当前语音段最近一个“有语音”块的结束时间（音频采样时钟）。

        用于把“持续说话时长”限定为有声时长：VAD 的 min_silence 尾静默不应把短附和
        放大到持续说话门槛（例如 448ms 的“嗯嗯嗯”+尾静默被算成 600ms）。
        """
        return None


class StubVAD(VADAdapter):
    """能量阈值 VAD（测试与无依赖降级用）。"""

    name = "stub-vad-v0.1"

    def __init__(self, threshold: float = 0.01, min_speech_ms: int = 160, min_silence_ms: int = 240):
        self.threshold = float(threshold)
        self.min_speech_ms = int(min_speech_ms)
        self.min_silence_ms = int(min_silence_ms)
        self._speaking = False
        self._speech_start_t: int | None = None
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._last_speech_t: int | None = None
        self._pending_prob = 0.0
        self._pending_energy = 0.0
        self._last_wall_t = 0

    def _prob(self, energy: float) -> float:
        if self.threshold <= 0:
            return 1.0 if energy > 0 else 0.0
        return float(min(1.0, energy / (self.threshold * 3.0)))

    def push(self, frame: bytes, t_ms: int, audio_t_ms: int | None = None) -> list[VadEvent]:
        wall = int(t_ms)
        at = int(audio_t_ms) if audio_t_ms is not None else wall
        self._last_wall_t = wall
        dur = frame_duration_ms(frame)
        energy = pcm16_rms(frame)
        prob = self._prob(energy)
        is_speech = energy >= self.threshold
        events: list[VadEvent] = []
        if not self._speaking:
            if is_speech:
                if self._speech_start_t is None:
                    self._speech_start_t = at - dur
                    self._speech_ms = 0.0
                self._speech_ms += dur
                self._last_speech_t = at
                self._pending_prob = prob
                self._pending_energy = energy
                if self._speech_ms >= self.min_speech_ms:
                    self._speaking = True
                    self._silence_ms = 0.0
                    events.append(
                        VadEvent(
                            "speech_start",
                            int(self._speech_start_t),
                            detect_t_ms=wall,
                            prob=round(prob, 4),
                            energy=round(energy, 4),
                        )
                    )
            else:
                self._speech_start_t = None
                self._speech_ms = 0.0
                self._last_speech_t = None
        else:
            if is_speech:
                self._last_speech_t = at
                self._silence_ms = 0.0
            else:
                self._silence_ms += dur
                if self._silence_ms >= self.min_silence_ms:
                    end_t = self._last_speech_t if self._last_speech_t is not None else at - dur
                    self._speaking = False
                    self._silence_ms = 0.0
                    self._speech_start_t = None
                    self._speech_ms = 0.0
                    self._last_speech_t = None
                    events.append(
                        VadEvent(
                            "speech_end",
                            int(end_t),
                            detect_t_ms=wall,
                            prob=round(prob, 4),
                            energy=round(energy, 4),
                        )
                    )
        return events

    def last_voiced_audio_ms(self) -> int | None:
        return None if self._last_speech_t is None else int(self._last_speech_t)

    def flush(self, t_ms: int) -> list[VadEvent]:
        events: list[VadEvent] = []
        if self._speaking:
            end_t = self._last_speech_t if self._last_speech_t is not None else t_ms
            events.append(
                VadEvent(
                    "speech_end",
                    int(end_t),
                    detect_t_ms=int(t_ms),
                    prob=round(self._pending_prob, 4),
                    energy=round(self._pending_energy, 4),
                )
            )
            self._speaking = False
            self._silence_ms = 0.0
            self._speech_start_t = None
            self._speech_ms = 0.0
            self._last_speech_t = None
        elif self._speech_start_t is not None and self._speech_ms > 0:
            # 未达 min_speech 的短语音：补发 start/end，避免 ptt 短句被吞
            events.append(
                VadEvent(
                    "speech_start",
                    int(self._speech_start_t),
                    detect_t_ms=int(self._last_wall_t or t_ms),
                    prob=round(self._pending_prob, 4),
                    energy=round(self._pending_energy, 4),
                )
            )
            events.append(
                VadEvent(
                    "speech_end",
                    int(self._last_speech_t if self._last_speech_t is not None else t_ms),
                    detect_t_ms=int(t_ms),
                    prob=round(self._pending_prob, 4),
                    energy=round(self._pending_energy, 4),
                )
            )
            self._speech_start_t = None
            self._speech_ms = 0.0
            self._last_speech_t = None
        return events

    def reset(self) -> None:
        self._speaking = False
        self._speech_start_t = None
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._last_speech_t = None
        self._pending_prob = 0.0
        self._pending_energy = 0.0


class SileroVAD(VADAdapter):
    """Silero VAD（ONNX，CPU）。延迟导入 onnxruntime / silero_vad。"""

    name = "silero-vad-onnx"

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_ms: int = 200,
        min_silence_ms: int = 300,
        energy_floor: float = 0.015,
        model: Any | None = None,
    ):
        self.threshold = float(threshold)
        self.min_speech_ms = int(min_speech_ms)
        self.min_silence_ms = int(min_silence_ms)
        # 结束边界用“概率高且能量达标”的最后一块（过滤呼吸/混响尾音，避免 speech_end 晚于 ASR 词尾）
        self.energy_floor = float(energy_floor)
        self._model = model
        self._buf = b""
        self._speaking = False
        self._speech_start_ms: float | None = None
        self._last_speech_ms: float | None = None
        self._last_voiced_ms: float | None = None
        self._silence_ms = 0.0
        self._pending_speech_ms = 0.0
        self._stream_start_t: float | None = None
        self._samples_done = 0
        self._last_prob = 0.0

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import numpy as np  # noqa: F401
            from silero_vad import load_silero_vad
        except Exception as exc:  # pragma: no cover - 依赖缺失时的清晰报错
            raise RuntimeError(
                "SileroVAD 需要 silero_vad + onnxruntime（见 scripts/setup_p7_env.sh）: " + str(exc)
            ) from exc
        self._model = load_silero_vad(onnx=True)
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def _model_prob(self, chunk_bytes: bytes) -> float:
        import numpy as np
        import torch

        audio = np.frombuffer(chunk_bytes, dtype=np.int16).astype("float32") / 32768.0
        x = torch.from_numpy(audio).unsqueeze(0)  # (1, 512)
        out = self._model(x, SAMPLE_RATE)
        if hasattr(out, "item"):
            return float(out.item())
        return float(out)

    def push(self, frame: bytes, t_ms: int, audio_t_ms: int | None = None) -> list[VadEvent]:
        self._load()
        dur = frame_duration_ms(frame)
        if self._stream_start_t is None:
            anchor = int(audio_t_ms) if audio_t_ms is not None else int(t_ms)
            self._stream_start_t = float(anchor - dur)
        events: list[VadEvent] = []
        self._buf += frame
        while len(self._buf) >= VAD_CHUNK_BYTES:
            chunk = self._buf[:VAD_CHUNK_BYTES]
            self._buf = self._buf[VAD_CHUNK_BYTES:]
            # 连续音频流内按采样时钟推进（与 ASR 词时间戳同基准，不受帧到达抖动影响）；
            # 流起点在 PTT 断开/长静默/flush 后按新会话时间重置（见 push 开头与 flush）。
            chunk_start_ms = self._stream_start_t + self._samples_done * 1000.0 / SAMPLE_RATE
            chunk_end_ms = chunk_start_ms + VAD_CHUNK_SAMPLES * 1000.0 / SAMPLE_RATE
            self._samples_done += VAD_CHUNK_SAMPLES
            prob = self._model_prob(chunk)
            self._last_prob = prob
            energy = pcm16_rms(chunk)
            # 起点/持续都要求“概率≥阈值 且 能量≥floor”：低能量近静音（静音/回声/噪声）即使
            # Silero 概率偏高也不应触发语音段，否则会把静音喂给 ASR 造成幻听文本。
            is_speech = prob >= self.threshold and energy >= self.energy_floor
            if is_speech:
                self._last_voiced_ms = chunk_end_ms
            if not self._speaking:
                if is_speech:
                    if self._speech_start_ms is None:
                        self._speech_start_ms = chunk_start_ms
                        self._pending_speech_ms = 0.0
                    self._pending_speech_ms += VAD_CHUNK_SAMPLES * 1000.0 / SAMPLE_RATE
                    self._last_speech_ms = chunk_end_ms
                    if self._pending_speech_ms >= self.min_speech_ms:
                        self._speaking = True
                        self._silence_ms = 0.0
                        events.append(
                            VadEvent(
                                "speech_start",
                                int(round(self._speech_start_ms or chunk_start_ms)),
                                detect_t_ms=int(t_ms),
                                prob=round(prob, 4),
                                energy=round(energy, 4),
                            )
                        )
                else:
                    self._speech_start_ms = None
                    self._pending_speech_ms = 0.0
                    self._last_speech_ms = None
            else:
                if is_speech:
                    self._last_speech_ms = chunk_end_ms
                    self._silence_ms = 0.0
                else:
                    self._silence_ms += VAD_CHUNK_SAMPLES * 1000.0 / SAMPLE_RATE
                    if self._silence_ms >= self.min_silence_ms:
                        end_ms = (
                            self._last_voiced_ms
                            if self._last_voiced_ms is not None
                            else (
                                self._last_speech_ms
                                if self._last_speech_ms is not None
                                else chunk_start_ms
                            )
                        )
                        self._speaking = False
                        self._silence_ms = 0.0
                        self._speech_start_ms = None
                        self._pending_speech_ms = 0.0
                        self._last_speech_ms = None
                        self._last_voiced_ms = None
                        events.append(
                            VadEvent(
                                "speech_end",
                                int(round(end_ms)),
                                detect_t_ms=int(t_ms),
                                prob=round(prob, 4),
                                energy=round(energy, 4),
                            )
                        )
        return events

    def flush(self, t_ms: int) -> list[VadEvent]:
        events: list[VadEvent] = []
        if self._speaking:
            end_ms = self._last_voiced_ms if self._last_voiced_ms is not None else self._last_speech_ms
            if end_ms is None and self._stream_start_t is not None:
                end_ms = self._stream_start_t + self._samples_done * 1000.0 / SAMPLE_RATE
            events.append(
                VadEvent(
                    "speech_end",
                    int(round(end_ms if end_ms is not None else t_ms)),
                    detect_t_ms=int(t_ms),
                    prob=round(self._last_prob, 4),
                    energy=0.0,
                )
            )
            self._speaking = False
            self._silence_ms = 0.0
            self._speech_start_ms = None
            self._pending_speech_ms = 0.0
            self._last_speech_ms = None
            self._last_voiced_ms = None
        elif self._speech_start_ms is not None and self._pending_speech_ms > 0:
            end_ms = self._last_voiced_ms if self._last_voiced_ms is not None else self._last_speech_ms
            if end_ms is None and self._stream_start_t is not None:
                end_ms = self._stream_start_t + self._samples_done * 1000.0 / SAMPLE_RATE
            events.append(
                VadEvent(
                    "speech_start",
                    int(round(self._speech_start_ms)),
                    detect_t_ms=int(round(self._speech_start_ms)),
                    prob=round(self._last_prob, 4),
                    energy=0.0,
                )
            )
            events.append(
                VadEvent(
                    "speech_end",
                    int(round(end_ms if end_ms is not None else t_ms)),
                    detect_t_ms=int(t_ms),
                    prob=round(self._last_prob, 4),
                    energy=0.0,
                )
            )
            self._speech_start_ms = None
            self._pending_speech_ms = 0.0
            self._last_speech_ms = None
            self._last_voiced_ms = None
        # 一次音频流结束（PTT 松开）：丢弃尾帧并重置流时钟，下一次按下按新会话时间起算
        self._buf = b""
        self._stream_start_t = None
        self._samples_done = 0
        return events

    def last_voiced_audio_ms(self) -> int | None:
        return None if self._last_voiced_ms is None else int(round(self._last_voiced_ms))

    def reset(self) -> None:
        self._buf = b""
        self._speaking = False
        self._speech_start_ms = None
        self._last_speech_ms = None
        self._last_voiced_ms = None
        self._silence_ms = 0.0
        self._pending_speech_ms = 0.0
        self._stream_start_t = None
        self._samples_done = 0
        self._last_prob = 0.0
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()


def warmup_silero_vad() -> None:
    """预热 Silero VAD：提前导入 torch/numpy/onnxruntime 并做一次推理。

    否则首帧会在服务端事件循环里执行 `import torch`/首次 ONNX 推理（实测约 1s），
    导致这 1s 内到达的音频帧时间戳被压缩，VAD 与 ASR 的段起点锚点不一致
    （手动 Case C 会话 p7-20270102-143341-4198df 观察到 968ms 偏差）。
    """
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad(onnx=True)
    try:
        model(torch.zeros(1, VAD_CHUNK_SAMPLES, dtype=torch.float32), SAMPLE_RATE)
    except Exception:
        # 推理失败不影响后续按需加载；只做预热
        pass


# --------------------------------------------------------------------------- #
# ASR
# --------------------------------------------------------------------------- #
class ASRAdapter(abc.ABC):
    name = "asr-base"

    @abc.abstractmethod
    def push(
        self, frame: bytes, t_ms: int, speech: bool = False, suppress_partial: bool = False
    ) -> list[AsrEvent]:
        """喂一帧；speech 表示 VAD 当前判定用户正在说话。

        suppress_partial=True：只把帧缓冲进当前语音段、不产出 partial（PTT 释放/VAD 说完后
        的收尾期用，避免排队中的 partial 转写拖慢最终 committed）。committed 仍由 flush 产出。
        """

    @abc.abstractmethod
    def flush(self, t_ms: int) -> list[AsrEvent]:
        """结束当前语音段并产出 committed。"""

    def reset(self) -> None:
        pass


class _SegmentBuffer:
    """ASR 的语音段缓冲：保留 preroll，按 speech 开关切段。"""

    def __init__(self, preroll_ms: int = 300):
        self.preroll_ms = int(preroll_ms)
        self._preroll: list[tuple[int, bytes]] = []
        self._segment: list[tuple[int, bytes]] = []
        self.active = False
        self._speech_start_t: int | None = None
        self._last_speech_t: int | None = None

    def push(self, frame: bytes, t_ms: int, speech: bool) -> None:
        dur = frame_duration_ms(frame)
        if not self.active:
            self._preroll.append((t_ms, frame))
            while len(self._preroll) > 1:
                total = sum(frame_duration_ms(f) for _, f in self._preroll)
                if total <= self.preroll_ms + dur:
                    break
                self._preroll.pop(0)
            if speech:
                self.active = True
                self._segment = list(self._preroll)
                self._preroll = []
                self._speech_start_t = t_ms - dur
                self._last_speech_t = t_ms
            return
        self._segment.append((t_ms, frame))
        if speech:
            self._last_speech_t = t_ms
        del dur

    def finalize(self) -> tuple[list[tuple[int, bytes]], int, int]:
        seg = self._segment
        start_t = self._speech_start_t
        last_t = self._last_speech_t
        self._segment = []
        self._preroll = []
        self.active = False
        self._speech_start_t = None
        self._last_speech_t = None
        if start_t is None:
            start_t = seg[0][0] - frame_duration_ms(seg[0][1]) if seg else 0
        if last_t is None:
            last_t = seg[-1][0] if seg else start_t
        return seg, int(start_t), int(last_t)

    def clear(self) -> None:
        self._preroll = []
        self._segment = []
        self.active = False
        self._speech_start_t = None
        self._last_speech_t = None


_CJK_SPLIT = re.compile(r"[A-Za-z0-9']+|[\u4e00-\u9fff]")


def _split_words(text: str) -> list[str]:
    return _CJK_SPLIT.findall(text or "")


def _join_words(tokens: Iterable[str], original: str) -> str:
    """CJK 直接拼接、英文单词间加空格；简单按原串前缀取更可靠。

    这里用前缀匹配原串，保留原始标点/空格：partial 取前 n 个 token 对应的原串前缀。
    """
    tokens = list(tokens)
    if not tokens:
        return ""
    # 找到第 n 个 token 在原串中的结束位置
    count = 0
    for i, ch in enumerate(original):
        if _CJK_SPLIT.match(ch):
            count += 1
            # 英文单词连续字符只计一次
            if ch.isascii() and i + 1 < len(original) and _CJK_SPLIT.match(original[i + 1]):
                continue
            if count >= len(tokens):
                return original[: i + 1].strip()
    return original.strip()


class StubASR(ASRAdapter):
    """脚本化 ASR：按语音段时长产出 partial / committed + 词时间戳。"""

    name = "stub-asr-v0.1"

    def __init__(
        self,
        phrase: str = "你好，请介绍一下你自己。",
        phrases: list[str] | None = None,
        word_ms: int = 180,
        partial_step_ms: int = 320,
        preroll_ms: int = 300,
        energy_threshold: float = 0.01,
    ):
        self.phrases = list(phrases) if phrases else [phrase]
        self.word_ms = int(word_ms)
        self.partial_step_ms = int(partial_step_ms)
        self.energy_threshold = float(energy_threshold)
        self._buf = _SegmentBuffer(preroll_ms)
        self._phrase_idx = 0
        self._next_partial_ms = 0
        self._last_partial_tokens = 0
        self._last_voiced_t: int | None = None

    def _current_phrase(self) -> str:
        return self.phrases[self._phrase_idx % len(self.phrases)]

    def _voiced_end(self, fallback: int) -> int:
        if self._last_voiced_t is not None:
            return int(self._last_voiced_t)
        return int(fallback)

    def _commit(self, t_ms: int) -> AsrEvent:
        seg, start_t, last_t = self._buf.finalize()
        end_t = max(int(start_t), self._voiced_end(int(last_t)))
        phrase = self._current_phrase()
        self._phrase_idx += 1
        words = _split_words(phrase)
        n = len(words)
        duration = max(1, end_t - start_t)
        step = duration / max(1, n)
        out: list[AsrWord] = []
        for i, w in enumerate(words):
            ws = start_t + int(round(i * step))
            we = start_t + int(round(min(duration, (i + 1) * step)))
            out.append(AsrWord(w, ws, max(ws + 1, we), None))
        event_t = out[-1].end_ms if out else end_t
        self._next_partial_ms = 0
        self._last_partial_tokens = 0
        self._last_voiced_t = None
        return AsrEvent("committed", int(t_ms), int(event_t), text=phrase, words=out, language="stub")

    def _partial(self, t_ms: int) -> AsrEvent | None:
        if not self._buf.active:
            return None
        start_t = self._buf._speech_start_t
        last_t = self._buf._last_speech_t
        if start_t is None or last_t is None:
            return None
        voiced_end = self._voiced_end(int(last_t))
        phrase = self._current_phrase()
        tokens = _split_words(phrase)
        elapsed = max(0, voiced_end - int(start_t))
        k = min(len(tokens), max(1, elapsed // self.word_ms))
        if k <= self._last_partial_tokens and elapsed < self._next_partial_ms:
            return None
        self._last_partial_tokens = k
        self._next_partial_ms = elapsed + self.partial_step_ms
        text = _join_words(tokens[:k], phrase)
        return AsrEvent("partial", int(t_ms), int(voiced_end), text=text, words=[], language="stub")

    def push(
        self, frame: bytes, t_ms: int, speech: bool = False, suppress_partial: bool = False
    ) -> list[AsrEvent]:
        events: list[AsrEvent] = []
        was_active = self._buf.active
        self._buf.push(frame, t_ms, speech)
        if self._buf.active:
            # 以真实有声音的最后一帧为词尾边界（首尾静音不计入词时间戳）
            if speech and pcm16_rms(frame) >= self.energy_threshold:
                self._last_voiced_t = int(t_ms)
            start_t = self._buf._speech_start_t
            last_t = self._buf._last_speech_t
            elapsed = (
                (self._voiced_end(int(last_t)) - int(start_t))
                if start_t is not None and last_t is not None
                else 0
            )
            if not suppress_partial and ((not was_active) or elapsed >= self._next_partial_ms):
                ev = self._partial(t_ms)
                if ev is not None:
                    events.append(ev)
        elif was_active and not speech:
            events.append(self._commit(t_ms))
        return events

    def flush(self, t_ms: int) -> list[AsrEvent]:
        if not self._buf.active and not self._buf._preroll:
            return []
        if not self._buf.active:
            self._buf.clear()
            return []
        return [self._commit(t_ms)]

    def reset(self) -> None:
        self._buf.clear()
        self._next_partial_ms = 0
        self._last_partial_tokens = 0
        self._last_voiced_t = None


class FasterWhisperASR(ASRAdapter):
    """faster-whisper 伪流式 ASR（分块 partial + 段尾 committed + 词时间戳）。"""

    name = "faster-whisper-base"

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        partial_interval_ms: int = 600,
        max_buffer_ms: int = 15000,
        model_dir: str | None = None,
        download_root: str | None = None,
        preroll_ms: int = 800,
        model: Any | None = None,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        # 会话时间轴 session_start.asr 记录此名称：让证据看得出 ASR 是否用了 GPU（CPU=慢）
        self.name = "faster-whisper-%s/%s/%s" % (model_size, device, compute_type)
        self.language = language
        self.partial_interval_ms = int(partial_interval_ms)
        self.max_buffer_ms = int(max_buffer_ms)
        self.model_dir = model_dir
        self.download_root = download_root
        self._model = model
        self._buf = _SegmentBuffer(preroll_ms)
        self._next_partial_t = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import numpy  # noqa: F401
            from faster_whisper import WhisperModel
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "FasterWhisperASR 需要 faster-whisper + ctranslate2（见 scripts/setup_p7_env.sh）: "
                + str(exc)
            ) from exc
        kwargs: dict[str, Any] = {}
        if self.download_root:
            kwargs["download_root"] = str(self.download_root)
        source = self.model_dir or self.model_size
        self._model = WhisperModel(source, device=self.device, compute_type=self.compute_type, **kwargs)

    def _transcribe(
        self, seg: list[tuple[int, bytes]]
    ) -> tuple[str, list[AsrWord], str | None, int | None, bool]:
        import numpy as np

        self._load()
        pcm = b"".join(f for _, f in seg)
        audio = np.frombuffer(pcm, dtype=np.int16).astype("float32") / 32768.0
        base_ms = seg[0][0] - frame_duration_ms(seg[0][1]) if seg else 0
        segments, info = self._model.transcribe(
            audio,
            language=self.language,
            word_timestamps=True,
            vad_filter=False,
            beam_size=1,
            condition_on_previous_text=False,
        )
        texts: list[str] = []
        words: list[AsrWord] = []
        for s in segments:
            texts.append(getattr(s, "text", "") or "")
            for w in getattr(s, "words", None) or []:
                wt = (getattr(w, "word", "") or "").strip()
                if not wt:
                    continue
                ws = int(base_ms + float(getattr(w, "start", 0.0)) * 1000.0)
                we = int(base_ms + float(getattr(w, "end", 0.0)) * 1000.0)
                words.append(
                    AsrWord(
                        wt,
                        max(0, ws),
                        max(max(0, ws) + 1, we),
                        getattr(w, "probability", None),
                    )
                )
        lang = getattr(info, "language", None)
        raw_last_end = None
        refined = False
        if words:
            raw_last_end = int(words[-1].end_ms)
            new_end = refine_last_word_end(pcm, base_ms, raw_last_end)
            if new_end > raw_last_end:
                last = words[-1]
                words[-1] = AsrWord(last.text, last.start_ms, new_end, last.prob)
                refined = True
        return "".join(texts).strip(), words, lang, raw_last_end, refined

    def _trim(self, seg: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
        if not seg:
            return seg
        total = sum(frame_duration_ms(f) for _, f in seg)
        while total > self.max_buffer_ms and len(seg) > 1:
            total -= frame_duration_ms(seg[0][1])
            seg = seg[1:]
        return seg

    def push(
        self, frame: bytes, t_ms: int, speech: bool = False, suppress_partial: bool = False
    ) -> list[AsrEvent]:
        events: list[AsrEvent] = []
        was_active = self._buf.active
        self._buf.push(frame, t_ms, speech)
        active = self._buf.active
        if active:
            self._buf._segment = self._trim(self._buf._segment)
            if not suppress_partial and ((not was_active) or t_ms >= self._next_partial_t):
                self._next_partial_t = t_ms + self.partial_interval_ms
                seg, _start_t, last_t = self._buf._segment, self._buf._speech_start_t, self._buf._last_speech_t
                if seg:
                    self._load()
                    text, words, lang, raw_last_end, refined = self._transcribe(seg)
                    if text:
                        event_t = words[-1].end_ms if words else int(last_t or t_ms)
                        events.append(
                            AsrEvent(
                                "partial", int(t_ms), int(event_t), text=text, words=words,
                                language=lang, raw_last_word_end_ms=raw_last_end, energy_refined=refined,
                            )
                        )
        elif was_active and not speech:
            events.append(self._commit(t_ms))
        return events

    def _commit(self, t_ms: int) -> AsrEvent:
        seg, _start_t, last_t = self._buf.finalize()
        self._next_partial_t = 0
        if not seg:
            return AsrEvent("committed", int(t_ms), int(last_t), text="", words=[])
        self._load()
        text, words, lang, raw_last_end, refined = self._transcribe(seg)
        event_t = words[-1].end_ms if words else int(last_t)
        return AsrEvent(
            "committed", int(t_ms), int(event_t), text=text, words=words, language=lang,
            raw_last_word_end_ms=raw_last_end, energy_refined=refined,
        )

    def flush(self, t_ms: int) -> list[AsrEvent]:
        if not self._buf.active:
            self._buf.clear()
            return []
        return [self._commit(t_ms)]

    def reset(self) -> None:
        self._buf.clear()
        self._next_partial_t = 0


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
class LLMAdapter(abc.ABC):
    name = "llm-base"

    @abc.abstractmethod
    async def stream(self, turn_id: str, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        """流式产出文本 chunk；取消后应尽快结束。"""

    def cancel(self, turn_id: str) -> None:
        pass


def _default_stub_reply(messages: list[dict[str, Any]]) -> str:
    user_text = ""
    for m in reversed(messages or []):
        if m.get("role") == "user":
            user_text = str(m.get("content") or "").strip()
            break
    if not user_text:
        return "你好，我是语音演示的 stub 助手。"
    return (
        "我听到你说“%s”。这是 P7.0 的 stub 回复，用来验证采集、识别、决策与播放链路的取消与时间轴。"
        % user_text[:40]
    )


class StubLLM(LLMAdapter):
    """固定/模板短回复 + 模拟流式与延迟（用于测试取消）。"""

    name = "stub-llm-v0.1"

    def __init__(
        self,
        reply: str | None = None,
        first_delay_ms: int = 120,
        chunk_delay_ms: int = 80,
        chunk_chars: int = 2,
    ):
        self.reply = reply
        self.first_delay_ms = int(first_delay_ms)
        self.chunk_delay_ms = int(chunk_delay_ms)
        self.chunk_chars = max(1, int(chunk_chars))
        self._cancelled: set[str] = set()

    def cancel(self, turn_id: str) -> None:
        self._cancelled.add(str(turn_id))

    async def stream(self, turn_id: str, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        text = self.reply if self.reply is not None else _default_stub_reply(messages)
        if self.first_delay_ms > 0:
            await asyncio.sleep(self.first_delay_ms / 1000.0)
        if self._cancelled and str(turn_id) in self._cancelled:
            return
        for i in range(0, len(text), self.chunk_chars):
            if str(turn_id) in self._cancelled:
                return
            yield text[i : i + self.chunk_chars]
            if self.chunk_delay_ms > 0:
                await asyncio.sleep(self.chunk_delay_ms / 1000.0)


# --------------------------------------------------------------------------- #
# TTS
# --------------------------------------------------------------------------- #
class TTSAdapter(abc.ABC):
    name = "tts-base"

    @abc.abstractmethod
    async def stream(self, turn_id: str, text: str) -> AsyncIterator[bytes]:
        """流式产出 PCM16 chunk；取消后应尽快结束。"""

    def cancel(self, turn_id: str) -> None:
        pass


class StubTTS(TTSAdapter):
    """服务端 stub TTS：按文本长度生成静音 PCM16 分块（测试取消/时间轴）。"""

    name = "stub-tts-v0.1"

    def __init__(
        self,
        ms_per_char: int = 60,
        min_ms: int = 120,
        chunk_ms: int = 40,
        chunk_delay_ms: int = 20,
    ):
        self.ms_per_char = int(ms_per_char)
        self.min_ms = int(min_ms)
        self.chunk_ms = int(chunk_ms)
        self.chunk_delay_ms = int(chunk_delay_ms)
        self._cancelled: set[str] = set()

    def cancel(self, turn_id: str) -> None:
        self._cancelled.add(str(turn_id))

    def duration_ms(self, text: str) -> int:
        return max(self.min_ms, len(text) * self.ms_per_char)

    async def stream(self, turn_id: str, text: str) -> AsyncIterator[bytes]:
        total_ms = self.duration_ms(text)
        total_samples = int(SAMPLE_RATE * total_ms / 1000)
        chunk_samples = max(1, int(SAMPLE_RATE * self.chunk_ms / 1000))
        done = 0
        while done < total_samples:
            if str(turn_id) in self._cancelled:
                return
            n = min(chunk_samples, total_samples - done)
            yield b"\x00\x00" * n
            done += n
            if self.chunk_delay_ms > 0:
                await asyncio.sleep(self.chunk_delay_ms / 1000.0)


def default_piper_model_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / ".cache" / "models" / "piper" / "en_US-ljspeech-high"
        / "en_US-ljspeech-high.onnx"
    )


class PiperTTS(TTSAdapter):
    """本地服务端流式 TTS：Piper（piper-tts 1.2.0 MIT + LJSpeech 公有领域声音，22.05k→16k）。

    P7.1 可在本机 CPU 合成；声音模型许可需在下载/分发前核对
    （默认 en_US-ljspeech-high：LJSpeech public domain；见 reports/p7_audio_report.md）。
    """

    name = "piper-tts-ljspeech-high"

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        sample_rate: int = SAMPLE_RATE,
        chunk_ms: int = FRAME_MS,
        length_scale: float = 1.0,
    ):
        self.model_path = Path(model_path) if model_path else default_piper_model_path()
        self.config_path = Path(config_path) if config_path else None
        self.sample_rate = int(sample_rate)
        self.chunk_ms = int(chunk_ms)
        self.length_scale = float(length_scale)
        self._voice: Any | None = None
        self._native_rate: int | None = None
        self._cancelled: set[str] = set()

    def _load(self) -> None:
        if self._voice is not None:
            return
        if not self.model_path.exists():
            raise RuntimeError(
                "缺少 Piper 声音模型: %s（运行 bash scripts/setup_p7_env.sh 下载；"
                "声音许可见 reports/p7_audio_report.md）" % self.model_path
            )
        try:
            from piper import PiperVoice
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "PiperTTS 需要 piper-tts==1.2.0 + piper-phonemize（见 scripts/setup_p7_env.sh）: "
                + str(exc)
            ) from exc
        self._voice = PiperVoice.load(self.model_path, self.config_path)
        self._native_rate = int(self._voice.config.sample_rate)

    def cancel(self, turn_id: str) -> None:
        self._cancelled.add(str(turn_id))

    def _synthesize_native(self, text: str) -> bytes:
        self._load()
        assert self._voice is not None
        parts = list(
            self._voice.synthesize_stream_raw(text, length_scale=self.length_scale)
        )
        return b"".join(parts)

    def _resample_to_output(self, pcm16: bytes) -> bytes:
        if not pcm16 or self._native_rate == self.sample_rate:
            return pcm16
        try:
            import numpy as np
            from scipy.signal import resample_poly
        except Exception:  # pragma: no cover
            # 无 scipy 时退化为最近邻/线性简单重采样（不推荐，仅兜底）
            import numpy as np

            x = np.frombuffer(pcm16, dtype="<i2").astype("float32")
            n_out = max(1, int(round(len(x) * self.sample_rate / self._native_rate)))
            idx = np.linspace(0, len(x) - 1, n_out)
            y = np.interp(idx, np.arange(len(x)), x)
            return np.clip(y, -32768, 32767).astype("<i2").tobytes()
        x = np.frombuffer(pcm16, dtype="<i2").astype("float32")
        y = resample_poly(x, self.sample_rate, int(self._native_rate or self.sample_rate))
        return np.clip(y, -32768, 32767).astype("<i2").tobytes()

    async def stream(self, turn_id: str, text: str) -> AsyncIterator[bytes]:
        if str(turn_id) in self._cancelled:
            return
        native = await asyncio.to_thread(self._synthesize_native, text)
        if str(turn_id) in self._cancelled:
            return
        pcm = self._resample_to_output(native)
        chunk_samples = max(1, int(SAMPLE_RATE * self.chunk_ms / 1000))
        chunk_bytes = chunk_samples * 2
        for i in range(0, len(pcm), chunk_bytes):
            if str(turn_id) in self._cancelled:
                return
            yield pcm[i : i + chunk_bytes]


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
class Transport(abc.ABC):
    @abc.abstractmethod
    async def send_json(self, obj: dict[str, Any]) -> None: ...

    @abc.abstractmethod
    async def send_binary(self, data: bytes) -> None: ...


class RecordingTransport(Transport):
    """测试/mock 用：把发出的 JSON / 二进制消息记录下来。"""

    def __init__(self) -> None:
        self.json_messages: list[dict[str, Any]] = []
        self.binary_messages: list[bytes] = []

    async def send_json(self, obj: dict[str, Any]) -> None:
        self.json_messages.append(obj)

    async def send_binary(self, data: bytes) -> None:
        self.binary_messages.append(data)

    def types(self) -> list[str]:
        return [str(m.get("type")) for m in self.json_messages]


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def create_vad(name: str, **kwargs: Any) -> VADAdapter:
    key = (name or "stub").lower()
    if key in ("stub", "fake", "energy"):
        return StubVAD(**kwargs)
    if key in ("silero", "silero-vad"):
        return SileroVAD(**kwargs)
    raise ValueError("未知 VAD 适配器: " + str(name))


def create_asr(name: str, **kwargs: Any) -> ASRAdapter:
    key = (name or "stub").lower()
    if key in ("stub", "fake"):
        return StubASR(**kwargs)
    if key in ("faster-whisper", "whisper", "faster_whisper"):
        return FasterWhisperASR(**kwargs)
    raise ValueError("未知 ASR 适配器: " + str(name))


def create_llm(name: str, **kwargs: Any) -> LLMAdapter:
    key = (name or "stub").lower()
    if key in ("stub", "fake"):
        return StubLLM(**kwargs)
    if key in ("transformers", "hf", "qwen3-0.6b", "qwen3-4b", "qwen3"):
        from runtime.audio.llm_transformers import TransformersLLM

        model_path = kwargs.pop("model_path", None) or kwargs.pop("llm_model", None)
        if not model_path:
            defaults = {
                "qwen3-4b": ".cache/models/Qwen3-4B-Instruct-2507",
                "qwen3-0.6b": ".cache/models/Qwen3-0.6B",
            }
            model_path = defaults.get(key)
            if not model_path:
                raise ValueError("transformers LLM 需要 --llm-model <本地模型目录>")
        return TransformersLLM(model_path=model_path, **kwargs)
    raise ValueError("未知 LLM 适配器: " + str(name))


def create_tts(name: str, **kwargs: Any) -> TTSAdapter | None:
    key = (name or "browser").lower()
    if key == "browser":
        return None  # 由浏览器 SpeechSynthesis 播放（客户端适配器）
    if key in ("stub", "fake"):
        return StubTTS(**kwargs)
    if key in ("local", "piper"):
        model_path = kwargs.pop("model_path", None) or kwargs.pop("tts_model", None)
        return PiperTTS(model_path=model_path, **kwargs)
    if key in ("sherpa", "sherpa-onnx"):
        raise NotImplementedError("sherpa-onnx TTS 未接入（当前默认本地 TTS 为 Piper）")
    raise ValueError("未知 TTS 适配器: " + str(name))


def default_weights_path() -> Path:
    return Path(__file__).resolve().parents[1] / "timing_head" / "weights_v0.1.json"
