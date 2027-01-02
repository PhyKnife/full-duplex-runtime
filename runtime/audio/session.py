"""P7 全双工会话状态机与编排（与 WebSocket/FastAPI 解耦，便于单测）。

要点（docs/P7.md §1.2 / §3）：
- `user_speaking`（VAD）与 `agent_speaking`（生成+TTS/播放）相互独立；代理说话期间采集/ASR 不停止。
- 决策 tick 在 listening / ready_to_speak / speaking 都运行（speaking 用于打断/让出判断）。
- 打断取消路径：策略 hold → 清空播放队列（发给客户端）+ 取消 LLM/TTS 流 + 记录 dropped
  + 状态 speaking→interrupted→yielding→listening。
- AEC 前置：`duplex` 且 `aec_ok` 才允许打断判定；否则 speaking 状态强制继续（记录 suppressed_action），
  ptt 模式永不自动打断。
- 在线不伪造 gold_action；决策日志字段与 replay 决策日志同口径 + 在线扩展字段。
"""
from __future__ import annotations

import asyncio
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from runtime.audio.adapters import (
    ASRAdapter,
    LLMAdapter,
    StubASR,
    StubLLM,
    StubVAD,
    TTSAdapter,
    Transport,
    VADAdapter,
    RecordingTransport,
    AsrEvent,
    VadEvent,
    default_weights_path,
)
from runtime.audio.aec import analyze_loopback, tone_pcm
from runtime.audio.online_ir import (
    ONLINE_LATENCY_BUDGET,
    build_semantic_state,
    decide_with_fallback,
    is_backchannel_text,
    online_decision_field_errors,
    semantic_state_hash,
)
from runtime.audio.timeline import TimelineRecorder, canonical_hash
from runtime.events.ir import IR_VERSION
from runtime.fsm.rule_fsm import RulePolicy, apply_action, normalize_state
from runtime.timing_head.model import TimingHead
from runtime.timing_head.policy import HeadPolicy

SYSTEM_PROMPT = "你是全双工语音助手。回答简短（1-2 句），使用与用户相同的语言。"
_SENTENCE_END = re.compile(r"[。！？!?；;\n]|\.(?=\s|$)")


def build_policy(name: str, weights_path: str | Path | None = None) -> tuple[Any, Any, str]:
    """返回 (primary, fallback, label)。GRPO 头不进在线路径（默认 SFT 头）。"""
    key = (name or "sft").lower()
    if key == "rule":
        return RulePolicy(), None, "rule-fsm-v0.1"
    if key == "sft":
        wp = Path(weights_path) if weights_path else default_weights_path()
        head = TimingHead.load(wp)
        label = "timing-head-" + head.version
        if label.startswith("timing-head-timing-head-"):
            label = label[len("timing-head-"):]
        return HeadPolicy(head), RulePolicy(), label
    if key in ("grpo", "grpo_head"):
        raise ValueError("GRPO 头不启用（硬约束：GRPO 只在离线供能层；默认 SFT 头）")
    raise ValueError("未知策略: " + str(name))


@dataclass
class SessionConfig:
    session_id: str
    mode: str = "ptt"  # ptt | duplex
    policy: str = "sft"  # rule | sft
    weights_path: str | Path | None = None
    vad: VADAdapter | None = None
    asr: ASRAdapter | None = None
    llm: LLMAdapter | None = None
    tts: TTSAdapter | None = None
    tts_mode: str = "browser"  # browser | stub | local
    transport: Transport | None = None
    session_dir: str | Path | None = None
    aec_ok: bool = False
    aec_check: bool = False  # True 时会话先做回环检查，通过后才允许 duplex 打断判定
    aec_probe_ms: int = 1500
    aec_probe_freq: float = 440.0
    aec_probe_amp: float = 0.25
    tick_ms: int = 120
    ready_window_ms: int = 1500
    bargein_min_user_ms: int = 600  # duplex+AEC 下用户持续说话超过该时长且非附和 → 护栏让出
    confidence_threshold: float = 0.6
    clock: Callable[[], int] | None = None
    write_timeline: bool = True
    asr_async: bool = False  # True 时 ASR 在后台线程处理（faster-whisper CPU 不阻塞音频/ticker）
    save_audio: bool = False  # 调试：把收到的麦克风 PCM 存为 session_dir/audio.wav（仅本地 .cache，不入库）


class SessionOrchestrator:
    """全双工会话：音频输入 → VAD/ASR → 在线 IR → 策略决策 → LLM/TTS → 时间轴。"""

    def __init__(self, cfg: SessionConfig):
        self.cfg = cfg
        self.session_id = cfg.session_id
        self.mode = cfg.mode
        self.policy, self.fallback, self.policy_label = build_policy(cfg.policy, cfg.weights_path)
        self.vad = cfg.vad or StubVAD()
        self.asr = cfg.asr or StubASR()
        self.llm = cfg.llm or StubLLM()
        self.tts = cfg.tts
        self.tts_mode = cfg.tts_mode
        self.transport: Transport = cfg.transport or RecordingTransport()
        self.recorder = TimelineRecorder(cfg.session_dir, self.session_id, write=cfg.write_timeline)
        self._aec_passed = bool(cfg.aec_ok)
        self.bargein_allowed = bool(cfg.mode == "duplex" and self._aec_passed)
        self._aec_probe: dict[str, Any] | None = None
        self._clock = cfg.clock
        self._asr_async = bool(cfg.asr_async)
        self._asr_queue: asyncio.Queue | None = asyncio.Queue() if self._asr_async else None
        self._asr_worker_task: asyncio.Task | None = None
        # 已入队但尚未处理完的 flush 数：>0 时后续排队的 push 只缓冲、不跑 partial 转写
        self._asr_pending_flushes = 0
        # 服务端 TTS：LLM 句子进入队列，由独立 worker 顺序合成/发送；避免首句合成阻塞 LLM
        # 后续 token 的生成（否则句间会出现数秒停顿，听感像卡顿）。
        self._tts_queue: asyncio.Queue | None = (
            asyncio.Queue() if (self.tts is not None and self.tts_mode != "browser") else None
        )
        self._tts_worker_task: asyncio.Task | None = None
        self._cancelled_turns: set[str] = set()
        self._lock = asyncio.Lock()
        self._closed = False
        self._started = False
        # ---- P8：传输/断线降级 ----
        self.degraded = False
        self._transport_failed = False
        self._degraded_reason: str | None = None

        # ---- 运行时状态 ----
        self.state = "silence"
        self.history: list[dict[str, Any]] = []
        self.user_speaking = False
        self.agent_speaking = False
        self.user_speech_start_ms: int | None = None
        self.last_user_end_ms: int | None = None
        self.turn_index = 0
        self._utterance_seq = 0
        self._responded_utterance = -1
        self.user_partial_text = ""
        self.last_user_text = ""
        self.last_agent_text = ""
        self._utterance_pending_commit = False  # 当前话语 VAD 已开始/结束但 ASR 尚未 committed

        # ---- 决策/时间轴簿记 ----
        self._decision_seq = 0
        self._turn_seq = 0
        self._last_record_t = 0
        self._last_audio_event: dict[str, Any] | None = None

        # ---- 代理回合 ----
        self._agent_task: asyncio.Task | None = None
        self._agent_turn_id: str | None = None
        self._agent_kind: str | None = None
        self._agent_text_parts: list[str] = []
        self._agent_pending_text = ""
        self._agent_done = False
        self._outstanding_tts = 0
        self.last_error: str | None = None
        # ---- 调试音频（默认关闭；仅本地 .cache） ----
        self._wav = None
        self._wav_path: Path | None = None
        if cfg.save_audio and cfg.session_dir is not None:
            try:
                self._wav_path = Path(cfg.session_dir) / "audio.wav"
                self._wav_path.parent.mkdir(parents=True, exist_ok=True)
                self._wav = wave.open(str(self._wav_path), "wb")
                self._wav.setnchannels(1)
                self._wav.setsampwidth(2)
                self._wav.setframerate(16000)
            except Exception:
                self._wav = None
        # ---- 会话音频采样时钟（用于把 VAD 声学事件换算到墙钟，避免双工长会话漂移） ----
        self._audio_clock_anchor_ms: int | None = None
        self._audio_elapsed_ms = 0
        self._audio_now_ms: int | None = None

    # ------------------------------------------------------------------ #
    # 时间轴/消息发送
    # ------------------------------------------------------------------ #
    def _now(self) -> int:
        if self._clock is not None:
            return max(int(self._clock()), self._last_record_t)
        return self._last_record_t

    def _record(self, record_type: str, t_ms: int | None = None, **fields: Any) -> dict[str, Any]:
        t = self._now() if t_ms is None else max(int(t_ms), self._last_record_t)
        rec = self.recorder.record(record_type, t, **fields)
        self._last_record_t = t
        return rec

    def _advance_audio_clock(self, t_ms: int, frame_ms: int) -> None:
        """维护与 VAD 同源的音频采样时钟（每段音频流首个 VAD 帧为锚点）。"""
        if self._audio_clock_anchor_ms is None:
            self._audio_clock_anchor_ms = int(t_ms) - int(frame_ms)
            self._audio_elapsed_ms = 0
        self._audio_elapsed_ms += int(frame_ms)
        self._audio_now_ms = self._audio_clock_anchor_ms + self._audio_elapsed_ms

    async def _send(self, obj: dict[str, Any]) -> None:
        try:
            await self.transport.send_json(obj)
        except Exception as exc:  # 客户端断开等：记录但不打断会话
            self.last_error = repr(exc)
            self._transport_failed = True

    async def _send_audio(self, data: bytes) -> None:
        try:
            await self.transport.send_binary(data)
        except Exception as exc:
            self.last_error = repr(exc)
            self._transport_failed = True

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    async def start(self, *, t_ms: int = 0, client_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        self._started = True
        if self._asr_async and self._asr_worker_task is None:
            self._asr_worker_task = asyncio.create_task(self._asr_worker())
        if self._tts_queue is not None and self._tts_worker_task is None:
            self._tts_worker_task = asyncio.create_task(self._tts_worker())
        self._last_record_t = max(self._last_record_t, int(t_ms))
        self._record(
            "session_start",
            t_ms,
            session_id=self.session_id,
            mode=self.mode,
            policy=self.policy_label,
            policy_kind=self.cfg.policy,
            vad=getattr(self.vad, "name", "?"),
            asr=getattr(self.asr, "name", "?"),
            llm=getattr(self.llm, "name", "?"),
            tts_mode=self.tts_mode,
            aec_ok=bool(self.cfg.aec_ok),
            aec_check=bool(self.cfg.aec_check),
            bargein_allowed=self.bargein_allowed,
            sample_rate=16000,
            frame_ms=40,
            tick_ms=self.cfg.tick_ms,
            ready_window_ms=self.cfg.ready_window_ms,
            ir_version=IR_VERSION,
            client=client_meta or {},
        )
        ready = {
            "type": "session_ready",
            "session_id": self.session_id,
            "mode": self.mode,
            "policy": self.policy_label,
            "tts_mode": self.tts_mode,
            "aec_ok": bool(self.cfg.aec_ok),
            "aec_check": bool(self.cfg.aec_check),
            "bargein_allowed": self.bargein_allowed,
            "t_ms": int(t_ms),
        }
        await self._send(ready)
        return ready

    async def close(self, t_ms: int | None = None, reason: str = "session_end") -> dict[str, Any]:
        if self._closed:
            return {"log_hash": self.recorder.log_hash, "n_records": len(self.recorder.records)}
        t = self._now() if t_ms is None else int(t_ms)
        async with self._lock:
            if self._agent_task is not None and not self._agent_task.done():
                turn_id = self._agent_turn_id
                if turn_id and self.llm is not None:
                    self.llm.cancel(turn_id)
                if turn_id and self.tts is not None:
                    self.tts.cancel(turn_id)
                self._agent_task.cancel()
                try:
                    await self._agent_task
                except (asyncio.CancelledError, Exception):
                    pass
                cancel_reason = "session_close" if reason == "session_end" else reason
                self._record("agent_turn_end", t, turn_id=turn_id, status="cancelled", reason=cancel_reason)
            if self._asr_worker_task is not None and not self._asr_worker_task.done():
                self._asr_worker_task.cancel()
                try:
                    await self._asr_worker_task
                except (asyncio.CancelledError, Exception):
                    pass
            if self._tts_worker_task is not None and not self._tts_worker_task.done():
                self._tts_worker_task.cancel()
                try:
                    await self._tts_worker_task
                except (asyncio.CancelledError, Exception):
                    pass
            self._record(
                "session_close",
                t,
                reason=reason,
                user_speaking=self.user_speaking,
                agent_speaking=self.agent_speaking,
                turn_index=self.turn_index,
                n_decisions=self._decision_seq,
            )
            summary = self.recorder.finalize(t)
            if self._wav is not None:
                try:
                    self._wav.close()
                except Exception:
                    pass
                self._wav = None
            self._closed = True
        end_msg = {
            "type": "session_end",
            "session_id": self.session_id,
            "log_hash": summary["log_hash"],
            "n_records": summary["n_records"],
            "counts": summary.get("counts", {}),
            "reason": reason,
        }
        await self._send(end_msg)
        return summary

    async def on_transport_lost(self, t_ms: int | None = None, reason: str = "transport_lost") -> dict[str, Any]:
        """P8 断线降级：传输断开/失败 → 停生成、停 TTS、会话重置为继续听、完整封口时间轴。

        - 不记 `bargein`（不是用户语音打断，不污染打断指标）。
        - 幂等：重复调用返回同一份摘要。
        - 取消路径仍记录 `llm_cancel`（dropped 文本/字符数）与 `agent_turn_end status=cancelled`。
        """
        if self._closed:
            return {"log_hash": self.recorder.log_hash, "n_records": len(self.recorder.records),
                    "already_closed": True}
        t = self._now() if t_ms is None else int(t_ms)
        async with self._lock:
            if not self.degraded:
                self.degraded = True
                self._degraded_reason = reason
                self._transport_failed = True
                self._record(
                    "transport_lost",
                    t,
                    reason=reason,
                    state=self.state,
                    user_speaking=self.user_speaking,
                    agent_speaking=self.agent_speaking,
                )
                if self.agent_speaking or self._agent_task is not None:
                    await self._cancel_agent(
                        t, reason=reason, source="transport", record_bargein=False
                    )
                if self.state != "listening":
                    self._record(
                        "state_update",
                        t,
                        reason="transport_lost",
                        state_before=self.state,
                        state_next="listening",
                        user_speaking=False,
                        agent_speaking=False,
                    )
                    self.state = "listening"
                self.user_speaking = False
                self.agent_speaking = False
        return await self.close(t, reason=reason)

    # ------------------------------------------------------------------ #
    # 音频输入
    # ------------------------------------------------------------------ #
    async def push_audio(self, frame: bytes, t_ms: int) -> None:
        """喂一帧 PCM16（16kHz mono，帧结束时间 t_ms）。"""
        if self._closed or self.degraded:
            return
        if not self._started:
            await self.start(t_ms=max(0, int(t_ms) - 40))
        if self._wav is not None:
            try:
                self._wav.writeframes(frame)
            except Exception:
                self._wav = None
        async with self._lock:
            if self._aec_probe is not None:
                # 回环检查期间只采集麦克风，不喂 VAD/ASR（避免把系统自己的声音当用户）
                self._record(
                    "frame", t_ms, n_bytes=len(frame),
                    ms=len(frame) // 2 * 1000 // 16000, aec_probe=True,
                )
                self._aec_probe["frames"].append(frame)
                return
            self._record("frame", t_ms, n_bytes=len(frame), ms=len(frame) // 2 * 1000 // 16000)
            self._advance_audio_clock(t_ms, len(frame) // 2 * 1000 // 16000)
            asr_t = self._audio_now_ms if self._audio_now_ms is not None else t_ms
            for ev in self.vad.push(frame, t_ms, audio_t_ms=asr_t):
                await self._handle_vad_event(ev, t_ms)
            speech = self.user_speaking
            if self._asr_async:
                assert self._asr_queue is not None
                self._asr_queue.put_nowait(("push", frame, asr_t, speech))
            else:
                for ev in self.asr.push(frame, asr_t, speech=speech):
                    await self._handle_asr_event(ev, t_ms)

    async def _asr_worker(self) -> None:
        """后台 ASR 线程：音频采集/VAD/tick 不被 faster-whisper CPU 转写阻塞。"""
        assert self._asr_queue is not None
        while True:
            try:
                item = await self._asr_queue.get()
            except asyncio.CancelledError:
                raise
            try:
                kind, frame, t_ms, speech = item
                if kind == "push":
                    events = await asyncio.to_thread(
                        self.asr.push, frame, t_ms, speech,
                        suppress_partial=self._asr_pending_flushes > 0,
                    )
                else:
                    try:
                        events = await asyncio.to_thread(self.asr.flush, t_ms)
                    finally:
                        if self._asr_pending_flushes > 0:
                            self._asr_pending_flushes -= 1
                for ev in events:
                    # 投递时间作为检测时间；词时间戳仍来自音频帧的真实会话时间
                    await self._handle_asr_event(ev, self._now())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = repr(exc)
                try:
                    self._record("error", None, message=repr(exc), stage="asr")
                except Exception:
                    pass
            finally:
                self._asr_queue.task_done()

    async def _handle_vad_event(self, ev: VadEvent, t_ms: int) -> None:
        detect = int(ev.detect_t_ms or t_ms)
        self._record(
            "vad",
            t_ms,
            kind=ev.kind,
            event_t_ms=int(ev.t_ms),
            detect_t_ms=detect,
            prob=float(ev.prob),
            energy=float(ev.energy),
        )
        self._last_audio_event = {
            "type": "vad_" + ev.kind,
            "event_t_ms": int(ev.t_ms),
            "detect_t_ms": detect,
        }
        await self._send(
            {
                "type": "vad",
                "event": ev.kind,
                "t_ms": int(ev.t_ms),
                "detect_t_ms": detect,
                "prob": round(float(ev.prob), 4),
            }
        )
        if ev.kind == "speech_start":
            self._utterance_seq += 1
            self.user_speaking = True
            # 用音频采样时钟记录起点（与 _audio_now_ms 同源，护栏时长不受墙钟漂移影响）
            self.user_speech_start_ms = int(ev.t_ms)
            self.user_partial_text = ""
            self._utterance_pending_commit = True
        elif ev.kind == "speech_end":
            self.user_speaking = False
            # ready 窗口从“检测到说完”起算（CPU ASR 检测延迟不应吃掉接话窗口）
            self.last_user_end_ms = detect
            self.user_speech_start_ms = None
            asr_t = self._audio_now_ms if self._audio_now_ms is not None else t_ms
            if self._asr_async:
                assert self._asr_queue is not None
                self._asr_pending_flushes += 1
                self._asr_queue.put_nowait(("flush", b"", asr_t, False))
            else:
                for asr_ev in self.asr.flush(asr_t):
                    await self._handle_asr_event(asr_ev, t_ms)

    async def _handle_asr_event(self, ev: AsrEvent, t_ms: int) -> None:
        words = [w.to_dict() for w in ev.words]
        if ev.kind == "partial":
            self.user_partial_text = ev.text
            self._last_audio_event = {
                "type": "asr_partial",
                "event_t_ms": int(ev.event_t_ms),
                "detect_t_ms": int(t_ms),
            }
            self._record(
                "asr_partial",
                t_ms,
                text=ev.text,
                event_t_ms=int(ev.event_t_ms),
                n_words=len(words),
                language=ev.language,
            )
            await self._send(
                {
                    "type": "asr_partial",
                    "text": ev.text,
                    "t_ms": int(ev.event_t_ms),
                    "language": ev.language,
                }
            )
            return
        # committed
        self.user_partial_text = ""
        self._utterance_pending_commit = False
        self.last_user_text = ev.text
        if ev.text.strip():
            self.turn_index += 1
        if not self.user_speaking:
            # 可决策时刻：拿到 committed 文本后才开始算 ready 窗口（CPU ASR 延迟不吞掉接话机会）
            self.last_user_end_ms = max(int(self.last_user_end_ms or 0), int(t_ms))
        self._last_audio_event = {
            "type": "asr_committed",
            "event_t_ms": int(ev.event_t_ms),
            "detect_t_ms": int(t_ms),
        }
        self._record(
            "asr_committed",
            t_ms,
            text=ev.text,
            event_t_ms=int(ev.event_t_ms),
            words=words,
            n_words=len(words),
            language=ev.language,
            raw_last_word_end_ms=getattr(ev, "raw_last_word_end_ms", None),
            energy_refined=bool(getattr(ev, "energy_refined", False)),
        )
        await self._send(
            {
                "type": "asr_committed",
                "text": ev.text,
                "words": words,
                "t_ms": int(ev.event_t_ms),
                "language": ev.language,
                "raw_last_word_end_ms": getattr(ev, "raw_last_word_end_ms", None),
                "energy_refined": bool(getattr(ev, "energy_refined", False)),
            }
        )

    async def on_audio_end(self, t_ms: int, source: str = "ptt_up") -> None:
        """按键抬起/音频流结束：强制收尾 VAD/ASR 并立即做一次决策 tick。"""
        if self._closed or self.degraded:
            return
        async with self._lock:
            self._record("client_event", t_ms, event="audio_end", source=source)
            for ev in self.vad.flush(t_ms):
                await self._handle_vad_event(ev, t_ms)
            asr_t = self._audio_now_ms if self._audio_now_ms is not None else int(t_ms)
            if self._asr_async:
                assert self._asr_queue is not None
                self._asr_pending_flushes += 1
                self._asr_queue.put_nowait(("flush", b"", asr_t, False))
                await self._asr_queue.join()
                emitted_commit = not self._utterance_pending_commit
            else:
                emitted_commit = False
                for ev in self.asr.flush(asr_t):
                    if ev.kind == "committed":
                        emitted_commit = True
                    await self._handle_asr_event(ev, t_ms)
            if not emitted_commit:
                self._utterance_pending_commit = False
            self.user_speaking = False
            self.user_speech_start_ms = None
            self._audio_clock_anchor_ms = None
            self._audio_elapsed_ms = 0
            self._audio_now_ms = None
        await self.tick(t_ms)

    # ------------------------------------------------------------------ #
    # AEC 回环检查（duplex 前置）
    # ------------------------------------------------------------------ #
    async def start_aec_probe(
        self, t_ms: int, duration_ms: int | None = None
    ) -> dict[str, Any]:
        """开始回环检查：播放已知参考音，同时采集麦克风（期间不喂 VAD/ASR）。"""
        if self._closed or self.degraded:
            return {"ok": False, "reason": "closed"}
        if self.cfg.mode != "duplex":
            await self._send({"type": "error", "message": "AEC 回环检查仅在 duplex 模式需要"})
            return {"ok": False, "reason": "not_duplex"}
        if self._aec_probe is not None:
            return {"ok": False, "reason": "probe_in_progress"}
        dur = int(duration_ms or self.cfg.aec_probe_ms)
        ref = tone_pcm(
            duration_ms=dur,
            freq=float(self.cfg.aec_probe_freq),
            amp=float(self.cfg.aec_probe_amp),
        )
        async with self._lock:
            self._aec_probe = {
                "start_ms": int(t_ms),
                "duration_ms": dur,
                "freq": float(self.cfg.aec_probe_freq),
                "amp": float(self.cfg.aec_probe_amp),
                "reference": ref,
                "frames": [],
            }
            self._record(
                "aec_probe_start",
                t_ms,
                duration_ms=dur,
                freq=float(self.cfg.aec_probe_freq),
                amp=float(self.cfg.aec_probe_amp),
                reference_bytes=len(ref),
            )
        await self._send(
            {
                "type": "aec_probe",
                "reference": "tone",
                "freq": float(self.cfg.aec_probe_freq),
                "amp": float(self.cfg.aec_probe_amp),
                "duration_ms": dur,
                "sample_rate": 16000,
                "t_ms": int(t_ms),
            }
        )
        return {"ok": True, "duration_ms": dur}

    async def finish_aec_probe(self, t_ms: int) -> dict[str, Any] | None:
        """结束回环检查并更新 bargein_allowed（duplex 且检查通过才允许打断判定）。"""
        if self._closed or self.degraded:
            return None
        async with self._lock:
            probe = self._aec_probe
            if probe is None:
                return None
            self._aec_probe = None
            mic = b"".join(probe["frames"])
            result = analyze_loopback(probe["reference"], mic)
            if not self.cfg.aec_ok:
                self._aec_passed = bool(result["passed"])
                self.bargein_allowed = bool(
                    self.cfg.mode == "duplex" and self._aec_passed
                )
            else:
                self._aec_passed = True
                self.bargein_allowed = self.cfg.mode == "duplex"
            result = dict(result)
            result.update(
                {
                    "bargein_allowed": self.bargein_allowed,
                    "forced_pass": bool(self.cfg.aec_ok),
                    "mic_bytes": len(mic),
                    "probe_ms": probe["duration_ms"],
                    "t_ms": int(t_ms),
                }
            )
            self._record(
                "aec_result",
                t_ms,
                passed=result["passed"],
                reason=result.get("reason"),
                corr_max=result.get("corr_max"),
                lag_ms=result.get("lag_ms"),
                echo_ratio=result.get("echo_ratio"),
                bargein_allowed=self.bargein_allowed,
                forced_pass=bool(self.cfg.aec_ok),
                mic_bytes=len(mic),
                probe_ms=probe["duration_ms"],
            )
        await self._send({"type": "aec_result", **result})
        return result

    # ------------------------------------------------------------------ #
    # 决策 tick
    # ------------------------------------------------------------------ #
    async def tick(self, t_ms: int) -> dict[str, Any] | None:
        if self._closed:
            return None
        if self._transport_failed and not self.degraded:
            await self.on_transport_lost(t_ms, reason="transport_failed")
            return None
        if self.degraded:
            return None
        if self._aec_probe is not None:
            return None
        async with self._lock:
            return await self._tick_locked(t_ms)

    async def _tick_locked(self, t_ms: int) -> dict[str, Any] | None:
        t = max(int(t_ms), self._last_record_t)
        # 1) 状态归一化（与离线回放同一套 normalize_state）
        for _ in range(3):
            nxt = normalize_state(
                self.state,
                t_ms=t,
                user_speaking=self.user_speaking,
                last_user_end_ms=self.last_user_end_ms,
                ready_window_ms=self.cfg.ready_window_ms,
                user_bargein=self.user_speaking,
                agent_speaking=self.agent_speaking,
            )
            if nxt == self.state:
                break
            self._record(
                "state_update",
                t,
                reason="normalize",
                state_before=self.state,
                state_next=nxt,
                user_speaking=self.user_speaking,
                agent_speaking=self.agent_speaking,
            )
            self.state = nxt
        state_before = self.state

        # 2) 在线语义状态（与 IR 同字段 + 启发式）
        if self.user_speaking and self.user_speech_start_ms is not None:
            speech_now = self._audio_now_ms if self._audio_now_ms is not None else t
            elapsed = max(0, int(speech_now) - int(self.user_speech_start_ms))
            user_speech_ms = elapsed
            voiced_end = None
            get_voiced = getattr(self.vad, "last_voiced_audio_ms", None)
            if callable(get_voiced):
                voiced_end = get_voiced()
            if voiced_end is not None and int(voiced_end) >= int(self.user_speech_start_ms):
                # 持续说话时长按“有声”时长算：尾静默（VAD min_silence 前）不计入，
                # 避免短附和“嗯嗯嗯”被放大到 600ms 门槛而误让出。
                user_speech_ms = max(
                    0,
                    min(int(voiced_end), int(speech_now)) - int(self.user_speech_start_ms),
                )
        else:
            user_speech_ms = 0
        silence_ms = max(0, t - self.last_user_end_ms) if self.last_user_end_ms is not None else 0
        semantic_state = build_semantic_state(
            user_speaking=self.user_speaking,
            user_speech_ms=user_speech_ms,
            silence_ms=silence_ms,
            turn_index=self.turn_index,
            user_partial_text=self.user_partial_text,
            last_user_text=self.last_user_text,
            last_agent_text=self.last_agent_text,
        )
        if self._utterance_seq > 0 and self._responded_utterance == self._utterance_seq:
            semantic_state["requires_response"] = False
        if self._utterance_pending_commit:
            # ASR 尚未 committed 当前话语：不要基于旧文本/不完整 partial 抢先回复；
            # 等 committed 后再让策略决定（避免回复错位与同话语重复）。
            semantic_state["requires_response"] = False

        # 3) 策略决策 + 合法动作校验 + 低置信度回退
        action, conf, info = decide_with_fallback(
            self.policy,
            self.fallback,
            state=state_before,
            semantic_state=semantic_state,
            t_ms=t,
            history=self.history,
            confidence_threshold=self.cfg.confidence_threshold,
        )
        policy_action = action
        suppressed_action: str | None = None
        if (
            state_before == "speaking"
            and not self.bargein_allowed
            and action in ("hold", "continue_listen")
        ):
            # AEC 前置：回环检查未通过或 ptt 模式，不做打断判定
            suppressed_action = action
            action = "speak"
            info["aec_gate"] = "bargein_suppressed"
        if (
            state_before == "speaking"
            and self.bargein_allowed
            and self.user_speaking
            and action == "speak"
            and user_speech_ms >= int(self.cfg.bargein_min_user_ms)
            and not is_backchannel_text(self.user_partial_text)
        ):
            # 中文短打断/持续说话护栏：SFT 头对中文片段可能仍判 speak；持续非附和的用户说话 → 让出。
            # 只用“当前话语”的 partial 判附和（不能用上一句 last_user_text：上一句非附和会让
            # 本句的“嗯嗯嗯”被误让出，上一句是附和又会推迟本句真实打断）。
            action = "hold"
            conf = 0.5
            info["fallback_used"] = True
            info["fallback_reason"] = "sustained_user_speech"
            info["policy_used"] = "bargein-guard"
            info["yield_guard"] = True

        next_state = apply_action(
            state_before,
            action,
            user_speaking=self.user_speaking,
            user_bargein=self.user_speaking,
        )

        # 4) 决策日志（字段与 replay 同口径 + 在线扩展）
        self._decision_seq += 1
        decision_id = "%s-d%05d" % (self.session_id, self._decision_seq)
        trigger = self._last_audio_event or {}
        record_fields: dict[str, Any] = {
            "decision_id": decision_id,
            "state_before": state_before,
            "state_next": next_state,
            "action": action,
            "confidence": float(conf),
            "latency_budget": dict(ONLINE_LATENCY_BUDGET),
            "policy": self.policy_label,
            "policy_used": info.get("policy_used", self.policy_label),
            "policy_action": policy_action,
            "fallback_used": bool(info.get("fallback_used", False)),
            "fallback_reason": info.get("fallback_reason"),
            "suppressed_action": suppressed_action,
            "ir_version": IR_VERSION,
            "audio_ts_ms": t,
            "semantic_state_hash": semantic_state_hash(semantic_state),
            "semantic_state": semantic_state,
            "audio_event_type": trigger.get("type"),
            "audio_event_t_ms": trigger.get("event_t_ms"),
            "audio_event_detect_t_ms": trigger.get("detect_t_ms"),
        }
        if info.get("aec_gate"):
            record_fields["aec_gate"] = info["aec_gate"]
        if info.get("yield_guard"):
            record_fields["yield_guard"] = True
        errors = online_decision_field_errors(
            {"t_ms": t, **record_fields}
        )
        if errors:  # 防御：字段错误记录到时间轴，不静默
            record_fields["field_errors"] = errors
        rec = self._record("decision", t, **record_fields)
        self.history.append({"t_ms": t, "action": action})
        self.state = next_state
        await self._send(
            {
                "type": "decision",
                "decision_id": decision_id,
                "t_ms": t,
                "state_before": state_before,
                "state_next": next_state,
                "action": action,
                "policy_action": policy_action,
                "confidence": float(conf),
                "policy": self.policy_label,
                "policy_used": info.get("policy_used", self.policy_label),
                "fallback_used": bool(info.get("fallback_used", False)),
                "fallback_reason": info.get("fallback_reason"),
                "suppressed_action": suppressed_action,
                "aec_gate": info.get("aec_gate"),
            }
        )

        # 5) 动作副效应
        if action == "speak" and not self.agent_speaking:
            await self._start_agent_turn(t, kind="llm")
        elif action == "backchannel" and not self.agent_speaking:
            await self._start_agent_turn(t, kind="backchannel")
        elif state_before == "speaking" and action in ("hold", "continue_listen") and self.agent_speaking:
            await self._cancel_agent(
                t, reason="bargein" if self.user_speaking else "yielding", source="policy"
            )
        return rec

    # ------------------------------------------------------------------ #
    # 代理回合
    # ------------------------------------------------------------------ #
    async def _start_agent_turn(self, t_ms: int, kind: str = "llm") -> None:
        if self.agent_speaking or (self._agent_task is not None and not self._agent_task.done()):
            return
        self._turn_seq += 1
        turn_id = "%s#t%d" % (self.session_id, self._turn_seq)
        self.agent_speaking = True
        self._agent_turn_id = turn_id
        self._agent_kind = kind
        self._agent_text_parts = []
        self._agent_pending_text = ""
        self._agent_done = False
        # 浏览器 TTS：按句 outstanding；服务端 TTS：整轮 1 个播放完成信号（客户端队列播完上报 ended）
        self._outstanding_tts = 0 if self.tts_mode == "browser" else 1
        if kind == "llm":
            self._responded_utterance = self._utterance_seq
        self._record(
            "agent_turn_start",
            t_ms,
            turn_id=turn_id,
            kind=kind,
            turn_index=self.turn_index,
        )
        await self._send(
            {"type": "agent_turn_start", "turn_id": turn_id, "kind": kind, "t_ms": int(t_ms)}
        )
        user_text = self.last_user_text or self.user_partial_text
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        if kind == "backchannel":
            self._agent_task = asyncio.create_task(self._run_backchannel_turn(turn_id))
        else:
            self._agent_task = asyncio.create_task(self._run_llm_turn(turn_id, messages))

    async def _run_backchannel_turn(self, turn_id: str) -> None:
        try:
            await self._emit_sentence(turn_id, "嗯嗯")
            if self._tts_queue is not None:
                await self._tts_queue.join()
            self._agent_done = True
            self._record("agent_done", None, turn_id=turn_id, kind="backchannel", text="嗯嗯")
            if self.tts_mode != "browser":
                self._outstanding_tts = 0
            if self._outstanding_tts == 0:
                await self._finish_agent_turn(None, status="completed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail_agent_turn(turn_id, exc)

    async def _run_llm_turn(self, turn_id: str, messages: list[dict[str, Any]]) -> None:
        try:
            async for chunk in self.llm.stream(turn_id, messages):
                if not chunk:
                    continue
                self._record("llm_token", None, turn_id=turn_id, token=chunk)
                self._agent_text_parts.append(chunk)
                self._agent_pending_text += chunk
                await self._send(
                    {"type": "llm_token", "turn_id": turn_id, "token": chunk, "t_ms": self._now()}
                )
                await self._flush_sentences(turn_id, force=False)
            await self._flush_sentences(turn_id, force=True)
            if self._tts_queue is not None:
                # 等所有句子的 TTS 合成/发送完成后再发 llm_done：保持“llm_done 之后不再有 tts_chunk”
                # 的客户端约定（服务端 PCM 播放器据此判断整轮播放结束），同时 LLM token 不被阻塞。
                await self._tts_queue.join()
            full_text = "".join(self._agent_text_parts)
            self.last_agent_text = full_text
            self._record(
                "llm_done",
                None,
                turn_id=turn_id,
                text=full_text,
                n_tokens=len(self._agent_text_parts),
            )
            await self._send(
                {
                    "type": "llm_done",
                    "turn_id": turn_id,
                    "text": full_text,
                    "t_ms": self._now(),
                }
            )
            self._agent_done = True
            if self._outstanding_tts == 0:
                await self._finish_agent_turn(None, status="completed")
        except asyncio.CancelledError:
            dropped = "".join(self._agent_text_parts) + self._agent_pending_text
            try:
                self._record(
                    "llm_cancel",
                    None,
                    turn_id=turn_id,
                    dropped_text=dropped,
                    dropped_chars=len(dropped),
                    reason="cancelled",
                )
            except Exception:
                pass
            raise
        except Exception as exc:
            await self._fail_agent_turn(turn_id, exc)

    async def _flush_sentences(self, turn_id: str, force: bool) -> None:
        pending = self._agent_pending_text
        while True:
            m = _SENTENCE_END.search(pending)
            if m is None:
                break
            sentence = pending[: m.end()].strip()
            pending = pending[m.end():]
            if sentence:
                await self._emit_sentence(turn_id, sentence)
        if force and pending.strip():
            await self._emit_sentence(turn_id, pending.strip())
            pending = ""
        self._agent_pending_text = pending

    async def _emit_sentence(self, turn_id: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._record("tts_text", None, turn_id=turn_id, text=text)
        await self._send({"type": "tts_text", "turn_id": turn_id, "text": text, "t_ms": self._now()})
        if self.tts_mode == "browser":
            self._outstanding_tts += 1
            return
        if self.tts is None:
            return
        assert self._tts_queue is not None
        self._tts_queue.put_nowait((turn_id, text))
        return

    async def _tts_worker(self) -> None:
        """服务端 TTS 句子队列 worker：按入队顺序合成并发送，保持音频块顺序。"""
        assert self._tts_queue is not None
        while True:
            try:
                item = await self._tts_queue.get()
            except asyncio.CancelledError:
                raise
            try:
                if item is None:
                    break
                turn_id, text = item
                if str(turn_id) in self._cancelled_turns:
                    continue
                await self._run_tts_sentence(turn_id, text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                try:
                    self._record("error", None, message=repr(exc), stage="tts")
                except Exception:
                    pass
                await self._send({"type": "error", "message": str(exc), "stage": "tts"})
            finally:
                self._tts_queue.task_done()

    async def _run_tts_sentence(self, turn_id: str, text: str) -> None:
        if str(turn_id) in self._cancelled_turns:
            return
        assert self.tts is not None
        self._record("tts_request", None, turn_id=turn_id, text=text)
        n_chunks = 0
        n_bytes = 0
        async for chunk in self.tts.stream(turn_id, text):
            n_chunks += 1
            n_bytes += len(chunk)
            self._record("tts_chunk", None, turn_id=turn_id, n_bytes=len(chunk), n_chunks=n_chunks)
            await self._send_audio(chunk)
        self._record("tts_done", None, turn_id=turn_id, text=text, n_chunks=n_chunks, n_bytes=n_bytes)
        await self._send(
            {
                "type": "tts_done",
                "turn_id": turn_id,
                "text": text,
                "n_chunks": n_chunks,
                "n_bytes": n_bytes,
                "t_ms": self._now(),
            }
        )

    async def _fail_agent_turn(self, turn_id: str, exc: Exception) -> None:
        self.last_error = repr(exc)
        try:
            self._record("error", None, turn_id=turn_id, message=repr(exc), stage="agent")
        except Exception:
            pass
        await self._send({"type": "error", "turn_id": turn_id, "message": str(exc)})
        await self._finish_agent_turn(None, status="error", reason=repr(exc))

    async def _finish_agent_turn(
        self, t_ms: int | None, status: str = "completed", reason: str | None = None
    ) -> None:
        if not self.agent_speaking and self._agent_turn_id is None:
            return
        t = self._now() if t_ms is None else max(int(t_ms), self._last_record_t)
        turn_id = self._agent_turn_id
        self._record(
            "agent_turn_end",
            t,
            turn_id=turn_id,
            status=status,
            reason=reason,
            text="".join(self._agent_text_parts) or None,
        )
        await self._send(
            {
                "type": "agent_turn_end",
                "turn_id": turn_id,
                "status": status,
                "reason": reason,
                "t_ms": t,
            }
        )
        if self.state == "speaking":
            nxt = apply_action(
                "speaking",
                "hold",
                user_speaking=self.user_speaking,
                user_bargein=self.user_speaking and self.bargein_allowed,
            )
            self._record(
                "state_update",
                t,
                reason="agent_turn_end",
                state_before=self.state,
                state_next=nxt,
                user_speaking=self.user_speaking,
                agent_speaking=False,
            )
            self.state = nxt
        self.agent_speaking = False
        self._agent_turn_id = None
        self._agent_kind = None
        self._agent_task = None
        self._agent_done = False
        self._agent_pending_text = ""
        self._outstanding_tts = 0

    async def _cancel_agent(
        self, t_ms: int, reason: str, source: str = "policy", *, record_bargein: bool = True
    ) -> None:
        if not self.agent_speaking and self._agent_task is None:
            return
        t = int(t_ms)
        turn_id = self._agent_turn_id
        llm_in_progress = not self._agent_done
        if record_bargein:
            self._record(
                "bargein",
                t,
                reason=reason,
                source=source,
                turn_id=turn_id,
                user_speaking=self.user_speaking,
                state_before=self.state,
                agent_speaking=self.agent_speaking,
                llm_in_progress=llm_in_progress,
            )
            await self._send(
                {
                    "type": "bargein",
                    "reason": reason,
                    "source": source,
                    "turn_id": turn_id,
                    "t_ms": t,
                }
            )
        self._record(
            "tts_cancel",
            t,
            turn_id=turn_id,
            reason=reason,
            source=source,
            llm_in_progress=llm_in_progress,
        )
        await self._send(
            {"type": "tts_cancel", "turn_id": turn_id, "reason": reason, "t_ms": t}
        )
        if turn_id and self.llm is not None:
            self.llm.cancel(turn_id)
        if turn_id and self.tts is not None:
            self.tts.cancel(turn_id)
        if turn_id:
            self._cancelled_turns.add(str(turn_id))
        task = self._agent_task
        self._agent_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        await self._finish_agent_turn(t, status="cancelled", reason=reason)

    # ------------------------------------------------------------------ #
    # 客户端事件
    # ------------------------------------------------------------------ #
    async def on_playback_event(self, event: dict[str, Any], t_ms: int) -> None:
        if self._closed or self.degraded:
            return
        async with self._lock:
            name = str(event.get("event") or event.get("kind") or "unknown")
            text = event.get("text")
            client_t_ms = event.get("t_ms")
            self._record(
                "playback_event",
                t_ms,
                event=name,
                text=text,
                client_t_ms=client_t_ms,
                turn_id=event.get("turn_id") or self._agent_turn_id,
                position_ms=event.get("position_ms"),
            )
            if name in ("ended", "stopped"):
                if self._outstanding_tts > 0:
                    self._outstanding_tts -= 1
                if (
                    self.agent_speaking
                    and self._agent_done
                    and self._outstanding_tts == 0
                ):
                    await self._finish_agent_turn(
                        t_ms, status="completed" if name == "ended" else "stopped"
                    )

    async def on_client_bargein(self, t_ms: int, reason: str = "client_stop") -> None:
        """客户端“停止播放/打断”按钮：停止播放 + 取消生成 + 记录 dropped。"""
        if self._closed or self.degraded:
            return
        async with self._lock:
            if self.agent_speaking or self._agent_task is not None:
                await self._cancel_agent(t_ms, reason=reason, source="client")
            else:
                self._record("client_event", t_ms, event="bargein_noop", reason=reason)
        await self.tick(t_ms)

    # ------------------------------------------------------------------ #
    # 自检辅助
    # ------------------------------------------------------------------ #
    def decision_records(self) -> list[dict[str, Any]]:
        return [r for r in self.recorder.records if r.get("type") == "decision"]

    def log_hash(self) -> str | None:
        return self.recorder.log_hash
