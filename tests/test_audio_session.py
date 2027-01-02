import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.adapters import (  # noqa: E402
    AsrEvent,
    AsrWord,
    RecordingTransport,
    StubASR,
    StubLLM,
    StubVAD,
)
from runtime.audio.online_ir import online_decision_field_errors  # noqa: E402
from runtime.audio.session import SessionConfig, SessionOrchestrator, build_policy  # noqa: E402
from runtime.audio.timeline import verify_timeline  # noqa: E402
from tools.align_audio_timeline import check_timeline, overall  # noqa: E402
from tools.p7_smoke import silence_frames, tone_frames  # noqa: E402


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self) -> int:
        return self.now


class HoldOnUserSpeechPolicy:
    """测试用策略：用户在代理说话期间开口 → hold（让出话轮）。"""

    name = "test-hold-policy"

    def decide(self, *, state, semantic_state, t_ms, history):
        if state == "speaking" and semantic_state.get("user_speaking"):
            return "hold", 0.99
        if state == "ready_to_speak" and semantic_state.get("requires_response"):
            return "speak", 0.99
        return "continue_listen", 0.9


class AudioSessionTestBase(unittest.IsolatedAsyncioTestCase):
    async def make_session(self, td: str, *, session_id: str = "sess", mode: str = "ptt",
                           aec_ok: bool = False, policy: str = "rule",
                           phrase: str = "你好，请介绍一下你自己。",
                           llm: StubLLM | None = None, tts_mode: str = "browser",
                           vad: StubVAD | None = None, asr: StubASR | None = None,
                           save_audio: bool = False, asr_async: bool = False):
        clock = FakeClock()
        transport = RecordingTransport()
        s = SessionOrchestrator(
            SessionConfig(
                session_id=session_id,
                mode=mode,
                policy=policy,
                vad=vad or StubVAD(),
                asr=asr or StubASR(phrase=phrase),
                llm=llm or StubLLM(reply="好的。", first_delay_ms=0, chunk_delay_ms=0),
                tts_mode=tts_mode,
                transport=transport,
                session_dir=Path(td) / session_id,
                aec_ok=aec_ok,
                clock=clock,
                save_audio=save_audio,
                asr_async=asr_async,
            )
        )
        await s.start(t_ms=0)
        return s, clock, transport

    async def feed(self, s, clock, frames, t):
        for f in frames:
            t += 40
            clock.now = t
            await s.push_audio(f, t)
        return t

    async def user_turn(self, s, clock, t, speech_ms: int = 320, silence_ms: int = 240,
                        release: bool = True):
        t = await self.feed(s, clock, tone_frames(speech_ms), t)
        t = await self.feed(s, clock, silence_frames(silence_ms), t)
        if release:
            t += 40
            clock.now = t
            await s.on_audio_end(t)
        return t

    async def ack_playback(self, s, clock, transport, t, only_first: bool = False):
        tts = [m for m in transport.json_messages if m.get("type") == "tts_text"]
        if only_first:
            tts = tts[:1]
        for m in tts:
            t += 20
            clock.now = t
            await s.on_playback_event(
                {"event": "started", "text": m["text"], "turn_id": m["turn_id"]}, t
            )
            t += 20
            clock.now = t
            await s.on_playback_event(
                {"event": "ended", "text": m["text"], "turn_id": m["turn_id"]}, t
            )
        return t


class TestPttTurn(AudioSessionTestBase):
    async def test_ptt_turn_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport = await self.make_session(td, session_id="ptt1", policy="rule")
            try:
                t = await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking)
                tts = [m for m in transport.json_messages if m.get("type") == "tts_text"]
                self.assertTrue(tts, "LLM 未产出 tts_text")
                self.assertEqual(tts[0]["text"], "好的。")
                t = await self.ack_playback(s, clock, transport, t)
                self.assertFalse(s.agent_speaking)
                decisions = s.decision_records()
                self.assertTrue(any(d["action"] == "speak" for d in decisions))
                self.assertEqual(decisions[-1]["action"], "speak")
                self.assertEqual(decisions[-1]["state_before"], "ready_to_speak")
                self.assertEqual(decisions[-1]["state_next"], "speaking")
                for d in decisions:
                    self.assertEqual(online_decision_field_errors(d), [])
                summary = await s.close(t + 100)
                self.assertEqual(summary["log_hash"], s.log_hash())
                records = s.recorder.records
                ok, msg = verify_timeline(records)
                self.assertTrue(ok, msg)
                align = check_timeline(records)
                self.assertNotEqual(overall(align), "未通过")
                types = [r["type"] for r in records]
                for need in ("session_start", "frame", "vad", "asr_partial", "asr_committed",
                             "decision", "llm_token", "tts_text", "playback_event",
                             "agent_turn_start", "agent_turn_end", "session_end"):
                    self.assertIn(need, types)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestBargeinAndAecGate(AudioSessionTestBase):
    async def _run_bargein(self, td, aec_ok: bool, session_id: str):
        long_reply = "这是一段很长的回复，用来测试打断取消路径是否能够停止生成并且记录丢弃的文本内容。"
        s, clock, transport = await self.make_session(
            td, session_id=session_id, mode="duplex", aec_ok=aec_ok, policy="rule",
            llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=5, chunk_chars=1),
        )
        s.policy = HoldOnUserSpeechPolicy()
        s.policy_label = s.policy.name
        s.fallback = None
        t = await self.user_turn(s, clock, 0)
        await asyncio.sleep(0.02)
        self.assertTrue(s.agent_speaking)
        # 代理说话期间用户开口（每 ~120ms 的 ticker 在真实服务端运行；这里喂 200ms 后 tick）
        t = await self.feed(s, clock, tone_frames(200), t)
        clock.now = t
        await s.tick(t)
        return s, clock, transport, t

    async def test_aec_gate_suppresses_bargein(self):
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport, t = await self._run_bargein(td, aec_ok=False, session_id="gate")
            try:
                self.assertTrue(s.agent_speaking, "AEC 未通过时不应取消代理")
                records = s.recorder.records
                self.assertFalse(any(r["type"] == "bargein" for r in records))
                last_dec = s.decision_records()[-1]
                self.assertEqual(last_dec["action"], "speak")
                self.assertEqual(last_dec["suppressed_action"], "hold")
                self.assertEqual(last_dec["aec_gate"], "bargein_suppressed")
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_bargein_cancels_and_clears_playback(self):
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport, t = await self._run_bargein(td, aec_ok=True, session_id="barge")
            try:
                self.assertFalse(s.agent_speaking)
                records = s.recorder.records
                types = [r["type"] for r in records]
                self.assertIn("bargein", types)
                self.assertIn("llm_cancel", types)
                cancel = next(r for r in records if r["type"] == "agent_turn_end" and r["status"] == "cancelled")
                self.assertEqual(cancel["reason"], "bargein")
                self.assertEqual(s.state, "interrupted")
                bargein_msg = [m for m in transport.json_messages if m.get("type") == "bargein"]
                self.assertTrue(bargein_msg)
                self.assertIn("tts_cancel", transport.types())
                self.assertIn("tts_cancel", types)
                # interrupted → yielding → listening（同一次 tick 内 normalize 最多收敛 3 步）
                clock.now = t + 40
                await s.tick(clock.now)
                self.assertEqual(s.state, "listening")
                norm_updates = [
                    r for r in s.recorder.records
                    if r["type"] == "state_update" and r.get("reason") == "normalize"
                ]
                self.assertTrue(any(r["state_next"] == "yielding" for r in norm_updates))
                self.assertTrue(any(r["state_next"] == "listening" for r in norm_updates))
                for d in s.decision_records():
                    self.assertEqual(online_decision_field_errors(d), [])
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
                self.assertNotEqual(overall(check_timeline(s.recorder.records)), "未通过")
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestClientStop(AudioSessionTestBase):
    async def test_client_stop_cancels_generation_and_does_not_respeak(self):
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来测试客户端停止播放按钮是否能够取消生成。"
            s, clock, transport = await self.make_session(
                td, session_id="stop", mode="ptt", policy="rule",
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=5, chunk_chars=1),
            )
            try:
                t = await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking)
                clock.now = t + 20
                await s.on_client_bargein(clock.now, reason="client_stop")
                self.assertFalse(s.agent_speaking)
                records = s.recorder.records
                barge = next(r for r in records if r["type"] == "bargein")
                self.assertEqual(barge["source"], "client")
                self.assertEqual(barge["reason"], "client_stop")
                self.assertIn("tts_cancel", transport.types())
                n_speak_turns = sum(1 for r in records if r["type"] == "agent_turn_start")
                # 同一用户话轮不重复抢话
                for dt in (80, 160, 320):
                    clock.now = t + dt
                    await s.tick(clock.now)
                self.assertEqual(sum(1 for r in s.recorder.records if r["type"] == "agent_turn_start"), n_speak_turns)
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestSftBargeinGuard(AudioSessionTestBase):
    async def _agent_speaking_session(self, td, session_id: str, phrases: list[str]):
        long_reply = "这是一段很长的回复，用来测试中文持续说话护栏是否触发让出以及附和不被打断。"
        asr = StubASR(phrases=phrases, word_ms=100, partial_step_ms=100)
        s, clock, transport = await self.make_session(
            td, session_id=session_id, mode="duplex", aec_ok=True, policy="sft",
            asr=asr,
            llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=5, chunk_chars=1),
        )
        t = await self.user_turn(s, clock, 0)  # 第一句 → SFT 头 speak
        await asyncio.sleep(0.02)
        self.assertTrue(s.agent_speaking, "第一句未能触发代理说话")
        return s, clock, transport, t

    async def _speak_while_agent(self, s, clock, t, ms: int = 640):
        t2 = t
        frames = tone_frames(ms)
        for i, f in enumerate(frames):
            t2 += 40
            clock.now = t2
            await s.push_audio(f, t2)
            if (i + 1) % 3 == 0:  # 模拟 ~120ms ticker
                clock.now = t2
                await s.tick(t2)
        clock.now = t2
        await s.tick(t2)
        return t2

    async def test_chinese_sustained_speech_yields(self):
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport, t = await self._agent_speaking_session(
                td, "guard-cn", ["你好，请介绍一下你自己。", "等等"]
            )
            try:
                t2 = await self._speak_while_agent(s, clock, t, ms=640)
                self.assertFalse(s.agent_speaking, "持续中文说话应触发让出")
                recs = s.recorder.records
                types = [r["type"] for r in recs]
                self.assertIn("bargein", types)
                self.assertIn("llm_cancel", types)
                guard = [d for d in s.decision_records() if d.get("fallback_reason") == "sustained_user_speech"]
                self.assertTrue(guard, "应记录 sustained_user_speech 护栏决策")
                self.assertEqual(guard[0]["action"], "hold")
                self.assertTrue(guard[0].get("yield_guard"))
                for d in s.decision_records():
                    self.assertEqual(online_decision_field_errors(d), [])
                await s.close(t2 + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
                self.assertNotEqual(overall(check_timeline(s.recorder.records)), "未通过")
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_backchannel_does_not_interrupt(self):
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport, t = await self._agent_speaking_session(
                td, "guard-bc", ["你好，请介绍一下你自己。", "嗯嗯"]
            )
            try:
                t2 = await self._speak_while_agent(s, clock, t, ms=640)
                self.assertTrue(s.agent_speaking, "附和（嗯嗯）不应打断代理")
                recs = s.recorder.records
                self.assertFalse(any(r["type"] == "bargein" for r in recs))
                self.assertFalse(
                    any(d.get("fallback_reason") == "sustained_user_speech" for d in s.decision_records())
                )
                await s.close(t2 + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestSaveAudioDebug(AudioSessionTestBase):
    async def test_save_audio_wav_written_when_enabled(self):
        import wave
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport = await self.make_session(
                td, session_id="wav", save_audio=True
            )
            try:
                t = await self.feed(s, clock, tone_frames(200), 0)
                await s.close(t + 100)
                wav_path = Path(td) / "wav" / "audio.wav"
                self.assertTrue(wav_path.exists(), "save_audio=True 应写出 audio.wav")
                with wave.open(str(wav_path), "rb") as w:
                    self.assertEqual(w.getnchannels(), 1)
                    self.assertEqual(w.getsampwidth(), 2)
                    self.assertEqual(w.getframerate(), 16000)
                    self.assertEqual(w.getnframes(), 16000 * 200 // 1000)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_save_audio_off_by_default(self):
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport = await self.make_session(td, session_id="wav-off")
            try:
                t = await self.feed(s, clock, tone_frames(80), 0)
                await s.close(t + 100)
                self.assertFalse((Path(td) / "wav-off" / "audio.wav").exists())
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestSustainedSpeechGuardUsesAudioClock(AudioSessionTestBase):
    async def test_guard_not_triggered_by_wall_clock_drift(self):
        """双工长会话墙钟/采样时钟漂移时，持续说话护栏按音频采样时长（≥600ms）而不是墙钟。"""
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来测试墙钟漂移下护栏是否按音频时长判断，不会因为墙钟更快而提前让出。"
            s, clock, transport = await self.make_session(
                td, session_id="guard-drift", mode="duplex", aec_ok=True, policy="rule",
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=1000, chunk_chars=1),
            )
            try:
                t = await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking, "第一句应触发代理说话")
                first_guard_frame = None
                # 模拟墙钟每帧跳 200ms（远大于 40ms 音频采样）；旧实现按墙钟会在 ~320ms 音频时就误触发
                for i in range(1, 19):
                    clock.now += 200
                    await s.push_audio(tone_frames(40)[0], clock.now)
                    await s.tick(clock.now)
                    guards = [
                        d for d in s.decision_records()
                        if d.get("fallback_reason") == "sustained_user_speech"
                    ]
                    if guards:
                        first_guard_frame = i
                        break
                self.assertIsNotNone(first_guard_frame, "持续音频语音应最终触发护栏")
                self.assertGreaterEqual(
                    first_guard_frame, 15,
                    "护栏应按音频采样时长判断（≥600ms≈15 帧），不应被墙钟漂移提前触发",
                )
                self.assertFalse(s.agent_speaking)
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestUtteranceCommitGate(AudioSessionTestBase):
    async def test_no_speak_before_current_utterance_committed(self):
        """ASR 尚未 committed 当前话语时不得基于旧文本抢答；committed 后才回复当前问题。"""
        with tempfile.TemporaryDirectory() as td:
            s, clock, transport = await self.make_session(
                td, session_id="commit-gate", policy="rule"
            )
            try:
                clock.now = 1000
                s.state = "ready_to_speak"
                s.last_user_end_ms = 500
                s.last_user_text = "上一句已经提交的问题"
                s._utterance_pending_commit = True
                await s.tick(clock.now)
                dec = s.decision_records()[-1]
                self.assertNotEqual(dec["action"], "speak", "当前话语未 committed 不应 speak")
                clock.now = 1100
                await s._handle_asr_event(
                    AsrEvent(
                        "committed", clock.now, clock.now, text="当前问题？",
                        words=[AsrWord("当前问题", 900, 1100)],
                    ),
                    clock.now,
                )
                await s.tick(clock.now)
                dec2 = s.decision_records()[-1]
                self.assertEqual(dec2["action"], "speak")
                self.assertEqual(s.last_user_text, "当前问题？")
                self.assertFalse(s._utterance_pending_commit)
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestBackchannelAndVoicedGuard(AudioSessionTestBase):
    async def test_repeated_backchannel_does_not_interrupt(self):
        """重复附和“嗯嗯嗯”不应触发 sustained_user_speech 让出（partial 文本即附和）。"""
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来验证重复附和不打断代理。"
            s, clock, transport = await self.make_session(
                td, session_id="bc-repeat", mode="duplex", aec_ok=True, policy="rule",
                asr=StubASR(phrases=["你好，请介绍一下你自己。", "嗯嗯嗯"]),
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=1000, chunk_chars=1),
            )
            try:
                await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking, "第一句应触发代理说话")
                for _ in range(16):  # 640ms 有声的“嗯嗯嗯”
                    clock.now += 40
                    await s.push_audio(tone_frames(40)[0], clock.now)
                    await s.tick(clock.now)
                guards = [
                    d for d in s.decision_records()
                    if d.get("fallback_reason") == "sustained_user_speech"
                ]
                self.assertFalse(guards, "重复附和（嗯嗯嗯）不应触发 sustained_user_speech 让出")
                self.assertTrue(s.agent_speaking, "重复附和不应打断代理")
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_guard_uses_voiced_ms_not_trailing_silence(self):
        """448ms 量级的短语音 + 尾静默不应被算成持续说话 600ms 而误让出。"""
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来验证尾静默不计入持续说话时长。"
            s, clock, transport = await self.make_session(
                td, session_id="voiced-guard", mode="duplex", aec_ok=True, policy="rule",
                vad=StubVAD(min_silence_ms=1000),
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=1000, chunk_chars=1),
            )
            try:
                await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking, "第一句应触发代理说话")

                def guards():
                    return [
                        d for d in s.decision_records()
                        if d.get("fallback_reason") == "sustained_user_speech"
                    ]

                for _ in range(10):  # 400ms 有声
                    clock.now += 40
                    await s.push_audio(tone_frames(40)[0], clock.now)
                    await s.tick(clock.now)
                self.assertFalse(guards(), "有声 400ms 不应触发让出")
                for _ in range(10):  # 400ms 尾静默（<1000ms min_silence，仍在同一语音段）
                    clock.now += 40
                    await s.push_audio(silence_frames(40)[0], clock.now)
                    await s.tick(clock.now)
                self.assertFalse(guards(), "尾静默不应把持续说话时长算到 600ms")
                for _ in range(10):  # 恢复说话 → 有声时长继续累计并超过 600ms
                    clock.now += 40
                    await s.push_audio(tone_frames(40)[0], clock.now)
                    await s.tick(clock.now)
                    if guards():
                        break
                self.assertTrue(guards(), "有声时长达到 600ms 后应让出")
                self.assertFalse(s.agent_speaking)
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestAsrFinalizeSuppression(AudioSessionTestBase):
    async def test_queued_pushes_suppress_partial_after_audio_end(self):
        """PTT 释放后排队中的 push 应 suppress_partial=True（避免 partial 转写拖慢 committed）。"""
        with tempfile.TemporaryDirectory() as td:
            flags = []

            class RecordingASR(StubASR):
                def push(self, frame, t_ms, speech=False, suppress_partial=False):
                    flags.append(bool(suppress_partial))
                    return super().push(
                        frame, t_ms, speech=speech, suppress_partial=suppress_partial
                    )

            s, clock, transport = await self.make_session(
                td, session_id="asr-finalize",
                asr=RecordingASR(phrase="你好，请介绍一下你自己。"), asr_async=True,
            )
            try:
                t = await self.feed(s, clock, tone_frames(320), 0)
                t += 40
                clock.now = t
                await s.on_audio_end(t)
                await asyncio.sleep(0.05)
                self.assertTrue(flags, "ASR worker 应处理排队帧")
                self.assertGreaterEqual(
                    sum(flags), len(flags) - 1,
                    "释放后的排队帧应带 suppress_partial=True",
                )
                recs = s.recorder.records
                self.assertTrue(any(r.get("type") == "asr_committed" for r in recs))
                await s.close(t + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestPolicyFactory(unittest.TestCase):
    def test_build_policy(self):
        primary, fallback, label = build_policy("rule")
        self.assertEqual(label, "rule-fsm-v0.1")
        self.assertIsNone(fallback)
        primary, fallback, label = build_policy("sft")
        self.assertIn("timing-head", label)
        self.assertIsNotNone(fallback)
        with self.assertRaises(ValueError):
            build_policy("grpo")


if __name__ == "__main__":
    unittest.main()
