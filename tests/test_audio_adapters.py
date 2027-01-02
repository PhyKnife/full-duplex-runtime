import asyncio
import math
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.adapters import (  # noqa: E402
    SAMPLE_RATE,
    AsrEvent,
    SileroVAD,
    StubASR,
    StubLLM,
    StubTTS,
    StubVAD,
    create_asr,
    create_llm,
    create_tts,
    create_vad,
    frame_duration_ms,
    pcm16_rms,
    refine_last_word_end,
)


def tone_frame(ms: int = 40, amp: float = 0.3, freq: float = 440.0, phase_ms: int = 0) -> bytes:
    n = int(SAMPLE_RATE * ms / 1000)
    samples = []
    for i in range(n):
        v = amp * math.sin(2.0 * math.pi * freq * (phase_ms + i) / SAMPLE_RATE)
        samples.append(int(max(-1.0, min(1.0, v)) * 32767))
    return struct.pack("<" + "h" * n, *samples)


def silence(ms: int = 40) -> bytes:
    n = int(SAMPLE_RATE * ms / 1000)
    return b"\x00\x00" * n


class TestStubVAD(unittest.TestCase):
    def test_energy(self):
        self.assertAlmostEqual(pcm16_rms(silence(40)), 0.0, places=6)
        self.assertGreater(pcm16_rms(tone_frame(40)), 0.1)
        self.assertEqual(frame_duration_ms(tone_frame(40)), 40)

    def test_speech_start_end(self):
        vad = StubVAD(min_speech_ms=160, min_silence_ms=240)
        events = []
        t = 0
        for _ in range(5):  # 200ms speech
            t += 40
            events += vad.push(tone_frame(40), t)
        self.assertEqual([e.kind for e in events], ["speech_start"])
        self.assertLessEqual(events[0].t_ms, 40)  # 实际语音起点（帧级）
        for _ in range(6):  # 240ms silence → end
            t += 40
            events += vad.push(silence(40), t)
        self.assertEqual([e.kind for e in events], ["speech_start", "speech_end"])
        self.assertEqual(events[1].t_ms, 200)  # 最后语音帧结束（真实声学边界）
        self.assertEqual(events[1].detect_t_ms, t)

    def test_flush_short_utterance(self):
        vad = StubVAD(min_speech_ms=160, min_silence_ms=240)
        events = []
        for i in range(2):  # 80ms < min_speech
            events += vad.push(tone_frame(40), 40 * (i + 1))
        self.assertEqual(events, [])
        events = vad.flush(100)
        self.assertEqual([e.kind for e in events], ["speech_start", "speech_end"])
        self.assertEqual(events[1].t_ms, 80)
        self.assertEqual(events[1].detect_t_ms, 100)


class TestVADVoicedDuration(unittest.TestCase):
    def test_stub_voiced_end_excludes_trailing_silence(self):
        """持续说话时长按最后“有声”块计：尾静默不推进 voiced 时长（避免短附和放大到 600ms）。"""
        vad = StubVAD(min_speech_ms=160, min_silence_ms=1000)
        events = []
        t = 0
        for _ in range(10):  # 400ms 有声
            t += 40
            events += vad.push(tone_frame(40), t)
        self.assertEqual(vad.last_voiced_audio_ms(), 400)
        for _ in range(10):  # 400ms 尾静默（未达 min_silence，仍在同一语音段）
            t += 40
            events += vad.push(silence(40), t)
        self.assertEqual(vad.last_voiced_audio_ms(), 400, "尾静默不应推进 voiced 时长")
        self.assertIn("speech_start", [e.kind for e in events])
        self.assertNotIn("speech_end", [e.kind for e in events])
        for _ in range(5):  # 恢复说话 → voiced 推进
            t += 40
            events += vad.push(tone_frame(40), t)
        self.assertEqual(vad.last_voiced_audio_ms(), 1000)


class TestStubASR(unittest.TestCase):
    def test_partial_and_committed_words(self):
        asr = StubASR(phrase="你好，世界。", word_ms=100, partial_step_ms=100)
        events = []
        t = 0
        for i in range(6):  # 240ms speech
            t += 40
            events += asr.push(tone_frame(40), t, speech=True)
        for i in range(2):  # 80ms silence
            t += 40
            events += asr.push(silence(40), t, speech=False)
        events += asr.flush(t)
        kinds = [e.kind for e in events]
        self.assertIn("partial", kinds)
        self.assertEqual(kinds[-1], "committed")
        committed = events[-1]
        self.assertEqual(committed.text, "你好，世界。")
        self.assertTrue(committed.words)
        last_end = committed.words[-1].end_ms
        self.assertEqual(last_end, 240)  # 最后语音帧结束
        self.assertGreaterEqual(committed.words[0].start_ms, 0)

    def test_suppress_partial_buffers_for_final_commit(self):
        """收尾期 suppress_partial=True：只缓冲不产出 partial，flush 仍可 committed 整段。"""
        asr = StubASR(phrase="你好，请介绍一下你自己。", partial_step_ms=160, word_ms=180)
        events = []
        t = 0
        for _ in range(20):  # 800ms 有声
            t += 40
            events += asr.push(tone_frame(40), t, speech=True, suppress_partial=True)
        self.assertEqual([e.kind for e in events], [], "收尾期不应产出 partial")
        t += 40
        events = asr.flush(t)
        self.assertEqual([e.kind for e in events], ["committed"])
        self.assertTrue(events[0].text)

    def test_reset(self):
        asr = StubASR(phrase="abc def")
        asr.push(tone_frame(40), 40, speech=True)
        asr.reset()
        self.assertEqual(asr.flush(80), [])


class TestStubLLMTTS(unittest.IsolatedAsyncioTestCase):
    async def test_stub_llm_stream(self):
        llm = StubLLM(reply="abcdef", first_delay_ms=0, chunk_delay_ms=0, chunk_chars=2)
        chunks = [c async for c in llm.stream("t1", [{"role": "user", "content": "hi"}])]
        self.assertEqual("".join(chunks), "abcdef")

    async def test_stub_llm_cancel(self):
        llm = StubLLM(reply="abcdefgh", first_delay_ms=0, chunk_delay_ms=20, chunk_chars=1)
        got = []
        async for c in llm.stream("t2", [{"role": "user", "content": "hi"}]):
            got.append(c)
            llm.cancel("t2")
        self.assertLess(len(got), 8)

    async def test_stub_tts_duration_and_cancel(self):
        tts = StubTTS(ms_per_char=20, min_ms=80, chunk_ms=40, chunk_delay_ms=0)
        data = b"".join([c async for c in tts.stream("t1", "abc")])
        self.assertEqual(len(data), int(80 * SAMPLE_RATE / 1000) * 2)  # 80ms
        tts2 = StubTTS(ms_per_char=40, min_ms=80, chunk_ms=40, chunk_delay_ms=10)
        got = []
        async for c in tts2.stream("t2", "abcdef"):
            got.append(c)
            tts2.cancel("t2")
        self.assertLess(len(got), 5)


class TestFactories(unittest.TestCase):
    def test_factories(self):
        self.assertIsInstance(create_vad("stub"), StubVAD)
        self.assertIsInstance(create_asr("stub"), StubASR)
        self.assertIsInstance(create_llm("stub"), StubLLM)
        self.assertIsNone(create_tts("browser"))
        self.assertIsInstance(create_tts("stub"), StubTTS)
        # qwen3-4b 现在是本地 Transformers 适配器（不加载模型，只构造；4B 需 GPU 运行）
        llm = create_llm("qwen3-4b")
        self.assertEqual(type(llm).__name__, "TransformersLLM")
        with self.assertRaises(ValueError):
            create_vad("nope")


class _FakeSileroModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, sr):
        self.calls += 1
        return 0.9 if self.calls <= 12 else 0.05

    def reset_states(self):
        pass


class _AlwaysHighProbModel:
    """不论能量都返回高概率（验证起点能量门槛用）。"""

    def __call__(self, x, sr):
        return 0.95

    def reset_states(self):
        pass


class TestSileroVADStateMachine(unittest.TestCase):
    def test_state_machine_with_fake_model(self):
        vad = SileroVAD(threshold=0.5, min_speech_ms=200, min_silence_ms=300, model=_FakeSileroModel())
        events = []
        t = 0
        for _ in range(10):  # 400ms 语音（高能量，满足起点能量门槛）
            t += 40
            events += vad.push(tone_frame(40), t)
        for _ in range(15):  # 600ms 静音 → speech_end
            t += 40
            events += vad.push(silence(40), t)
        kinds = [e.kind for e in events]
        self.assertIn("speech_start", kinds)
        self.assertIn("speech_end", kinds)
        start = next(e for e in events if e.kind == "speech_start")
        end = next(e for e in events if e.kind == "speech_end")
        self.assertGreaterEqual(start.t_ms, 0)
        self.assertGreater(end.t_ms, start.t_ms)
        self.assertGreaterEqual(end.detect_t_ms, end.t_ms)

    def test_low_energy_silence_does_not_start_speech(self):
        """Silero 概率再高，能量低于门槛的近静音也不应触发语音段（避免 ASR 对静音幻听）。"""
        vad = SileroVAD(threshold=0.5, min_speech_ms=200, min_silence_ms=300,
                        energy_floor=0.015, model=_AlwaysHighProbModel())
        events = []
        t = 0
        for _ in range(15):  # 600ms 静音
            t += 40
            events += vad.push(silence(40), t)
        kinds = [e.kind for e in events]
        self.assertNotIn("speech_start", kinds)
        self.assertNotIn("speech_end", kinds)
        for _ in range(10):  # 400ms 语音
            t += 40
            events += vad.push(tone_frame(40), t)
        self.assertIn("speech_start", [e.kind for e in events])


class TestEnergyWordEndRefine(unittest.TestCase):
    def test_extends_to_voiced_tail(self):
        pcm = tone_frame(20, amp=0.3) * 10 + silence(20) * 10  # 200ms 语音 + 200ms 静音
        base = 1000
        # Whisper 末词 end 落在语音中段（流内 60ms）→ 应延伸到语音能量尾（200ms）
        refined = refine_last_word_end(pcm, base, base + 60, max_extend_ms=300)
        self.assertEqual(refined, base + 200)

    def test_does_not_extend_from_silence(self):
        pcm = tone_frame(20, amp=0.3) * 5 + silence(20) * 10  # 100ms 语音 + 静音
        base = 1000
        # 末词 end 已在静音帧（120ms）→ 不向后寻找新语音
        self.assertEqual(refine_last_word_end(pcm, base, base + 120, max_extend_ms=300), base + 120)

    def test_bridges_short_low_energy_dip(self):
        # 末词 end 落在 20ms 低能量帧（0.014<0.015），紧接 5 帧语音：应跨过 ≤40ms 低能量帧延伸
        pcm = tone_frame(20, amp=0.3) * 3 + tone_frame(20, amp=0.02) + tone_frame(20, amp=0.3) * 5 + silence(20) * 5
        base = 1000
        refined = refine_last_word_end(pcm, base, base + 60, max_extend_ms=300)
        self.assertEqual(refined, base + 180)

    def test_caps_extension(self):
        # 800ms 连续语音 + 400ms 静音（静音占比足够让 P10 噪声估计落在静音上）
        pcm = tone_frame(20, amp=0.3) * 40 + silence(20) * 20
        base = 1000
        refined = refine_last_word_end(pcm, base, base + 60, max_extend_ms=300)
        self.assertEqual(refined, base + 60 + 300)


class _EnergySileroModel:
    """按 chunk 能量返回语音概率的假 Silero 模型（测试用）。"""

    def __call__(self, x, sr):
        return 0.9 if float(x.abs().mean().item()) > 0.05 else 0.05

    def reset_states(self):
        pass


class TestSileroVADClock(unittest.TestCase):
    def test_event_time_tracks_session_clock_across_ptt_gap(self):
        """PTT 松开产生的静默间隔不应让 VAD event_t_ms 落后会话时钟（与 ASR 词时间戳同基准）。"""
        vad = SileroVAD(threshold=0.5, min_speech_ms=200, min_silence_ms=300,
                        energy_floor=0.015, model=_EnergySileroModel())
        events = []
        t = 0
        for _ in range(10):  # 400ms 语音
            t += 40
            events += vad.push(tone_frame(40), t)
        for _ in range(12):  # 480ms 静音 → speech_end
            t += 40
            events += vad.push(silence(40), t)
        starts = [e for e in events if e.kind == "speech_start"]
        ends = [e for e in events if e.kind == "speech_end"]
        self.assertTrue(starts and ends)
        self.assertAlmostEqual(ends[0].t_ms, 400, delta=80)
        # 模拟 PTT 松开（服务端 on_audio_end 会调用 vad.flush）：12 秒后再按下说话
        vad.flush(t)
        t = 20000
        events2 = []
        for _ in range(10):
            t += 40
            events2 += vad.push(tone_frame(40), t)
        starts2 = [e for e in events2 if e.kind == "speech_start"]
        self.assertTrue(starts2, "第二次按下应产生 speech_start")
        self.assertLess(abs(starts2[0].t_ms - 20000), 100,
                        "VAD 事件时间应接近会话时间 20000ms，而不是累计流时间")
        self.assertGreater(starts2[0].detect_t_ms, 20000)

    def test_flush_resets_stream_clock(self):
        vad = SileroVAD(threshold=0.5, min_speech_ms=200, min_silence_ms=300,
                        energy_floor=0.015, model=_EnergySileroModel())
        t = 0
        for _ in range(8):  # 320ms 语音（说话中）
            t += 40
            vad.push(tone_frame(40), t)
        flushed = vad.flush(t)
        self.assertTrue(any(e.kind == "speech_end" for e in flushed))
        events = []
        t = 9000
        for _ in range(10):
            t += 40
            events += vad.push(tone_frame(40), t)
        starts = [e for e in events if e.kind == "speech_start"]
        self.assertTrue(starts)
        self.assertLess(abs(starts[0].t_ms - 9000), 100)


if __name__ == "__main__":
    unittest.main()
