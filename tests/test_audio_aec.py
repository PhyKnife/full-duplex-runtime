import asyncio
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.adapters import RecordingTransport  # noqa: E402
from runtime.audio.aec import analyze_loopback, pcm16_to_float, tone_pcm  # noqa: E402
from runtime.audio.session import SessionConfig, SessionOrchestrator  # noqa: E402
from runtime.audio.timeline import verify_timeline  # noqa: E402
from runtime.audio.adapters import StubASR, StubLLM, StubVAD  # noqa: E402


def silence_pcm(ms: int) -> bytes:
    return b"\x00\x00" * int(16000 * ms / 1000)


def pcm_frames(pcm: bytes):
    return [pcm[i : i + 1280] for i in range(0, len(pcm), 1280)]


def delayed_tone(delay_ms: int, duration_ms: int, amp: float) -> bytes:
    delay = silence_pcm(delay_ms)
    return delay + tone_pcm(duration_ms, freq=440.0, amp=amp)


class TestAecAnalyzer(unittest.TestCase):
    def test_quiet_mic_passes(self):
        ref = tone_pcm(500, freq=440.0, amp=0.25)
        res = analyze_loopback(ref, silence_pcm(500))
        self.assertTrue(res["passed"], res)
        self.assertLess(res["echo_ratio"], 0.05)

    def test_echo_detected_fails(self):
        ref = tone_pcm(500, freq=440.0, amp=0.25)
        mic = delayed_tone(100, 500, 0.2)
        res = analyze_loopback(ref, mic)
        self.assertFalse(res["passed"], res)
        self.assertEqual(res["reason"], "echo_detected")
        self.assertGreater(res["corr_max"], 0.8)
        self.assertAlmostEqual(res["lag_ms"], 100.0, delta=40.0)
        self.assertGreater(res["echo_ratio"], 0.5)

    def test_weak_echo_passes_by_ratio(self):
        ref = tone_pcm(500, freq=440.0, amp=0.25)
        mic = delayed_tone(0, 500, 0.02)  # 0.08 倍能量，低于回采比阈值
        res = analyze_loopback(ref, mic)
        self.assertTrue(res["passed"], res)
        self.assertGreater(res["corr_max"], 0.8)
        self.assertLess(res["echo_ratio"], 0.2)

    def test_insufficient_capture_fails(self):
        ref = tone_pcm(500, freq=440.0, amp=0.25)
        res = analyze_loopback(ref, silence_pcm(100))
        self.assertFalse(res["passed"])
        self.assertEqual(res["reason"], "insufficient_capture")

    def test_noise_passes(self):
        import numpy as np

        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(8000) * 0.05 * 32767).astype("<i2").tobytes()
        ref = tone_pcm(500, freq=440.0, amp=0.25)
        res = analyze_loopback(ref, noise)
        self.assertTrue(res["passed"], res)
        self.assertLess(res["corr_max"], 0.5)


class TestAecSessionProbe(unittest.IsolatedAsyncioTestCase):
    async def _probe_session(self, td: str, session_id: str, mic_pcm: bytes):
        transport = RecordingTransport()
        clock = [0]

        def now() -> int:
            return clock[0]

        s = SessionOrchestrator(
            SessionConfig(
                session_id=session_id,
                mode="duplex",
                policy="rule",
                vad=StubVAD(),
                asr=StubASR(),
                llm=StubLLM(reply="好的。", first_delay_ms=0, chunk_delay_ms=0),
                tts_mode="browser",
                transport=transport,
                session_dir=Path(td) / session_id,
                aec_ok=False,
                aec_check=True,
                aec_probe_ms=400,
                clock=now,
            )
        )
        await s.start(t_ms=0)
        self.assertFalse(s.bargein_allowed)
        res = await s.start_aec_probe(100, duration_ms=400)
        self.assertTrue(res["ok"])
        t = 100
        for f in pcm_frames(mic_pcm):
            t += 40
            clock[0] = t
            await s.push_audio(f, t)
        clock[0] = t + 20
        result = await s.finish_aec_probe(t + 20)
        return s, transport, result, clock

    async def test_quiet_probe_enables_bargein(self):
        with tempfile.TemporaryDirectory() as td:
            s, transport, result, clock = await self._probe_session(td, "aec-ok", silence_pcm(400))
            try:
                self.assertTrue(result["passed"], result)
                self.assertTrue(s.bargein_allowed)
                types = transport.types()
                self.assertIn("aec_probe", types)
                self.assertIn("aec_result", types)
                recs = s.recorder.records
                self.assertTrue(any(r["type"] == "aec_probe_start" for r in recs))
                self.assertIn("aec_result", [r["type"] for r in recs])
                # 检查期间不产生 VAD/决策
                self.assertFalse(any(r["type"] in ("vad", "decision") for r in recs))
                await s.close(clock[0] + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock[0] + 1000)

    async def test_echo_probe_keeps_bargein_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            mic = tone_pcm(400, freq=440.0, amp=0.25)  # 完整回采
            s, transport, result, clock = await self._probe_session(td, "aec-fail", mic)
            try:
                self.assertFalse(result["passed"], result)
                self.assertEqual(result["reason"], "echo_detected")
                self.assertFalse(s.bargein_allowed)
                recs = s.recorder.records
                ar = next(r for r in recs if r["type"] == "aec_result")
                self.assertFalse(ar["bargein_allowed"])
                await s.close(clock[0] + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock[0] + 1000)

    async def test_probe_requires_duplex(self):
        with tempfile.TemporaryDirectory() as td:
            transport = RecordingTransport()
            s = SessionOrchestrator(
                SessionConfig(
                    session_id="aec-ptt", mode="ptt", policy="rule",
                    vad=StubVAD(), asr=StubASR(), llm=StubLLM(reply="好的。"),
                    tts_mode="browser", transport=transport,
                    session_dir=Path(td) / "aec-ptt", aec_check=True,
                )
            )
            await s.start(t_ms=0)
            r = await s.start_aec_probe(10, duration_ms=200)
            self.assertFalse(r["ok"])
            self.assertEqual(r["reason"], "not_duplex")
            await s.close(100)


if __name__ == "__main__":
    unittest.main()
