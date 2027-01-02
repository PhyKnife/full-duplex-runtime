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
    PiperTTS,
    RecordingTransport,
    StubASR,
    StubLLM,
    StubTTS,
    StubVAD,
    create_tts,
    default_piper_model_path,
)
from runtime.audio.session import SessionConfig, SessionOrchestrator  # noqa: E402
from runtime.audio.timeline import verify_timeline  # noqa: E402
from tools.align_audio_timeline import check_timeline, overall  # noqa: E402
from tools.p7_smoke import silence_frames, tone_frames  # noqa: E402


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self) -> int:
        return self.now


class TestPiperTTS(unittest.IsolatedAsyncioTestCase):
    async def test_piper_stream_chunks_and_cancel(self):
        if not default_piper_model_path().exists():
            self.skipTest("Piper 声音模型未下载（bash scripts/setup_p7_env.sh）")
        tts = PiperTTS()
        chunks = [c async for c in tts.stream("t1", "Hello world.")]
        self.assertTrue(chunks)
        self.assertTrue(all(len(c) <= 1280 for c in chunks[:-1]))
        self.assertGreater(sum(len(c) for c in chunks), 2000)
        # 取消：合成在后台线程完成后按 40ms 分块产出，取消后不再产出剩余分块
        tts2 = PiperTTS()
        got = []
        async for c in tts2.stream("t2", "This is a longer sentence that should produce many audio chunks."):
            got.append(c)
            tts2.cancel("t2")
        self.assertGreater(len(got), 0)
        self.assertLess(len(got), 100)

    def test_factory_piper(self):
        t = create_tts("piper")
        self.assertIsInstance(t, PiperTTS)
        self.assertIsNone(create_tts("browser"))


class TestServerTtsSession(unittest.IsolatedAsyncioTestCase):
    async def test_server_tts_waits_for_playback_and_aligns_position(self):
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            transport = RecordingTransport()
            s = SessionOrchestrator(
                SessionConfig(
                    session_id="tts1",
                    mode="ptt",
                    policy="rule",
                    vad=StubVAD(),
                    asr=StubASR(phrase="你好，请介绍一下你自己。"),
                    llm=StubLLM(reply="好的。", first_delay_ms=0, chunk_delay_ms=0),
                    tts=StubTTS(ms_per_char=60, min_ms=120, chunk_ms=40, chunk_delay_ms=0),
                    tts_mode="stub",
                    transport=transport,
                    session_dir=Path(td) / "tts1",
                    clock=clock,
                )
            )
            await s.start(t_ms=0)
            try:
                t = 0
                for f in tone_frames(320):
                    t += 40
                    clock.now = t
                    await s.push_audio(f, t)
                for f in silence_frames(240):
                    t += 40
                    clock.now = t
                    await s.push_audio(f, t)
                t += 40
                clock.now = t
                await s.on_audio_end(t)
                await asyncio.sleep(0.05)
                self.assertTrue(s.agent_speaking, "服务端 TTS 应等待客户端播放结束再结束回合")
                self.assertTrue(transport.binary_messages)
                tts_msgs = [m for m in transport.json_messages if m.get("type") == "tts_text"]
                self.assertTrue(tts_msgs)
                turn_id = tts_msgs[0]["turn_id"]
                total_ms = sum(len(b) for b in transport.binary_messages) / 2 / 16000 * 1000
                t += 20
                clock.now = t
                await s.on_playback_event(
                    {"event": "started", "turn_id": turn_id, "position_ms": 0}, t
                )
                t += 20
                clock.now = t
                await s.on_playback_event(
                    {"event": "ended", "turn_id": turn_id, "position_ms": round(total_ms)}, t
                )
                self.assertFalse(s.agent_speaking)
                await s.close(t + 100)
                recs = s.recorder.records
                ok, msg = verify_timeline(recs)
                self.assertTrue(ok, msg)
                checks = {c["name"]: c for c in check_timeline(recs)}
                self.assertEqual(checks["playback_position"]["status"], "通过")
                self.assertNotEqual(overall(list(checks.values())), "未通过")
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


class TestTtsStreamingDecoupling(unittest.IsolatedAsyncioTestCase):
    async def test_llm_stream_not_blocked_by_tts_synthesis(self):
        """首句 TTS 合成不应阻塞 LLM 后续 token；句子仍按顺序合成，llm_done 在最后一块之后。"""
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            transport = RecordingTransport()
            s = SessionOrchestrator(
                SessionConfig(
                    session_id="tts2",
                    mode="ptt",
                    policy="rule",
                    vad=StubVAD(),
                    asr=StubASR(phrase="你好"),
                    llm=StubLLM(reply="Hello. This is a test.", first_delay_ms=0, chunk_delay_ms=0),
                    tts=StubTTS(ms_per_char=40, min_ms=120, chunk_ms=40, chunk_delay_ms=10),
                    tts_mode="stub",
                    transport=transport,
                    session_dir=Path(td) / "tts2",
                    clock=clock,
                )
            )
            await s.start(t_ms=0)
            try:
                t = 0
                for f in tone_frames(320):
                    t += 40
                    clock.now = t
                    await s.push_audio(f, t)
                for f in silence_frames(240):
                    t += 40
                    clock.now = t
                    await s.push_audio(f, t)
                t += 40
                clock.now = t
                await s.on_audio_end(t)
                await asyncio.sleep(0.05)
                recs = s.recorder.records
                texts = [r["text"] for r in recs if r.get("type") == "tts_text"]
                self.assertEqual(texts, ["Hello.", "This is a test."])
                text_seq = {r["text"]: r["seq"] for r in recs if r.get("type") == "tts_text"}
                # 等 worker 把两句都合成/发送完
                for _ in range(150):
                    if len([r for r in s.recorder.records if r.get("type") == "tts_done"]) >= 2:
                        break
                    await asyncio.sleep(0.02)
                recs = s.recorder.records
                dones = [r for r in recs if r.get("type") == "tts_done"]
                self.assertEqual([r["text"] for r in dones], ["Hello.", "This is a test."],
                                 "TTS 句子仍按顺序完成")
                llm_done = next(r for r in recs if r.get("type") == "llm_done")
                last_chunk = max(r["seq"] for r in recs if r.get("type") == "tts_chunk")
                self.assertGreater(
                    llm_done["seq"], last_chunk,
                    "llm_done 应在所有 TTS 块发送之后（客户端据此判断整轮播放结束）",
                )
                done_hello = next(
                    r for r in recs if r.get("type") == "tts_done" and r.get("text") == "Hello."
                )
                self.assertGreater(
                    done_hello["seq"], text_seq["This is a test."],
                    "LLM 的下一句应已发出，不应被首句 TTS 合成阻塞",
                )
                await s.close(clock.now + 100)
                ok, msg = verify_timeline(s.recorder.records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


if __name__ == "__main__":
    unittest.main()


class TestTtsServerPreload(unittest.TestCase):
    def test_preload_tts_adapter_calls_load_and_survives_errors(self):
        from runtime.audio.server import preload_tts_adapter

        class FakeTts:
            def __init__(self):
                self.loads = 0

            def _load(self):
                self.loads += 1

        t = FakeTts()
        self.assertTrue(preload_tts_adapter(t))
        self.assertEqual(t.loads, 1)
        self.assertFalse(preload_tts_adapter(None))

        class NoLoad:
            pass

        self.assertFalse(preload_tts_adapter(NoLoad()))

        class Broken:
            def _load(self):
                raise RuntimeError("boom")

        self.assertFalse(preload_tts_adapter(Broken()))
