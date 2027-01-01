"""P8.0.1 断线降级与传输失败的单测（无需真实设备/网络）。"""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.adapters import (  # noqa: E402
    RecordingTransport,
    StubASR,
    StubLLM,
    StubVAD,
    Transport,
)
from runtime.audio.session import SessionConfig, SessionOrchestrator  # noqa: E402
from runtime.audio.timeline import verify_timeline  # noqa: E402
from tools.p7_smoke import silence_frames, tone_frames  # noqa: E402


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self) -> int:
        return self.now


class FailOnTypeTransport(Transport):
    """在发送指定类型 JSON 时抛异常，模拟客户端断开后的发送失败。"""

    def __init__(self, fail_type: str = "agent_turn_start"):
        self.fail_type = fail_type
        self.json_messages: list[dict[str, Any]] = []
        self.binary_messages: list[bytes] = []
        self.failed = 0

    async def send_json(self, obj: dict[str, Any]) -> None:
        if obj.get("type") == self.fail_type:
            self.failed += 1
            raise RuntimeError("broken pipe")
        self.json_messages.append(obj)

    async def send_binary(self, data: bytes) -> None:
        self.binary_messages.append(data)


class P8ReconnectTestBase(unittest.IsolatedAsyncioTestCase):
    async def make_session(self, td: str, *, session_id: str, transport: Transport,
                           llm: StubLLM | None = None, mode: str = "duplex",
                           aec_ok: bool = True, asr: StubASR | None = None):
        clock = FakeClock()
        s = SessionOrchestrator(
            SessionConfig(
                session_id=session_id,
                mode=mode,
                policy="rule",
                vad=StubVAD(),
                asr=asr or StubASR(phrase="你好，请介绍一下你自己。"),
                llm=llm or StubLLM(reply="好的。", first_delay_ms=0, chunk_delay_ms=0),
                tts_mode="browser",
                transport=transport,
                session_dir=Path(td) / session_id,
                aec_ok=aec_ok,
                clock=clock,
            )
        )
        await s.start(t_ms=0)
        return s, clock

    async def feed(self, s, clock, frames, t):
        for f in frames:
            t += 40
            clock.now = t
            await s.push_audio(f, t)
        return t

    async def user_turn(self, s, clock, t, speech_ms: int = 320, silence_ms: int = 240):
        t = await self.feed(s, clock, tone_frames(speech_ms), t)
        t = await self.feed(s, clock, silence_frames(silence_ms), t)
        t += 40
        clock.now = t
        await s.on_audio_end(t)
        return t


class TestTransportLost(P8ReconnectTestBase):
    async def test_send_failure_then_tick_degrades_and_cancels(self):
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来测试传输失败后是否取消生成并完整封口时间轴。"
            transport = FailOnTypeTransport(fail_type="agent_turn_start")
            s, clock = await self.make_session(
                td, session_id="p8-fail", transport=transport,
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=30, chunk_chars=1),
            )
            try:
                t = await self.user_turn(s, clock, 0)
                self.assertTrue(s.agent_speaking or s._agent_task is not None)
                self.assertTrue(s._transport_failed, "agent_turn_start 发送失败应置传输失败标记")
                await asyncio.sleep(0.02)
                clock.now = t + 20
                await s.tick(clock.now)
                self.assertTrue(s.degraded)
                self.assertTrue(s._closed)
                records = s.recorder.records
                types = [r["type"] for r in records]
                self.assertIn("transport_lost", types)
                self.assertIn("llm_cancel", types)
                self.assertNotIn("bargein", types, "断线降级不是用户打断，不应记 bargein")
                lost = next(r for r in records if r["type"] == "transport_lost")
                self.assertEqual(lost["reason"], "transport_failed")
                end = next(r for r in records if r["type"] == "agent_turn_end")
                self.assertEqual(end["status"], "cancelled")
                self.assertEqual(end["reason"], "transport_failed")
                close_rec = next(r for r in records if r["type"] == "session_close")
                self.assertEqual(close_rec["reason"], "transport_failed")
                state_upd = [
                    r for r in records
                    if r["type"] == "state_update" and r.get("reason") == "transport_lost"
                ]
                self.assertTrue(state_upd and state_upd[-1]["state_next"] == "listening")
                ok, msg = verify_timeline(records)
                self.assertTrue(ok, msg)
                # 降级后不再接受音频/tick
                n_after = len(s.recorder.records)
                clock.now = 200
                await s.push_audio(tone_frames(40)[0], 200)
                await s.tick(200)
                self.assertEqual(len(s.recorder.records), n_after)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_explicit_transport_lost_cancels_agent_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来测试显式断线降级路径以及重复调用的幂等性。"
            transport = RecordingTransport()
            s, clock = await self.make_session(
                td, session_id="p8-lost", transport=transport,
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=30, chunk_chars=1),
            )
            try:
                t = await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking)
                clock.now = t + 20
                summary = await s.on_transport_lost(clock.now, reason="transport_lost")
                self.assertTrue(s.degraded)
                self.assertTrue(s._closed)
                records = s.recorder.records
                types = [r["type"] for r in records]
                for need in ("transport_lost", "llm_cancel", "session_close", "session_end"):
                    self.assertIn(need, types)
                self.assertNotIn("bargein", types)
                self.assertIn("tts_cancel", transport.types())
                close_rec = next(r for r in records if r["type"] == "session_close")
                self.assertEqual(close_rec["reason"], "transport_lost")
                end_msgs = [m for m in transport.json_messages if m.get("type") == "session_end"]
                self.assertTrue(end_msgs)
                self.assertEqual(end_msgs[-1].get("reason"), "transport_lost")
                ok, msg = verify_timeline(records)
                self.assertTrue(ok, msg)
                self.assertEqual(summary["log_hash"], s.log_hash())
                n_records = len(records)
                again = await s.on_transport_lost(clock.now + 50, reason="transport_lost")
                self.assertTrue(again.get("already_closed"))
                self.assertEqual(len(s.recorder.records), n_records)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_normal_close_reason_is_session_end(self):
        with tempfile.TemporaryDirectory() as td:
            transport = RecordingTransport()
            s, clock = await self.make_session(td, session_id="p8-normal", transport=transport)
            try:
                await s.close(100)
                records = s.recorder.records
                close_rec = next(r for r in records if r["type"] == "session_close")
                self.assertEqual(close_rec["reason"], "session_end")
                end_msgs = [m for m in transport.json_messages if m.get("type") == "session_end"]
                self.assertEqual(end_msgs[-1].get("reason"), "session_end")
                ok, msg = verify_timeline(records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)

    async def test_close_with_transport_reason_uses_reason_for_agent_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            long_reply = "这是一段很长的回复，用来测试 close 传入断线原因时取消回合的原因字段。"
            transport = RecordingTransport()
            s, clock = await self.make_session(
                td, session_id="p8-close-reason", transport=transport,
                llm=StubLLM(reply=long_reply, first_delay_ms=0, chunk_delay_ms=30, chunk_chars=1),
            )
            try:
                t = await self.user_turn(s, clock, 0)
                await asyncio.sleep(0.02)
                self.assertTrue(s.agent_speaking)
                await s.close(t + 20, reason="idle_timeout")
                records = s.recorder.records
                end = next(
                    r for r in records
                    if r["type"] == "agent_turn_end" and r.get("status") == "cancelled"
                )
                self.assertEqual(end["reason"], "idle_timeout")
                close_rec = next(r for r in records if r["type"] == "session_close")
                self.assertEqual(close_rec["reason"], "idle_timeout")
                ok, msg = verify_timeline(records)
                self.assertTrue(ok, msg)
            finally:
                if not s._closed:
                    await s.close(clock.now + 1000)


if __name__ == "__main__":
    unittest.main()
