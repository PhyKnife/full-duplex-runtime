import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.timeline import TimelineRecorder  # noqa: E402
from tools.p7_2_device_evidence import aggregate, render_report, summarize_session  # noqa: E402


def _session(td: str, sid: str) -> Path:
    d = Path(td) / sid
    rec = TimelineRecorder(d, sid)
    rec.record("session_start", 0, session_id=sid, mode="ptt", policy="rule-fsm-v0.1",
               vad="silero-vad-onnx", asr="faster-whisper-base", llm="stub-llm-v0.1",
               tts_mode="browser", ir_version="0.1", aec_ok=False, bargein_allowed=False,
               client={"ua": "UA-test"})
    rec.record("vad", 100, kind="speech_start", event_t_ms=80, detect_t_ms=100, prob=0.9, energy=0.2)
    rec.record("vad", 500, kind="speech_end", event_t_ms=400, detect_t_ms=500, prob=0.0, energy=0.0)
    rec.record("client_event", 520, event="audio_end", source="ptt_up")
    rec.record("asr_committed", 540, text="hi", event_t_ms=400,
               words=[{"text": "hi", "start_ms": 300, "end_ms": 400}], n_words=1, language="stub")
    rec.record("tts_text", 600, turn_id="s#t1", text="hi")
    rec.record("agent_turn_start", 600, turn_id="s#t1", kind="llm")
    rec.record("playback_event", 720, event="started", turn_id="s#t1", text="hi")
    rec.record("playback_event", 800, event="ended", turn_id="s#t1", text="hi", position_ms=80)
    rec.record("agent_turn_end", 850, turn_id="s#t1", status="completed")
    rec.finalize(900)
    return d


class TestP7DeviceEvidence(unittest.TestCase):
    def test_summarize_and_report(self):
        with tempfile.TemporaryDirectory() as td:
            s = summarize_session(_session(td, "dev-1"))
            self.assertEqual(s["session_id"], "dev-1")
            self.assertTrue(s["timeline_verified"])
            self.assertTrue(s["audit_ok"])
            self.assertNotEqual(s["align_status"], "未通过")
            wall = s["metrics"]["speech_end_detect_to_first_audio_ms"]
            self.assertEqual(wall["p50"], 220.0)  # detect_t 500 → playback started 720
            self.assertEqual(s["metrics"]["ptt_release_to_first_audio_ms"]["p50"], 200.0)
            agg = aggregate([s])
            self.assertEqual(agg["n_sessions"], 1)
            text = render_report([s], agg, "test")
            self.assertIn("dev-1", text)
            self.assertIn("speech_end_detect_to_first_audio_ms", text)
            self.assertIn("不替代 P7.2 正式门禁", text)


if __name__ == "__main__":
    unittest.main()
