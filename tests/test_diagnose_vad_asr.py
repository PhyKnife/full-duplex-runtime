import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.diagnose_vad_asr import _map_streams  # noqa: E402


def _frame(t_ms: int, n_bytes: int = 1280, ms: int = 40, **extra) -> dict:
    return {"type": "frame", "t_ms": t_ms, "n_bytes": n_bytes, "ms": ms, **extra}


class TestDiagnoseStreamMapping(unittest.TestCase):
    def test_aec_probe_frames_skip_stream_but_advance_wav_offset(self):
        """AEC 探测帧在 audio.wav 中占字节，但不进 VAD/ASR 流（否则 chunk 位置偏移）。"""
        records = [
            _frame(100, aec_probe=True),   # wav 0..1280（探测）
            _frame(140, aec_probe=True),   # wav 1280..2560（探测）
            _frame(200),                   # stream0 wav 2560..3840
            _frame(240),                   # stream0 wav 3840..5120
            {"type": "vad", "kind": "speech_start", "event_t_ms": 190, "detect_t_ms": 260},
            {"type": "client_event", "event": "audio_end", "t_ms": 300},
            _frame(400),                   # stream1 wav 5120..6400
            {"type": "asr_committed", "t_ms": 500, "event_t_ms": 400, "text": "x",
             "words": [{"text": "x", "start_ms": 0, "end_ms": 120}]},
        ]
        streams, vads, commits = _map_streams(records)
        self.assertEqual(sorted(streams), [0, 1])
        self.assertEqual(len(streams[0]["frames"]), 2, "探测帧不应计入语音流")
        self.assertEqual(streams[0]["frames"][0]["wav_start"], 2560)
        self.assertEqual(streams[0]["frames"][0]["wav_end"], 3840)
        self.assertEqual(streams[0]["frames"][1]["wav_start"], 3840)
        self.assertEqual(streams[0]["wall_start"], 160)
        self.assertEqual(streams[1]["frames"][0]["wav_start"], 5120)
        self.assertEqual(streams[1]["wall_start"], 360)
        self.assertEqual(len(vads), 1)
        self.assertEqual(vads[0]["stream"], 0)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0]["last_word_end"], 120)

    def test_no_probe_offsets_unchanged(self):
        records = [
            _frame(100), _frame(140),
            {"type": "client_event", "event": "audio_end", "t_ms": 200},
            _frame(300),
        ]
        streams, _, _ = _map_streams(records)
        self.assertEqual(streams[0]["frames"][0]["wav_start"], 0)
        self.assertEqual(streams[1]["frames"][0]["wav_start"], 2560)


if __name__ == "__main__":
    unittest.main()
