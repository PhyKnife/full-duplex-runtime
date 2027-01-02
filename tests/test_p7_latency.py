import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.timeline import TimelineRecorder  # noqa: E402
from tools.p7_latency_report import aggregate, analyze_session, scenario_of  # noqa: E402


def _write_session(td: str, session_id: str, rows: list[tuple[int, str, dict]]) -> Path:
    d = Path(td) / session_id
    rec = TimelineRecorder(d, session_id)
    for t, typ, fields in rows:
        rec.record(typ, t, **fields)
    rec.finalize(rows[-1][0] + 50)
    return d


def _good_session(td: str) -> Path:
    sid = "smoke-stub_ptt-20270101-000000"
    rows = [
        (0, "session_start", {"session_id": sid, "mode": "ptt", "policy": "rule-fsm-v0.1",
                              "vad": "stub", "asr": "stub", "llm": "stub", "tts_mode": "browser"}),
        (100, "vad", {"kind": "speech_start", "event_t_ms": 80, "detect_t_ms": 100, "prob": 0.9, "energy": 0.2}),
        (500, "vad", {"kind": "speech_end", "event_t_ms": 400, "detect_t_ms": 500, "prob": 0.0, "energy": 0.0}),
        (520, "client_event", {"event": "audio_end", "source": "ptt_up"}),
        (540, "asr_committed", {"text": "hi", "event_t_ms": 400, "words": [{"text": "hi", "start_ms": 300, "end_ms": 400}],
                                 "n_words": 1, "language": "stub"}),
        (600, "decision", {"decision_id": "d1", "action": "speak", "state_before": "ready_to_speak",
                           "state_next": "speaking", "confidence": 0.9, "fallback_used": False}),
        (600, "agent_turn_start", {"turn_id": "s#t1", "kind": "llm"}),
        (650, "llm_token", {"turn_id": "s#t1", "token": "hi"}),
        (660, "tts_text", {"turn_id": "s#t1", "text": "hi"}),
        (660, "tts_request", {"turn_id": "s#t1", "text": "hi"}),
        (700, "tts_chunk", {"turn_id": "s#t1", "n_bytes": 1280, "n_chunks": 1}),
        (760, "tts_done", {"turn_id": "s#t1", "text": "hi", "n_chunks": 1, "n_bytes": 1280}),
        (720, "playback_event", {"event": "started", "turn_id": "s#t1", "text": "hi"}),
        (800, "playback_event", {"event": "ended", "turn_id": "s#t1", "text": "hi", "position_ms": 80}),
        (850, "agent_turn_end", {"turn_id": "s#t1", "status": "completed"}),
    ]
    # 排序保证 t_ms 非递减；600 的两条保持稳定顺序
    rows.sort(key=lambda x: x[0])
    return _write_session(td, sid, rows)


def _barge_session(td: str) -> Path:
    sid = "smoke-duplex_cancel-20270101-000000"
    rows = [
        (0, "session_start", {"session_id": sid, "mode": "duplex", "policy": "sft", "vad": "stub",
                              "asr": "stub", "llm": "stub", "tts_mode": "browser"}),
        (100, "vad", {"kind": "speech_start", "event_t_ms": 80, "detect_t_ms": 100, "prob": 0.9, "energy": 0.2}),
        (200, "decision", {"decision_id": "d2", "action": "hold", "state_before": "speaking",
                           "state_next": "interrupted", "confidence": 0.5,
                           "fallback_used": True, "fallback_reason": "sustained_user_speech"}),
        (200, "bargein", {"reason": "bargein", "source": "policy", "turn_id": "s#t1", "user_speaking": True}),
        (230, "playback_event", {"event": "stopped", "turn_id": "s#t1", "text": "hi"}),
        (240, "agent_turn_end", {"turn_id": "s#t1", "status": "cancelled"}),
    ]
    return _write_session(td, sid, rows)


class TestP7Latency(unittest.TestCase):
    def test_scenario_of(self):
        self.assertEqual(scenario_of("smoke-stub_ptt-20270101-201109"), "smoke-stub_ptt")
        self.assertEqual(scenario_of("p7-20270101-210659-471ec1"), "p7")

    def test_turn_latency_breakdown(self):
        with tempfile.TemporaryDirectory() as td:
            res = analyze_session(_good_session(td))
            self.assertTrue(res["timeline_verified"])
            self.assertEqual(res["n_turns"], 1)
            m = res["metrics"]
            self.assertEqual(m["asr_commit_after_speech_end_detect_ms"], [40.0])
            self.assertEqual(m["asr_commit_after_speech_end_event_ms"], [140.0])
            self.assertEqual(m["speech_end_to_speak_decision_event_ms"], [200.0])
            self.assertEqual(m["speech_end_to_speak_decision_detect_ms"], [100.0])
            self.assertEqual(m["decision_to_turn_start_ms"], [0.0])
            self.assertEqual(m["ttft_ms"], [50.0])
            self.assertEqual(m["first_tts_text_ms"], [60.0])
            self.assertEqual(m["first_tts_chunk_ms"], [100.0])
            self.assertEqual(m["tts_total_ms"], [100.0])
            self.assertEqual(m["playback_started_ms"], [120.0])
            self.assertEqual(m["first_audio_after_speech_end_event_ms"], [320.0])
            # 墙钟口径：detect_t(500) → 首音频(720)；PTT 释放 audio_end(520) → 首音频(720)
            self.assertEqual(m["speech_end_detect_to_first_audio_ms"], [220.0])
            self.assertEqual(m["ptt_release_to_first_audio_ms"], [200.0])
            self.assertEqual(m["turn_duration_ms"], [250.0])

    def test_bargein_latency_only_for_user_speaking(self):
        with tempfile.TemporaryDirectory() as td:
            res = analyze_session(_barge_session(td))
            m = res["metrics"]
            self.assertEqual(res["n_bargein"], 1)
            self.assertEqual(res["n_guard_yields"], 1)
            self.assertEqual(m["bargein_after_speech_start_event_ms"], [120.0])
            self.assertEqual(m["bargein_after_speech_start_detect_ms"], [100.0])
            self.assertEqual(m["playback_stop_after_speech_start_detect_ms"], [130.0])

    def test_client_stop_has_no_speech_bargein_latency(self):
        with tempfile.TemporaryDirectory() as td:
            sid = "smoke-duplex_cancel-20270101-000001"
            d = _write_session(td, sid, [
                (0, "session_start", {"session_id": sid, "mode": "duplex", "policy": "sft",
                                      "vad": "stub", "asr": "stub", "llm": "stub", "tts_mode": "browser"}),
                (100, "vad", {"kind": "speech_start", "event_t_ms": 80, "detect_t_ms": 100}),
                (300, "bargein", {"reason": "client_stop", "source": "client", "turn_id": "s#t1",
                                  "user_speaking": False}),
                (310, "playback_event", {"event": "stopped", "turn_id": "s#t1"}),
            ])
            res = analyze_session(d)
            self.assertEqual(res["n_bargein"], 1)
            self.assertEqual(res["bargein_sources"], {"client": 1})
            self.assertNotIn("bargein_after_speech_start_detect_ms", res["metrics"])

    def test_aggregate_percentiles(self):
        with tempfile.TemporaryDirectory() as td:
            a = analyze_session(_good_session(td))
            b = analyze_session(_barge_session(td))
            agg = aggregate([a, b])
            self.assertEqual(agg["n_sessions"], 2)
            self.assertEqual(agg["metrics"]["ttft_ms"]["n"], 1)
            self.assertEqual(agg["metrics"]["ttft_ms"]["p50"], 50.0)
            self.assertEqual(agg["totals"]["turns"], 1)
            self.assertEqual(agg["totals"]["bargein"], 1)
            self.assertEqual(agg["totals"]["guard_yields"], 1)

    def test_warm_ttft_after_first_turn(self):
        with tempfile.TemporaryDirectory() as td:
            sid = "smoke-llm_local-20270101-000002"
            rows = [
                (0, "session_start", {"session_id": sid, "mode": "ptt", "policy": "rule-fsm-v0.1",
                                      "vad": "stub", "asr": "stub", "llm": "transformers-tiny", "tts_mode": "browser"}),
                (100, "decision", {"decision_id": "d1", "action": "speak", "state_before": "ready_to_speak",
                                   "state_next": "speaking"}),
                (100, "agent_turn_start", {"turn_id": "s#t1"}),
                (150, "llm_token", {"turn_id": "s#t1", "token": "a"}),
                (200, "agent_turn_end", {"turn_id": "s#t1", "status": "completed"}),
                (300, "decision", {"decision_id": "d2", "action": "speak", "state_before": "ready_to_speak",
                                   "state_next": "speaking"}),
                (300, "agent_turn_start", {"turn_id": "s#t2"}),
                (350, "llm_token", {"turn_id": "s#t2", "token": "b"}),
                (400, "agent_turn_end", {"turn_id": "s#t2", "status": "completed"}),
            ]
            res = analyze_session(_write_session(td, sid, rows))
            self.assertEqual(res["metrics"]["ttft_ms"], [50.0, 50.0])
            self.assertEqual(res["metrics"]["ttft_ms_first_turn_ms"], [50.0])
            self.assertEqual(res["metrics"]["ttft_ms_after_first_turn_ms"], [50.0])
            self.assertEqual(res["n_turns"], 2)


if __name__ == "__main__":
    unittest.main()
