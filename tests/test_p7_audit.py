import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.audio_session import audit_timeline, run_audit  # noqa: E402
from runtime.audio.online_ir import ONLINE_LATENCY_BUDGET, build_semantic_state, semantic_state_hash  # noqa: E402
from runtime.audio.timeline import TimelineRecorder  # noqa: E402


def _decision(t: int, *, policy="rule-fsm-v0.1", action="speak", state_before="ready_to_speak",
              state_next="speaking", reason=None):
    ss = build_semantic_state(
        user_speaking=False, user_speech_ms=0, silence_ms=100, turn_index=1,
        last_user_text="hello", last_agent_text="",
    )
    d = {
        "decision_id": "d%d" % t,
        "state_before": state_before,
        "state_next": state_next,
        "action": action,
        "confidence": 0.9,
        "latency_budget": dict(ONLINE_LATENCY_BUDGET),
        "policy": policy,
        "policy_used": policy,
        "fallback_used": bool(reason),
        "fallback_reason": reason,
        "ir_version": "0.1",
        "audio_ts_ms": t,
        "semantic_state_hash": semantic_state_hash(ss),
        "semantic_state": ss,
    }
    return d


def _rows_good(td: str, sid="smoke-stub_ptt-20270101-000000", aec_ok=False, bargein_allowed=False):
    rows = [
        (0, "session_start", {"session_id": sid, "mode": "ptt", "policy": "rule-fsm-v0.1",
                              "vad": "stub", "asr": "stub", "llm": "stub", "tts_mode": "browser",
                              "ir_version": "0.1", "aec_ok": aec_ok, "aec_check": False,
                              "bargein_allowed": bargein_allowed}),
        (40, "frame", {"n_bytes": 1280, "ms": 40}),
        (100, "vad", {"kind": "speech_start", "event_t_ms": 80, "detect_t_ms": 100, "prob": 0.9, "energy": 0.2}),
        (500, "vad", {"kind": "speech_end", "event_t_ms": 400, "detect_t_ms": 500, "prob": 0.0, "energy": 0.0}),
        (540, "asr_committed", {"text": "hello", "event_t_ms": 400,
                                "words": [{"text": "hello", "start_ms": 300, "end_ms": 400}],
                                "n_words": 1, "language": "stub"}),
        (600, "decision", _decision(600)),
        (600, "agent_turn_start", {"turn_id": "s#t1", "kind": "llm"}),
        (650, "llm_token", {"turn_id": "s#t1", "token": "hi"}),
        (660, "tts_text", {"turn_id": "s#t1", "text": "hi"}),
        (700, "playback_event", {"event": "started", "turn_id": "s#t1", "text": "hi"}),
        (800, "playback_event", {"event": "ended", "turn_id": "s#t1", "text": "hi"}),
        (850, "agent_turn_end", {"turn_id": "s#t1", "status": "completed"}),
    ]
    return sorted(rows, key=lambda x: x[0])


def _write(td: str, sid: str, rows):
    d = Path(td) / sid
    rec = TimelineRecorder(d, sid)
    for t, typ, fields in rows:
        rec.record(typ, t, **fields)
    rec.finalize(rows[-1][0] + 50)
    return d


class TestP7Audit(unittest.TestCase):
    def test_good_session_passes(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write(td, "smoke-stub_ptt-20270101-000000", _rows_good(td))
            res = audit_timeline(d)
            self.assertTrue(res["ok"], res["errors"])
            self.assertTrue(res["timeline_verified"])
            self.assertEqual(res["n_turns"], 1)
            self.assertEqual(res["n_decisions"], 1)

    def test_semantic_hash_tamper_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _rows_good(td)
            for row in rows:
                if row[1] == "decision":
                    row[2]["semantic_state_hash"] = "0" * 64
            d = _write(td, "smoke-stub_ptt-20270101-000001", rows)
            res = audit_timeline(d)
            self.assertFalse(res["ok"])
            self.assertTrue(any("semantic_state_hash" in e for e in res["errors"]))

    def test_missing_turn_end_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [r for r in _rows_good(td) if not (r[1] == "agent_turn_end")]
            d = _write(td, "smoke-stub_ptt-20270101-000002", rows)
            res = audit_timeline(d)
            self.assertFalse(res["ok"])
            self.assertTrue(any("缺 agent_turn_end" in e for e in res["errors"]))

    def test_cancelled_turn_needs_cancel_records(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _rows_good(td)
            for i, (t, typ, fields) in enumerate(rows):
                if typ == "agent_turn_end":
                    fields = dict(fields)
                    fields["status"] = "cancelled"
                    rows[i] = (t, typ, fields)
            d = _write(td, "smoke-duplex_cancel-20270101-000003", rows)
            res = audit_timeline(d)
            self.assertFalse(res["ok"])
            self.assertTrue(any("cancelled 但缺" in e for e in res["errors"]))

    def test_policy_bargein_without_aec_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _rows_good(td)
            rows += [
                (860, "bargein", {"reason": "bargein", "source": "policy", "turn_id": "s#t1",
                                  "user_speaking": True}),
                (870, "agent_turn_end", {"turn_id": "s#t1", "status": "cancelled"}),
            ]
            rows.sort(key=lambda x: x[0])
            d = _write(td, "smoke-duplex_cancel-20270101-000004", rows)
            res = audit_timeline(d)
            self.assertFalse(res["ok"])
            self.assertTrue(any("policy bargein" in e for e in res["errors"]))

    def test_aec_without_result_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = _rows_good(td)
            rows.append((860, "aec_probe_start", {"duration_ms": 400, "freq": 440.0,
                                                 "amp": 0.25, "reference_bytes": 12800}))
            rows.sort(key=lambda x: x[0])
            d = _write(td, "smoke-aec_check-20270101-000005", rows)
            res = audit_timeline(d)
            self.assertFalse(res["ok"])
            self.assertTrue(any("aec_result" in e for e in res["errors"]))

    def test_log_hash_tamper_fails(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write(td, "smoke-stub_ptt-20270101-000006", _rows_good(td))
            p = d / "timeline.jsonl"
            lines = p.read_text(encoding="utf-8").splitlines()
            rec = json.loads(lines[2])
            rec["prob"] = 0.01
            lines[2] = json.dumps(rec, ensure_ascii=False)
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = audit_timeline(d)
            self.assertFalse(res["ok"])
            self.assertTrue(any("完整性" in e for e in res["errors"]))

    def test_run_audit_selection(self):
        with tempfile.TemporaryDirectory() as td:
            _write(td, "smoke-stub_ptt-20270101-000007", _rows_good(td))
            metrics = run_audit(td, include="smoke-*", latest_per_scenario=True)
            self.assertEqual(metrics["n_sessions"], 1)
            self.assertTrue(metrics["all_pass"])


if __name__ == "__main__":
    unittest.main()
