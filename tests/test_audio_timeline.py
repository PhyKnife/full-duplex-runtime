import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from replay.audio_render import render_timeline  # noqa: E402
from runtime.audio.online_ir import (  # noqa: E402
    ONLINE_LATENCY_BUDGET,
    build_semantic_state,
    is_backchannel_text,
    online_decision_field_errors,
    semantic_state_hash,
)
from runtime.audio.timeline import (  # noqa: E402
    TimelineRecorder,
    canonical_hash,
    load_timeline,
    verify_timeline,
)
from tools.align_audio_timeline import check_timeline, overall  # noqa: E402


def make_decision(decision_id: str, t_ms: int, *, action: str = "speak",
                  state_before: str = "ready_to_speak", state_next: str = "speaking",
                  detect_t_ms: int | None = 640) -> dict:
    semantic = build_semantic_state(
        user_speaking=False, user_speech_ms=0, silence_ms=60, turn_index=1,
        last_user_text="你好，请介绍一下你自己。",
    )
    return {
        "decision_id": decision_id,
        "state_before": state_before,
        "state_next": state_next,
        "action": action,
        "confidence": 0.9,
        "latency_budget": dict(ONLINE_LATENCY_BUDGET),
        "policy": "rule-fsm-v0.1",
        "policy_used": "rule-fsm-v0.1",
        "policy_action": action,
        "fallback_used": False,
        "fallback_reason": None,
        "suppressed_action": None,
        "ir_version": "0.1",
        "audio_ts_ms": t_ms,
        "semantic_state_hash": semantic_state_hash(semantic),
        "semantic_state": semantic,
        "audio_event_type": "asr_committed" if detect_t_ms is not None else None,
        "audio_event_t_ms": 400 if detect_t_ms is not None else None,
        "audio_event_detect_t_ms": detect_t_ms,
    }


def build_good_timeline() -> list[dict]:
    rec = TimelineRecorder(None, "sess-test", write=False)
    rec.record("session_start", 0, session_id="sess-test", mode="ptt", policy="rule-fsm-v0.1",
               vad="stub", asr="stub", llm="stub", tts_mode="browser", aec_ok=False,
               bargein_allowed=False)
    rec.record("frame", 40, n_bytes=1280, ms=40)
    rec.record("vad", 160, kind="speech_start", event_t_ms=0, detect_t_ms=160, prob=0.95, energy=0.2)
    rec.record("vad", 640, kind="speech_end", event_t_ms=400, detect_t_ms=640, prob=0.05, energy=0.0)
    rec.record("asr_committed", 640, text="你好，请介绍一下你自己。",
               event_t_ms=400,
               words=[{"text": "你", "start_ms": 0, "end_ms": 400}], n_words=1, language="stub")
    rec.record("decision", 700, **make_decision("sess-test-d00001", 700))
    rec.record("tts_text", 720, turn_id="sess-test#t1", text="好的。")
    rec.record("playback_event", 760, event="started", text="好的。", client_t_ms=20,
               turn_id="sess-test#t1", position_ms=None)
    rec.record("playback_event", 900, event="ended", text="好的。", client_t_ms=160,
               turn_id="sess-test#t1", position_ms=None)
    rec.finalize(920)
    return rec.records


def build_server_tts_timeline(*, stopped_turn: bool = True) -> list[dict]:
    """服务端 TTS 两个回合：t1 完整播放 400ms；t2 被客户端停止（agent_turn_end=stopped）。"""
    rec = TimelineRecorder(None, "sess-tts", write=False)
    rec.record("session_start", 0, session_id="sess-tts", mode="ptt", policy="rule-fsm-v0.1",
               vad="stub", asr="stub", llm="stub", tts_mode="piper", aec_ok=False,
               bargein_allowed=False)
    rec.record("tts_text", 100, turn_id="sess-tts#t1", text="Hello.")
    rec.record("tts_chunk", 110, turn_id="sess-tts#t1", n_bytes=12800, n_chunks=10)
    rec.record("playback_event", 120, event="started", turn_id="sess-tts#t1", position_ms=None)
    rec.record("playback_event", 520, event="ended", turn_id="sess-tts#t1", position_ms=400)
    rec.record("agent_turn_end", 530, turn_id="sess-tts#t1", status="completed")
    if stopped_turn:
        rec.record("tts_text", 600, turn_id="sess-tts#t2", text="World.")
        rec.record("tts_chunk", 610, turn_id="sess-tts#t2", n_bytes=12800, n_chunks=10)
        rec.record("playback_event", 620, event="started", turn_id="sess-tts#t2", position_ms=None)
        rec.record("playback_event", 720, event="stopped", turn_id="sess-tts#t2", position_ms=200)
        rec.record("agent_turn_end", 730, turn_id="sess-tts#t2", status="stopped")
    rec.finalize(800)
    return rec.records


class TestTimelineRecorder(unittest.TestCase):
    def test_write_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            rec = TimelineRecorder(td, "s1")
            rec.record("session_start", 0, session_id="s1")
            rec.record("vad", 40, kind="speech_start", event_t_ms=0, detect_t_ms=40, prob=0.9, energy=0.2)
            summary = rec.finalize(80)
            self.assertIn("log_hash", summary)
            path = Path(td) / "timeline.jsonl"
            self.assertTrue(path.exists())
            records = load_timeline(path)
            self.assertEqual(records[-1]["type"], "session_end")
            ok, msg = verify_timeline(records)
            self.assertTrue(ok, msg)
            self.assertEqual(records[-1]["log_hash"], canonical_hash(records[:-1]))
            self.assertTrue((Path(td) / "metrics.json").exists())
            # 篡改后哈希不可复算
            bad = copy.deepcopy(records)
            bad[1]["prob"] = 0.1
            self.assertFalse(verify_timeline(bad)[0])

    def test_non_monotonic_t_ms_raises(self):
        rec = TimelineRecorder(None, "s2", write=False)
        rec.record("session_start", 100)
        with self.assertRaises(ValueError):
            rec.record("frame", 50)
        rec.finalize(120)
        with self.assertRaises(RuntimeError):
            rec.record("frame", 130)


class TestAlignChecks(unittest.TestCase):
    def test_good_timeline_passes(self):
        records = build_good_timeline()
        ok, msg = verify_timeline(records)
        self.assertTrue(ok, msg)
        checks = check_timeline(records)
        status = {c["name"]: c["status"] for c in checks}
        self.assertEqual(status["timeline_integrity"], "通过")
        self.assertEqual(status["vad_asr_end"], "通过")
        self.assertEqual(status["decision_audio_lag"], "通过")
        self.assertEqual(status["playback_order"], "通过")
        self.assertEqual(status["playback_position"], "不适用")
        self.assertNotEqual(overall(checks), "未通过")
        # strict 下不适用按失败计
        self.assertEqual(overall(checks, strict=True), "未通过")

    def test_bad_vad_asr_end_fails(self):
        records = copy.deepcopy(build_good_timeline())
        for r in records:
            if r["type"] == "asr_committed":
                r["words"][-1]["end_ms"] = 700
        checks = {c["name"]: c for c in check_timeline(records)}
        self.assertEqual(checks["vad_asr_end"]["status"], "未通过")

    def test_playback_position_skips_client_stopped_turn(self):
        records = build_server_tts_timeline(stopped_turn=True)
        checks = {c["name"]: c for c in check_timeline(records)}
        self.assertEqual(checks["playback_position"]["status"], "通过")
        self.assertEqual(checks["playback_position"]["n_turns"], 1)
        self.assertEqual(checks["playback_position"]["max_deviation_ms"], 0.0)

    def test_playback_position_not_applicable_when_all_turns_interrupted(self):
        records = build_server_tts_timeline(stopped_turn=True)
        for r in records:
            if r.get("type") == "agent_turn_end" and r.get("turn_id") == "sess-tts#t1":
                r["status"] = "stopped"
        checks = {c["name"]: c for c in check_timeline(records)}
        self.assertEqual(checks["playback_position"]["status"], "不适用")

    def test_bad_decision_lag_fails(self):
        records = copy.deepcopy(build_good_timeline())
        for r in records:
            if r["type"] == "decision":
                r["audio_event_detect_t_ms"] = 500
        checks = {c["name"]: c for c in check_timeline(records)}
        self.assertEqual(checks["decision_audio_lag"]["status"], "未通过")

    def test_missing_playback_fails(self):
        records = [r for r in build_good_timeline() if r["type"] != "playback_event"]
        # 去掉 session_end 的旧 hash，重新封口前先验证结构；直接检查播放项
        checks = {c["name"]: c for c in check_timeline(records)}
        self.assertEqual(checks["playback_order"]["status"], "未通过")

    def test_render_timeline(self):
        records = build_good_timeline()
        text = render_timeline(records)
        self.assertIn("P7 会话时间线回放", text)
        self.assertIn("asr_committed", text)
        self.assertIn("decision", text)


class TestOnlineIR(unittest.TestCase):
    def test_heuristics(self):
        from runtime.audio.online_ir import requires_response_heuristic, user_cue_heuristic

        self.assertTrue(requires_response_heuristic("明天天气怎么样？"))
        self.assertFalse(requires_response_heuristic("嗯"))
        self.assertFalse(requires_response_heuristic(""))
        self.assertEqual(user_cue_heuristic("嗯", user_speaking=True, speech_ms=300), "backchannel_cue")
        self.assertEqual(user_cue_heuristic("你好", user_speaking=True, speech_ms=5000), "long_monologue")
        self.assertEqual(user_cue_heuristic("你好", user_speaking=False, silence_ms=100), "pause")
        # 重复/拼接的附和不因中文按字符切分（token 数 >2）被误判为需要回答
        self.assertTrue(is_backchannel_text("嗯嗯"))
        self.assertTrue(is_backchannel_text("嗯嗯嗯"))
        self.assertTrue(is_backchannel_text("好的好的"))
        self.assertTrue(is_backchannel_text("嗯嗯好的"))
        self.assertTrue(is_backchannel_text("okok"))
        self.assertFalse(is_backchannel_text("你好嗯嗯"))
        self.assertFalse(is_backchannel_text("好的，那请介绍一下你自己"))

    def test_semantic_state_fields(self):
        ss = build_semantic_state(
            user_speaking=False, user_speech_ms=0, silence_ms=120, turn_index=1,
            last_user_text="请介绍一下你自己。",
        )
        for key in ("user_speaking", "user_speech_ms", "silence_ms", "requires_response", "user_cue"):
            self.assertIn(key, ss)
        self.assertTrue(ss["requires_response"])

    def test_decision_fields(self):
        d = {"t_ms": 700, **make_decision("d1", 700)}
        self.assertEqual(online_decision_field_errors(d), [])
        bad = dict(d)
        bad["gold_action"] = "speak"
        bad["confidence"] = 1.5
        errs = online_decision_field_errors(bad)
        self.assertTrue(any("gold_action" in e for e in errs))
        self.assertTrue(any("confidence" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
