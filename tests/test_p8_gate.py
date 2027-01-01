"""P8 模拟用户门禁的纯函数单测（金标口径/阈值判定/场景检查，不启动服务端）。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.p8_sim_user import (  # noqa: E402
    compute_gates,
    compute_scenario_checks,
    gold_stats,
    server_args,
)


def decision(*, state="speaking", action="speak", user_speaking=True, user_speech_ms=0,
             partial="", last_user="", t=100):
    return {
        "type": "decision",
        "t_ms": t,
        "state_before": state,
        "action": action,
        "semantic_state": {
            "user_speaking": user_speaking,
            "user_speech_ms": user_speech_ms,
            "user_partial_text": partial,
            "last_user_text": last_user,
        },
    }


def make_summary(scenario: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "scenario": scenario,
        "session_id": scenario + "-r0",
        "valid": True,
        "error": None,
        "timeline_verified": True,
        "audit_ok": True,
        "align_status": "通过（含不适用项）",
        "counts": {},
        "n_records": 10,
        "n_turns": 1,
        "turn_status": {"completed": 1},
        "n_bargein": 0,
        "n_guard_yields": 0,
        "n_user_speech_starts": 1,
        "n_yield_decisions": 0,
        "n_llm_cancel": 0,
        "n_agent_turn_start": 1,
        "gold": {"scenario": scenario, "n_points": 1, "n_wrong": 0, "rate": 0.0},
        "metrics": {},
        "hold_to_stop_ms": [],
        "hold_after_speech_start_detect_ms": [],
        "result": {},
    }
    base.update(overrides)
    return base


class TestGoldStats(unittest.TestCase):
    def test_bargein_gold_ignores_early_and_backchannel(self):
        records = [
            decision(user_speech_ms=300, partial="等等", action="speak"),  # <600 不计金标
            decision(user_speech_ms=640, partial="等等，先停一下", action="hold", t=200),
            decision(user_speech_ms=700, partial="等等", action="speak", t=300),
            decision(user_speech_ms=800, partial="嗯嗯", action="speak", t=400),  # 附和不计
            decision(user_speaking=False, user_speech_ms=900, partial="等等", action="speak"),
            decision(state="ready_to_speak", user_speech_ms=900, partial="等等", action="speak"),
        ]
        stats = gold_stats(records, "sim_bargein")
        self.assertEqual(stats["n_points"], 2)
        self.assertEqual(stats["n_wrong"], 1)
        self.assertAlmostEqual(stats["rate"], 0.5)

    def test_backchannel_gold_counts_false_yield(self):
        records = [
            decision(user_speech_ms=320, partial="嗯嗯", action="speak", t=100),
            decision(user_speech_ms=480, partial="嗯", action="hold", t=200),
            decision(user_speech_ms=500, partial="你好", action="speak", t=300),  # 非附和不计
            decision(user_speech_ms=600, partial="", last_user="好的", action="hold", t=400),
        ]
        stats = gold_stats(records, "sim_backchannel")
        self.assertEqual(stats["n_points"], 3)
        self.assertEqual(stats["n_wrong"], 2)
        self.assertAlmostEqual(stats["rate"], 2 / 3)

    def test_no_points_rate_none(self):
        stats = gold_stats([], "sim_bargein")
        self.assertEqual(stats["n_points"], 0)
        self.assertIsNone(stats["rate"])


class TestGates(unittest.TestCase):
    def _sessions(self) -> list[dict[str, Any]]:
        return [
            make_summary(
                "sim_latency",
                metrics={
                    "ttft_ms": [80.0, 120.0],
                    "first_audio_after_speech_end_event_ms": [500.0, 700.0],
                },
            ),
            make_summary(
                "sim_bargein",
                n_bargein=1,
                n_yield_decisions=1,
                n_llm_cancel=1,
                turn_status={"cancelled": 1},
                hold_to_stop_ms=[5.0, 10.0],
                hold_after_speech_start_detect_ms=[640.0, 700.0],
                gold={"scenario": "sim_bargein", "n_points": 2, "n_wrong": 0, "rate": 0.0},
                result={"aec": {"ok": True}, "playback_stopped": True},
            ),
            make_summary(
                "sim_backchannel",
                gold={"scenario": "sim_backchannel", "n_points": 4, "n_wrong": 0, "rate": 0.0},
                result={"aec": {"ok": True}},
            ),
        ]

    def test_all_gates_pass(self):
        gates = compute_gates(self._sessions())
        by_id = {g["gate_id"]: g for g in gates}
        self.assertTrue(all(g["status"] == "通过" for g in gates), gates)
        self.assertLessEqual(by_id["ttft_p95_ms"]["value"], 120.0)
        self.assertGreaterEqual(by_id["ttft_p95_ms"]["value"], 80.0)
        self.assertLessEqual(by_id["bargein_response_p95_ms"]["value"], 10.0)
        self.assertLessEqual(by_id["yield_decision_latency_p95_ms"]["value"], 700.0)
        self.assertEqual(by_id["interrupt_rate"]["n"], 2)
        self.assertEqual(by_id["bargein_false_yield_rate"]["n"], 4)

    def test_gate_fails_when_threshold_exceeded(self):
        sessions = self._sessions()
        sessions[0]["metrics"]["ttft_ms"] = [500.0]
        sessions[1]["hold_to_stop_ms"] = [250.0]
        sessions[1]["hold_after_speech_start_detect_ms"] = [1200.0]
        sessions[1]["gold"] = {"scenario": "sim_bargein", "n_points": 2, "n_wrong": 1, "rate": 0.5}
        sessions[2]["gold"] = {"scenario": "sim_backchannel", "n_points": 2, "n_wrong": 2, "rate": 1.0}
        by_id = {g["gate_id"]: g for g in compute_gates(sessions)}
        for gid in (
            "ttft_p95_ms", "bargein_response_p95_ms", "yield_decision_latency_p95_ms",
            "interrupt_rate", "bargein_false_yield_rate",
        ):
            self.assertEqual(by_id[gid]["status"], "未通过", gid)

    def test_missing_values_fail(self):
        sessions = [make_summary("sim_latency"), make_summary("sim_bargein"),
                    make_summary("sim_backchannel", gold={"scenario": "sim_backchannel",
                                                          "n_points": 0, "n_wrong": 0, "rate": None})]
        sessions[1]["gold"] = {"scenario": "sim_bargein", "n_points": 0, "n_wrong": 0, "rate": None}
        gates = compute_gates(sessions)
        self.assertTrue(all(g["status"] == "未通过" for g in gates), gates)


class TestScenarioChecks(unittest.TestCase):
    def test_all_checks_pass(self):
        sessions = [
            make_summary("sim_latency", turn_status={"completed": 3}, n_agent_turn_start=3,
                         gold={"scenario": "sim_latency", "n_points": 0, "n_wrong": 0, "rate": None}),
            make_summary("sim_bargein", turn_status={"cancelled": 1}, n_bargein=1,
                         n_yield_decisions=1, n_llm_cancel=1, n_agent_turn_start=1,
                         gold={"scenario": "sim_bargein", "n_points": 1, "n_wrong": 0, "rate": 0.0},
                         result={"aec": {"ok": True}, "playback_stopped": True}),
            make_summary("sim_backchannel", turn_status={"completed": 1}, n_bargein=0,
                         gold={"scenario": "sim_backchannel", "n_points": 2, "n_wrong": 0, "rate": 0.0},
                         result={"aec": {"ok": True}}),
        ]
        checks = compute_scenario_checks(sessions, runs=1, turns=3)
        self.assertTrue(all(c["ok"] for c in checks), checks)

    def test_bargein_missing_events_fails(self):
        sessions = [
            make_summary("sim_latency", turn_status={"completed": 1}, n_agent_turn_start=1,
                         gold={"scenario": "sim_latency", "n_points": 0, "n_wrong": 0, "rate": None}),
            make_summary("sim_bargein", turn_status={"completed": 1}, n_bargein=0,
                         n_yield_decisions=0, n_llm_cancel=0, n_agent_turn_start=2,
                         gold={"scenario": "sim_bargein", "n_points": 0, "n_wrong": 0, "rate": None},
                         result={"aec": {"ok": False}, "playback_stopped": False}),
            make_summary("sim_backchannel", turn_status={"cancelled": 1}, n_bargein=1,
                         gold={"scenario": "sim_backchannel", "n_points": 0, "n_wrong": 0, "rate": None},
                         result={"aec": {"ok": True}}),
        ]
        checks = {c["scenario"]: c for c in compute_scenario_checks(sessions, runs=1, turns=1)}
        self.assertTrue(checks["sim_latency"]["ok"])
        barge = checks["sim_bargein"]
        self.assertFalse(barge["ok"])
        failed = {c["name"] for c in barge["checks"] if not c["ok"]}
        self.assertIn("bargein_recorded", failed)
        self.assertIn("no_duplicate_turn_start", failed)
        self.assertIn("aec_passed", failed)
        self.assertFalse(checks["sim_backchannel"]["ok"])


class TestLlmServerArgs(unittest.TestCase):
    @staticmethod
    def _args(**overrides: Any) -> SimpleNamespace:
        base = {
            "llm": "stub",
            "llm_model": "",
            "llm_device": "cuda",
            "llm_dtype": "bfloat16",
            "llm_adapter": "",
            "llm_max_new_tokens": 128,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_stub_args_keep_fixed_reply(self):
        cmd = server_args("sim_bargein", 8000, Path("/tmp/s"), self._args())
        self.assertEqual(cmd[cmd.index("--llm") + 1], "stub")
        self.assertIn("--llm-reply", cmd)
        phrases = cmd[cmd.index("--stub-asr-phrases") + 1]
        self.assertTrue(phrases.startswith("你好，请介绍一下你自己。|"))

    def test_transformers_args_use_model_and_long_prompt(self):
        args = self._args(llm="transformers", llm_model="/models/Qwen3-4B",
                          llm_adapter="/tmp/lora.pt", llm_max_new_tokens=160)
        cmd = server_args("sim_bargein", 8000, Path("/tmp/s"), args)
        self.assertEqual(cmd[cmd.index("--llm") + 1], "transformers")
        self.assertEqual(cmd[cmd.index("--llm-model") + 1], "/models/Qwen3-4B")
        self.assertEqual(cmd[cmd.index("--llm-device") + 1], "cuda")
        self.assertEqual(cmd[cmd.index("--llm-dtype") + 1], "bfloat16")
        self.assertEqual(cmd[cmd.index("--llm-adapter") + 1], "/tmp/lora.pt")
        self.assertEqual(cmd[cmd.index("--llm-max-new-tokens") + 1], "160")
        self.assertNotIn("--llm-reply", cmd)
        phrases = cmd[cmd.index("--stub-asr-phrases") + 1]
        self.assertIn("请详细介绍一下杭州", phrases)
        self.assertTrue(phrases.endswith("|等等，先停一下，我需要补充一下。"))
        self.assertEqual(cmd[cmd.index("--mode") + 1], "duplex")

    def test_transformers_backchannel_and_latency_modes(self):
        args = self._args(llm="transformers", llm_model="/models/Qwen3-4B")
        back = server_args("sim_backchannel", 8000, Path("/tmp/s"), args)
        phrases = back[back.index("--stub-asr-phrases") + 1]
        self.assertTrue(phrases.endswith("|嗯嗯"))
        self.assertIn("--aec-check", back)
        lat = server_args("sim_latency", 8000, Path("/tmp/s"), args)
        self.assertEqual(lat[lat.index("--mode") + 1], "ptt")
        self.assertIn("--stub-asr-phrase", lat)
        self.assertNotIn("--llm-reply", lat)


if __name__ == "__main__":
    unittest.main()
