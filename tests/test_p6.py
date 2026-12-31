import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.gate import overall_status, percentile, timing_head_benchmark  # noqa: E402
from audit.spotcheck import (  # noqa: E402
    audit_episode,
    decision_field_errors,
    sample_episode_ids,
    verify_log_hash,
)
from replay.engine import canonical_hash, replay_episode  # noqa: E402
from runtime.events.ir import load_jsonl  # noqa: E402
from runtime.fsm.rule_fsm import RulePolicy  # noqa: E402
from runtime.timing_head.model import TimingHead  # noqa: E402
from runtime.timing_head.policy import HeadPolicy  # noqa: E402

SEED = ROOT / "data" / "seed" / "episodes.jsonl"
WEIGHTS_SFT = ROOT / "runtime" / "timing_head" / "weights_v0.1.json"


class TestP6Audit(unittest.TestCase):
    def test_sample_episode_ids_deterministic(self):
        ids = ["e3", "e1", "e2", "e4", "e5"]
        a = sample_episode_ids(ids, 3, seed=0)
        b = sample_episode_ids(ids, 3, seed=0)
        self.assertEqual(a, b)
        self.assertEqual(a, sorted(a))
        self.assertEqual(len(a), 3)
        self.assertEqual(sample_episode_ids(ids, 0, seed=0), sorted(ids))

    def test_decision_field_errors(self):
        good = {
            "decision_id": "d1", "t_ms": 10, "state_before": "listening",
            "action": "continue_listen", "confidence": 0.9, "gold_action": "continue_listen",
            "latency_budget": {"first_token_ms": 300, "interrupt_response_ms": 200, "yield_ms": 500},
            "ir_version": "0.1", "policy": "rule-fsm-v0.1",
        }
        self.assertEqual(decision_field_errors(good), [])
        bad = dict(good)
        bad["confidence"] = 1.5
        bad["action"] = "nope"
        del bad["policy"]
        errs = decision_field_errors(bad)
        self.assertTrue(any("confidence" in e for e in errs))
        self.assertTrue(any("action" in e for e in errs))
        self.assertTrue(any("缺字段 policy" in e for e in errs))

    def test_verify_log_hash(self):
        result = {"a": 1, "b": [1, 2], "log_hash": ""}
        result["log_hash"] = canonical_hash({"a": 1, "b": [1, 2]})
        self.assertTrue(verify_log_hash(result))
        result["log_hash"] = "0" * 64
        self.assertFalse(verify_log_hash(result))

    def test_audit_episode_seed_rule_and_head(self):
        eps = load_jsonl(SEED)
        self.assertTrue(eps)
        for policy in (RulePolicy(), HeadPolicy(TimingHead.load(WEIGHTS_SFT))):
            row = audit_episode(eps[0], policy)
            self.assertTrue(row["valid_ir"], row["ir_errors"])
            self.assertTrue(row["deterministic"])
            self.assertTrue(row["hash_self_consistent"])
            self.assertEqual(row["n_field_errors"], 0, row["field_errors"])
            self.assertGreater(row["n_decisions"], 0)

    def test_audit_catches_tampered_hash(self):
        eps = load_jsonl(SEED)
        res = replay_episode(eps[0], RulePolicy())
        res["log_hash"] = "f" * 64
        self.assertFalse(verify_log_hash(res))


class TestP6Gate(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile([], 0.5), 0.0)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.95), 3.85)

    def test_overall_status(self):
        self.assertEqual(overall_status([]), "待测")
        self.assertEqual(overall_status(["通过", "通过"]), "通过")
        self.assertEqual(overall_status(["通过", "未通过"]), "未通过")
        self.assertEqual(overall_status(["通过", "待测"]), "部分通过")
        self.assertEqual(overall_status(["通过", "部分通过"]), "部分通过")

    def test_timing_head_benchmark_smoke(self):
        bench = timing_head_benchmark(SEED, WEIGHTS_SFT, max_decisions=1)
        self.assertEqual(bench["n_decisions"], 1)
        self.assertGreaterEqual(bench["latency_ms_p50"], 0.0)
        self.assertGreaterEqual(bench["latency_ms_p95"], bench["latency_ms_p50"])


if __name__ == "__main__":
    unittest.main()
