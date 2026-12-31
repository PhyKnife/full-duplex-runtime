import unittest
from pathlib import Path

from eval.metrics import classification_metrics, interrupt_stats
from replay.cli import build_report
from replay.engine import replay_all, replay_episode
from runtime.events.ir import load_jsonl
from runtime.fsm.rule_fsm import RulePolicy

SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "episodes.jsonl"


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.eps = load_jsonl(SEED)

    def test_episode1_actions_and_states(self):
        res = replay_episode(self.eps[0], RulePolicy())
        self.assertEqual([d["action"] for d in res["decisions"]], ["continue_listen", "backchannel", "speak"])
        self.assertEqual(
            [d["state_before"] for d in res["decisions"]],
            ["listening", "listening", "ready_to_speak"],
        )

    def test_episode2_bargein_yield(self):
        res = replay_episode(self.eps[1], RulePolicy())
        self.assertEqual(
            [d["state_before"] for d in res["decisions"]],
            ["listening", "ready_to_speak", "interrupted", "listening", "ready_to_speak"],
        )
        self.assertEqual(
            [d["action"] for d in res["decisions"]],
            ["continue_listen", "speak", "hold", "continue_listen", "speak"],
        )

    def test_episode3_no_response_hold(self):
        res = replay_episode(self.eps[2], RulePolicy())
        self.assertEqual([d["action"] for d in res["decisions"]], ["hold", "hold"])
        self.assertEqual([d["state_before"] for d in res["decisions"]], ["ready_to_speak", "silence"])

    def test_episode4_rule_misses_interrupt(self):
        res = replay_episode(self.eps[3], RulePolicy())
        self.assertEqual(res["decisions"][-1]["gold_action"], "interrupt")
        self.assertEqual(res["decisions"][-1]["action"], "continue_listen")

    def test_reproducible_hash(self):
        a = replay_episode(self.eps[0], RulePolicy())
        b = replay_episode(self.eps[0], RulePolicy())
        self.assertEqual(a["log_hash"], b["log_hash"])
        self.assertEqual(a, b)

    def test_metrics_and_report(self):
        results = replay_all(self.eps, RulePolicy())
        golds = [d["gold_action"] for r in results for d in r["decisions"]]
        preds = [d["action"] for r in results for d in r["decisions"]]
        m = classification_metrics(golds, preds)
        self.assertEqual(m["n"], 13)
        self.assertAlmostEqual(m["accuracy"], 12 / 13, places=6)
        ist = interrupt_stats(golds, preds)
        self.assertEqual(ist["gold_interrupts"], 1)
        self.assertEqual(ist["false_interrupt_rate"], 0.0)
        rep = build_report(self.eps, results)
        self.assertIn("Demo 回放报告", rep)
        self.assertIn("H1", rep)


if __name__ == "__main__":
    unittest.main()
