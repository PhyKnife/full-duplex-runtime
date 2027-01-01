import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.run_p7_semantic_eval import (  # noqa: E402
    PROMPTS_DEFAULT,
    ab_swap,
    compute_stats,
    load_prompts,
    main,
    winner_label,
)


class TestP7SemanticEval(unittest.TestCase):
    def test_prompts_file(self):
        prompts = load_prompts(PROMPTS_DEFAULT)
        self.assertGreaterEqual(len(prompts), 20)
        ids = [p["prompt_id"] for p in prompts]
        self.assertEqual(len(ids), len(set(ids)))
        langs = {p.get("language") for p in prompts}
        self.assertIn("zh", langs)
        self.assertIn("en", langs)
        for p in prompts:
            self.assertTrue(p["messages"])
            self.assertIn("user", [m["role"] for m in p["messages"]])

    def test_ab_swap_deterministic(self):
        a = [ab_swap(42, "p%d" % i) for i in range(20)]
        b = [ab_swap(42, "p%d" % i) for i in range(20)]
        self.assertEqual(a, b)

    def test_winner_label(self):
        self.assertEqual(winner_label("A", False, "left", "right"), "left")
        self.assertEqual(winner_label("A", True, "left", "right"), "right")
        self.assertEqual(winner_label("B", False, "left", "right"), "right")
        self.assertEqual(winner_label("B", True, "left", "right"), "left")
        self.assertEqual(winner_label("Tie", False, "left", "right"), "tie")
        self.assertEqual(winner_label(None, False, "left", "right"), "unknown")

    def test_compute_stats(self):
        s = compute_stats(["lora", "lora", "base", "tie", "unknown"], "lora", "base")
        self.assertEqual(s["wins"], 2)
        self.assertEqual(s["losses"], 1)
        self.assertEqual(s["ties"], 1)
        self.assertEqual(s["unknown"], 1)
        self.assertEqual(s["decided"], 3)
        self.assertAlmostEqual(s["win_rate_excl_ties"], 2 / 3)
        self.assertGreater(s["ci95"], 0.0)

    def test_dry_run(self):
        rc = main(["--dry-run", "--limit", "3"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
