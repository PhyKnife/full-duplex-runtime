import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.run_p0_baseline import (  # noqa: E402
    accuracy_stats,
    build_gsm8k_prompt,
    build_mmlu_prompt,
    compare_scores,
    count_truncated,
    extract_final_number,
    normalize_answer,
    parse_gold_answer,
    same_number,
    sample_indices,
)


class TestP0Baseline(unittest.TestCase):
    def test_mmlu_prompt(self):
        p = build_mmlu_prompt("What is 2+2?", ["3", "4", "5", "6"])
        self.assertIn("Question: What is 2+2?", p)
        self.assertIn("A. 3", p)
        self.assertIn("D. 6", p)
        self.assertIn("Answer with the letter", p)

    def test_mmlu_answer_normalize(self):
        self.assertEqual(normalize_answer(0), 0)
        self.assertEqual(normalize_answer("C"), 2)
        self.assertEqual(normalize_answer("3"), 3)
        with self.assertRaises(ValueError):
            normalize_answer("E")
        with self.assertRaises(ValueError):
            normalize_answer(4)

    def test_gsm8k_gold_and_extract(self):
        self.assertEqual(parse_gold_answer("some reasoning\n#### 1,200"), "1200")
        self.assertEqual(extract_final_number("reasoning\n#### 42"), "42")
        self.assertEqual(extract_final_number("so the answer is 1,234."), "1234")
        self.assertIsNone(extract_final_number("no digits here"))
        self.assertTrue(same_number("42", "42"))
        self.assertTrue(same_number("42.0", "42"))
        self.assertFalse(same_number("41", "42"))
        self.assertFalse(same_number(None, "42"))

    def test_gsm8k_prompt(self):
        p = build_gsm8k_prompt("How many apples?")
        self.assertIn("How many apples?", p)
        self.assertIn("####", p)

    def test_sample_indices_reproducible(self):
        a = sample_indices(1000, 50, seed=0)
        b = sample_indices(1000, 50, seed=0)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 50)
        self.assertEqual(len(set(a)), 50)
        self.assertEqual(a, sorted(a))
        self.assertEqual(sample_indices(10, 0, seed=0), list(range(10)))
        self.assertEqual(sample_indices(10, 99, seed=0), list(range(10)))

    def test_accuracy_stats_and_ci(self):
        s = accuracy_stats([True, True, False, True])
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["correct"], 3)
        self.assertAlmostEqual(s["accuracy"], 0.75)
        self.assertGreater(s["ci95"], 0.0)
        empty = accuracy_stats([])
        self.assertEqual(empty["accuracy"], 0.0)

    def test_count_truncated_ignores_padding(self):
        rows = [[5, 6, 7], [5, 0, 0], [9, 9, 9]]
        # 第二个序列出现 eos(=0) 后为 padding，不算截断；其余两行无 eos 算截断
        self.assertEqual(count_truncated(rows, eos_token_id=0), 2)

    def test_compare_scores_gate(self):
        base = {"mmlu": {"accuracy": 0.70}, "gsm8k": {"accuracy": 0.80}}
        cur = {"mmlu": {"accuracy": 0.68}, "gsm8k": {"accuracy": 0.79}}
        c = compare_scores(cur, base)
        self.assertFalse(c["passed"])
        self.assertFalse(c["axes"]["mmlu"]["passed"])
        good = {"mmlu": {"accuracy": 0.70}, "gsm8k": {"accuracy": 0.80}}
        self.assertTrue(compare_scores(good, base)["passed"])


if __name__ == "__main__":
    unittest.main()
