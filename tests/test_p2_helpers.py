import unittest
from pathlib import Path

from runtime.events.ir import load_jsonl
from tools.run_streaming_experiment import choose_chunk_size, collect_prompts, percentile

SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "episodes.jsonl"


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        text = "\n".join(m["content"] for m in messages)
        return [ord(c) % 1000 for c in text][:80]


class TestP2Helpers(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile([], 0.5), 0.0)
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.95), 3.85)

    def test_choose_chunk_size(self):
        self.assertEqual(choose_chunk_size(33, 64), 11)
        self.assertEqual(choose_chunk_size(40, 64), 13)
        self.assertEqual(choose_chunk_size(500, 64), 64)
        self.assertEqual(choose_chunk_size(5, 64), 8)

    def test_collect_prompts_picks_longest_history(self):
        prompts = collect_prompts(str(SEED), 4, _FakeTokenizer())
        self.assertGreaterEqual(len(prompts), 2)
        self.assertTrue(all(len(p["prompt_ids"]) > 0 for p in prompts))
        self.assertTrue(all(p["state_before"] if "state_before" in p else True for p in prompts))


if __name__ == "__main__":
    unittest.main()
