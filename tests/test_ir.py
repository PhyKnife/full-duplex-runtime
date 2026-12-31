import json
import unittest
from pathlib import Path

from runtime.events.ir import IRError, episode_hash, load_jsonl, user_speech_intervals, validate_episode

SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "episodes.jsonl"


class TestIR(unittest.TestCase):
    def test_seed_valid(self):
        eps = load_jsonl(SEED)
        self.assertEqual(len(eps), 4)
        for ep in eps:
            self.assertEqual(validate_episode(ep), [])

    def test_missing_events(self):
        eps = load_jsonl(SEED)
        bad = json.loads(json.dumps(eps[0]))
        bad["events"] = []
        self.assertTrue(validate_episode(bad))

    def test_bad_time_order(self):
        eps = load_jsonl(SEED)
        bad = json.loads(json.dumps(eps[0]))
        bad["events"][0]["t_end_ms"] = 0
        self.assertTrue(validate_episode(bad))

    def test_bad_action(self):
        eps = load_jsonl(SEED)
        bad = json.loads(json.dumps(eps[0]))
        bad["decision_points"][0]["gold_action"] = "yield"
        self.assertTrue(validate_episode(bad))

    def test_hash_stable(self):
        eps = load_jsonl(SEED)
        reordered = json.loads(json.dumps(eps[0], sort_keys=True))
        self.assertEqual(episode_hash(eps[0]), episode_hash(reordered))

    def test_user_intervals(self):
        eps = load_jsonl(SEED)
        self.assertEqual(user_speech_intervals(eps[1]), [(0, 1200), (2500, 3600)])

    def test_load_bad_json(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fh:
            fh.write("{not json}\n")
            name = fh.name
        with self.assertRaises(IRError):
            load_jsonl(name)
        Path(name).unlink()


if __name__ == "__main__":
    unittest.main()
