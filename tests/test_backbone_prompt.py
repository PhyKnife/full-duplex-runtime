import unittest
from pathlib import Path

from runtime.events.ir import load_jsonl
from runtime.timing_head.backbone_prompt import (
    MAX_HISTORY_EVENTS,
    OBSERVABLE_NAMES,
    build_prompt,
    observable_features,
)

SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "episodes.jsonl"


class TestBackbonePrompt(unittest.TestCase):
    def setUp(self):
        self.eps = load_jsonl(SEED)

    def test_prompt_contains_observable_state(self):
        ep = self.eps[0]
        dp = ep["decision_points"][0]
        text = build_prompt(ep, dp)
        self.assertIn("当前状态：listening", text)
        self.assertIn("用户正在说话：是", text)
        self.assertNotIn("requires_response", text)
        self.assertNotIn("user_cue", text)

    def test_prompt_does_not_leak_future_or_kind(self):
        ep = self.eps[1]
        dp = [d for d in ep["decision_points"] if d["decision_id"] == "d3"][0]
        text = build_prompt(ep, dp)
        # 进行中的用户事件只用 partial 文本，不包含 interruption 这种标注
        self.assertNotIn("interruption", text)
        self.assertNotIn("不对，是后天", text)

    def test_observable_features_dimension(self):
        ep = self.eps[0]
        dp = ep["decision_points"][0]
        feats = observable_features(dp["state_before"], dp["semantic_state"])
        self.assertEqual(len(feats), len(OBSERVABLE_NAMES))
        self.assertEqual(len(OBSERVABLE_NAMES), 7 + 8)


if __name__ == "__main__":
    unittest.main()
