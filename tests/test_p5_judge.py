import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train.p5.diagnose import build_dataset  # noqa: E402
from train.p5.judge import (  # noqa: E402
    JudgeClient,
    build_agree_messages,
    build_pair_messages,
    judge_cache_key,
    parse_agree,
    parse_winner,
)
from train.p5.prompts import select_heldout_dialogue  # noqa: E402


class TestJudgeParsing(unittest.TestCase):
    def test_parse_agree(self):
        self.assertTrue(parse_agree('{"agree": true, "reason": "same"}'))
        self.assertFalse(parse_agree('{"agree": false, "reason": "diff"}'))
        self.assertTrue(parse_agree("```json\n{\"agree\": true}\n```"))
        self.assertFalse(parse_agree("I disagree with that"))
        self.assertIsNone(parse_agree("maybe"))

    def test_parse_winner(self):
        self.assertEqual(parse_winner('{"winner": "A"}'), "A")
        self.assertEqual(parse_winner('{"winner": "b", "reason": "x"}'), "B")
        self.assertEqual(parse_winner('{"winner": "Tie"}'), "Tie")
        self.assertIsNone(parse_winner("hard to say"))

    def test_messages_and_cache_key(self):
        ag = build_agree_messages("u", "a", "b")
        self.assertIn("Assistant reply A", ag[-1]["content"])
        pa = build_pair_messages("u", "a", "b")
        self.assertIn("Response B", pa[-1]["content"])
        k1 = judge_cache_key("agree", "m", "https://x/v1/", "u", "a", "b")
        k2 = judge_cache_key("agree", "m", "https://x/v1", "u", "a", "b")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, judge_cache_key("pair", "m", "https://x/v1", "u", "a", "b"))


class TestHeldoutSelection(unittest.TestCase):
    def test_select_excludes_used(self):
        cands = [
            {"episode_id": "e1", "messages": [{"role": "user", "content": "one"}], "meta": {}},
            {"episode_id": "e2", "messages": [{"role": "user", "content": "two"}], "meta": {}},
            {"episode_id": "e3", "messages": [{"role": "user", "content": "three"}], "meta": {}},
        ]
        from train.p5.prompts import prompt_hash
        used = {prompt_hash({"domain": "dialogue", "messages": cands[0]["messages"], "gold": None})}
        chosen = select_heldout_dialogue(cands, used, 5, seed=0)
        self.assertEqual([c["episode_id"] for c in chosen], ["e2", "e3"])
        again = select_heldout_dialogue(cands, used, 1, seed=0)
        self.assertEqual(len(again), 1)


class TestDialogueAgreementOverride(unittest.TestCase):
    def test_build_dataset_uses_judge_agreement(self):
        prompts = [
            {"prompt_id": "d1", "domain": "dialogue", "messages": [{"role": "user", "content": "x"}], "gold": None},
            {"prompt_id": "d2", "domain": "dialogue", "messages": [{"role": "user", "content": "y"}], "gold": None},
        ]
        responses = {
            ("d1", "deepseek"): {"content": "hello there friend"},
            ("d1", "qwen"): {"content": "hello there friend"},
            ("d2", "deepseek"): {"content": "goodbye now"},
            ("d2", "qwen"): {"content": "goodbye now"},
        }
        dataset, diag = build_dataset(prompts, responses, dialogue_agreement={"d1": True, "d2": False})
        d = diag["dialogue"]
        self.assertEqual(d["agreement_mode"], "judge")
        self.assertAlmostEqual(d["agreement_rate"], 0.5)
        self.assertAlmostEqual(d["proxy_agreement_rate"], 1.0)
        self.assertEqual(len(dataset), 2)


class _JHandler(BaseHTTPRequestHandler):
    count = 0

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        text = body["messages"][-1]["content"]
        _JHandler.count += 1
        if "compatible" in text and "JSON object" in text:
            content = '{"agree": true, "reason": "same"}'
        else:
            content = '{"winner": "B", "reason": "better"}'
        payload = json.dumps({"choices": [{"message": {"content": content}}],
                              "usage": {"prompt_tokens": 5, "completion_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestJudgeClientCache(unittest.TestCase):
    def test_judge_client_mock_and_cache(self):
        _JHandler.count = 0
        server = HTTPServer(("127.0.0.1", 0), _JHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                client = JudgeClient("http://127.0.0.1:%d" % port, "test-key", "mock-judge",
                                     cache_path=Path(d) / "judge_cache.jsonl", retries=1)
                r1 = client.semantic_agreement("user msg", "reply one", "reply two")
                self.assertTrue(r1["agree"])
                r2 = client.pairwise_winner("user msg", "reply one", "reply two")
                self.assertEqual(r2["winner"], "B")
                before = _JHandler.count
                r3 = client.semantic_agreement("user msg", "reply one", "reply two")
                self.assertTrue(r3["agree"])
                self.assertTrue(r3.get("cached"))
                self.assertEqual(_JHandler.count, before)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
