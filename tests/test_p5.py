import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train.p5.diagnose import (  # noqa: E402
    agreement,
    build_dataset,
    extract_letter,
    similarity,
    teacher_correct,
)
from train.p5.prompts import (  # noqa: E402
    build_dialogue_messages,
    build_knowledge_messages,
    build_math_messages,
)
from train.p5.teacher_api import (  # noqa: E402
    build_payload,
    call_teacher,
    chat_endpoint,
    record_matches_provider,
)


class TestP5Prompts(unittest.TestCase):
    def test_build_dialogue_messages(self):
        ep = {
            "episode_id": "ep-1",
            "events": [
                {"event_id": "e1", "actor": "user", "kind": "speech", "t_start_ms": 0, "text": "Hi"},
                {"event_id": "e2", "actor": "agent", "kind": "speech", "t_start_ms": 100, "text": "Hello!"},
                {"event_id": "e3", "actor": "user", "kind": "speech", "t_start_ms": 200, "text": "How are you?"},
                {"event_id": "e4", "actor": "user", "kind": "speech", "t_start_ms": 300, "text": "no text"},
            ],
        }
        built = build_dialogue_messages(ep)
        self.assertIsNotNone(built)
        messages, meta = built
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1], {"role": "user", "content": "no text"})
        roles = [m["role"] for m in messages]
        self.assertEqual(roles.count("user"), 3)
        self.assertEqual(roles.count("assistant"), 1)
        self.assertEqual(meta["episode_id"], "ep-1")

    def test_build_dialogue_no_user(self):
        ep = {"episode_id": "ep-2", "events": [
            {"event_id": "e1", "actor": "agent", "kind": "speech", "t_start_ms": 0, "text": "hi"}]}
        self.assertIsNone(build_dialogue_messages(ep))

    def test_build_knowledge_messages(self):
        row = {"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": 1, "subject": "math"}
        messages, gold, meta = build_knowledge_messages(row)
        self.assertEqual(gold, "B")
        self.assertIn("B. 4", messages[1]["content"])
        self.assertEqual(meta["source"], "mmlu_validation")

    def test_build_math_messages(self):
        row = {"question": "How many?", "answer": "steps\n#### 42"}
        messages, gold, meta = build_math_messages(row)
        self.assertEqual(gold, "42")
        self.assertIn("####", messages[1]["content"])
        self.assertEqual(meta["source"], "gsm8k_train")


class TestP5Diagnose(unittest.TestCase):
    def test_similarity_and_agreement(self):
        self.assertAlmostEqual(similarity("hello world", "hello world"), 1.0)
        self.assertLess(similarity("hello world", "completely different"), 0.5)
        self.assertTrue(agreement("knowledge", "Answer: B. because ...", "B is correct"))
        self.assertFalse(agreement("knowledge", "Answer: A", "Answer: C"))
        self.assertTrue(agreement("math", "work... #### 42", "#### 42"))
        self.assertFalse(agreement("math", "#### 41", "#### 42"))
        self.assertTrue(agreement("dialogue", "I like apples", "I like apples"))

    def test_extract_letter(self):
        self.assertEqual(extract_letter("The answer is B."), "B")
        self.assertEqual(extract_letter("**C**"), "C")
        self.assertIsNone(extract_letter("no letter here"))

    def test_teacher_correct(self):
        self.assertTrue(teacher_correct("knowledge", "Answer: B", "B"))
        self.assertFalse(teacher_correct("knowledge", "Answer: A", "B"))
        self.assertTrue(teacher_correct("math", "#### 42", "42"))
        self.assertIsNone(teacher_correct("dialogue", "x", None))

    def _prompts(self):
        return [
            {"prompt_id": "d1", "domain": "dialogue", "messages": [{"role": "user", "content": "hi"}], "gold": None},
            {"prompt_id": "d2", "domain": "dialogue", "messages": [{"role": "user", "content": "bye"}], "gold": None},
            {"prompt_id": "m1", "domain": "math", "messages": [{"role": "user", "content": "2+2"}], "gold": "4"},
            {"prompt_id": "m2", "domain": "math", "messages": [{"role": "user", "content": "3+3"}], "gold": "6"},
        ]

    def test_build_dataset_routing_and_weights(self):
        prompts = self._prompts()
        responses = {
            ("d1", "deepseek"): {"content": "Hello! How can I help?"},
            ("d1", "qwen"): {"content": "Hello! How can I help?"},
            ("d2", "deepseek"): {"content": "Goodbye, take care!"},
            ("d2", "qwen"): {"content": "Goodbye, take care!"},
            ("m1", "qwen"): {"content": "2+2=4\n#### 4"},
            ("m1", "deepseek"): {"content": "2+2=4\n#### 4"},
            ("m2", "qwen"): {"content": "3+3=6\n#### 6"},
            ("m2", "deepseek"): {"content": "3+3=6\n#### 6"},
        }
        dataset, diag = build_dataset(prompts, responses)
        self.assertEqual(len(dataset), 4)
        for item in dataset:
            self.assertEqual(item["messages"][-1]["role"], "assistant")
            self.assertEqual(item["chosen_teacher"],
                             "deepseek" if item["domain"] == "dialogue" else "qwen")
        # 每域权重均值归一化为 1
        self.assertAlmostEqual(diag["dialogue"]["weight_mean"], 1.0, places=6)
        self.assertAlmostEqual(diag["math"]["weight_mean"], 1.0, places=6)
        # gold 准确率
        self.assertAlmostEqual(diag["math"]["teacher_accuracy"]["qwen"], 1.0)
        self.assertTrue(diag["math"]["agreement_rate"] == 1.0)

    def test_build_dataset_conflict_fallback(self):
        prompts = self._prompts()[:2]
        responses = {
            ("d1", "deepseek"): {"content": "I like apples very much."},
            ("d1", "qwen"): {"content": "Completely unrelated response about planets."},
            ("d2", "deepseek"): {"content": "Goodbye forever."},
            ("d2", "qwen"): {"content": "Another totally different answer about oceans."},
        }
        dataset, diag = build_dataset(prompts, responses, max_conflict_rate=0.5)
        d = diag["dialogue"]
        self.assertEqual(d["conflict_rate"], 1.0)
        self.assertTrue(d["weighting_disabled"])
        self.assertTrue(all(abs(it["weight"] - 1.0) < 1e-9 for it in dataset))

    def test_build_dataset_primary_missing_fallback(self):
        prompts = self._prompts()[2:3]
        responses = {
            ("m1", "deepseek"): {"content": "#### 4"},
        }
        dataset, diag = build_dataset(prompts, responses, max_conflict_rate=0.5)
        self.assertEqual(len(dataset), 1)
        item = dataset[0]
        self.assertEqual(item["chosen_teacher"], "deepseek")
        self.assertTrue(item["meta"]["fallback"])
        self.assertAlmostEqual(item["weight"], 1.0, places=6)  # 单样本域归一化为 1
        self.assertEqual(diag["math"]["n_fallback"], 1)


class _Handler(BaseHTTPRequestHandler):
    seen = {}

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _Handler.seen = {
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "body": body,
        }
        payload = json.dumps({
            "choices": [{"message": {"content": "mock reply"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestP5TeacherApi(unittest.TestCase):
    def test_endpoint_and_payload(self):
        self.assertEqual(chat_endpoint("https://api.deepseek.com/"),
                         "https://api.deepseek.com/chat/completions")
        p = build_payload("m", [{"role": "user", "content": "hi"}], temperature=0, max_tokens=16)
        self.assertEqual(p["model"], "m")
        self.assertEqual(p["stream"], False)

    def test_record_matches_provider(self):
        prov = {"model": "m1", "base": "https://a.example/v1/"}
        rec = {"model": "m1", "base_url": "https://a.example/v1", "content": "ok", "error": None}
        self.assertTrue(record_matches_provider(rec, prov))
        self.assertFalse(record_matches_provider({**rec, "base_url": "https://b.example/v1"}, prov))
        self.assertFalse(record_matches_provider({**rec, "model": "m2"}, prov))
        self.assertFalse(record_matches_provider({**rec, "error": "x"}, prov))

    def test_call_teacher_mock_server(self):
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res = call_teacher(
                "http://127.0.0.1:%d" % port, "test-key", "mock-model",
                [{"role": "user", "content": "hello"}], retries=1,
            )
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(res["content"], "mock reply")
        self.assertEqual(res["usage"]["completion_tokens"], 2)
        self.assertTrue(_Handler.seen["path"].endswith("/chat/completions"))
        self.assertEqual(_Handler.seen["auth"], "Bearer test-key")
        self.assertEqual(_Handler.seen["body"]["model"], "mock-model")


if __name__ == "__main__":
    unittest.main()
