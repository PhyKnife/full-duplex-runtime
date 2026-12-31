import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from train.p5.lora import (  # noqa: E402
    LoRALinear,
    adapter_config,
    apply_lora,
    freeze_non_lora,
    load_adapter,
    lora_state_dict,
    save_adapter,
    set_lora_enabled,
)
from train.p5.train import TrainConfig, encode_example, train_adapter  # noqa: E402


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.q_proj(x)


class _DummyLM(nn.Module):
    def __init__(self, vocab=10, dim=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.config = type("C", (), {"use_cache": True})()

    def forward(self, input_ids=None, attention_mask=None, use_cache=False):
        h = self.q_proj(self.emb(input_ids))
        logits = self.lm_head(h)
        return type("O", (), {"logits": logits})()


class _FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "|".join(m["role"] + ":" + m["content"] for m in messages)
        if add_generation_prompt:
            text += "|assistant:"
        return text

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 50 + 1 for c in text]

    def convert_tokens_to_ids(self, token):
        return 7


class TestP5LoRA(unittest.TestCase):
    def test_apply_lora_identity_and_toggle(self):
        torch.manual_seed(0)
        base = _Block()
        x = torch.randn(2, 4)
        ref = base(x)
        model = _Block()
        model.load_state_dict(base.state_dict())
        n = apply_lora(model, r=2, alpha=4.0, dropout=0.0, targets=("q_proj",))
        self.assertEqual(n, 1)
        self.assertIsInstance(model.q_proj, LoRALinear)
        set_lora_enabled(model, True)
        self.assertTrue(torch.allclose(model(x), ref, atol=1e-6))
        with torch.no_grad():
            model.q_proj.lora_B.copy_(torch.ones_like(model.q_proj.lora_B))
        self.assertFalse(torch.allclose(model(x), ref, atol=1e-6))
        set_lora_enabled(model, False)
        self.assertTrue(torch.allclose(model(x), ref, atol=1e-6))

    def test_save_load_adapter_roundtrip(self):
        torch.manual_seed(1)
        model = _Block()
        apply_lora(model, r=2, alpha=4.0, dropout=0.0, targets=("q_proj",))
        with torch.no_grad():
            model.q_proj.lora_A.normal_()
            model.q_proj.lora_B.normal_()
        x = torch.randn(3, 4)
        out = model(x)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "adapter.pt"
            meta = save_adapter(path, model, adapter_config(2, 4.0, 0.0, ("q_proj",)))
            self.assertGreater(meta["n_params"], 0)
            self.assertTrue(Path(str(path) + ".json").exists())
            fresh = _Block()
            fresh.q_proj.load_state_dict(model.q_proj.base.state_dict())
            cfg = load_adapter(fresh, path)
            self.assertEqual(cfg["r"], 2)
            set_lora_enabled(fresh, True)
            self.assertTrue(torch.allclose(fresh(x), out, atol=1e-5))

    def test_encode_example_labels_only_response(self):
        tok = _FakeTok()
        msgs = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"},
        ]
        ex = encode_example(tok, msgs, max_len=1000)
        self.assertEqual(len(ex["input_ids"]), len(ex["labels"]))
        n_resp = sum(1 for y in ex["labels"] if y != -100)
        self.assertEqual(n_resp, len(tok.encode("A")))
        # 截断到 max_len
        ex2 = encode_example(tok, msgs, max_len=5)
        self.assertLessEqual(len(ex2["input_ids"]), 5)

    def test_train_adapter_requires_kl_and_runs(self):
        torch.manual_seed(2)
        model = _DummyLM()
        apply_lora(model, r=2, alpha=4.0, dropout=0.0, targets=("q_proj",))
        freeze_non_lora(model, trainable=True)
        examples = [
            {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4], "weight": 1.0, "prompt_id": "p1"},
            {"input_ids": [2, 1, 5, 3], "labels": [-100, -100, 5, 3], "weight": 0.5, "prompt_id": "p2"},
        ]
        cfg_bad = TrainConfig(epochs=1, grad_accum=1, kl_coef=0.0)
        with self.assertRaises(ValueError):
            train_adapter(model, None, examples, cfg_bad, "cpu", verbose=False)
        cfg = TrainConfig(epochs=1, grad_accum=1, kl_coef=0.1, max_len=8)
        res = train_adapter(model, None, examples, cfg, "cpu", verbose=False)
        self.assertEqual(res["steps"], 2)
        self.assertEqual(res["n_examples"], 2)
        self.assertGreaterEqual(res["ce_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
