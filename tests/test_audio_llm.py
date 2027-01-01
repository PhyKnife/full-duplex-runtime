import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.adapters import create_llm  # noqa: E402
from runtime.audio.llm_transformers import TransformersLLM  # noqa: E402

TINY = ROOT / ".cache" / "tiny_qwen3"


@unittest.skipUnless(TINY.exists(), "tiny_qwen3 测试模型不存在")
class TestTransformersLLM(unittest.IsolatedAsyncioTestCase):
    async def test_stream_and_factory(self):
        llm = create_llm(
            "transformers", model_path=str(TINY), device="cpu", dtype="float32", max_new_tokens=8
        )
        self.assertIsInstance(llm, TransformersLLM)
        chunks = []
        async for c in llm.stream("t1", [{"role": "user", "content": "hello"}]):
            chunks.append(c)
        self.assertIsInstance("".join(chunks), str)
        self.assertTrue(chunks, "本地 LLM 应至少产出 1 个文本 chunk")

    async def test_cancel_before_stream_returns_empty(self):
        llm = TransformersLLM(TINY, device="cpu", dtype="float32", max_new_tokens=8)
        llm.cancel("t0")
        chunks = [c async for c in llm.stream("t0", [{"role": "user", "content": "hello"}])]
        self.assertEqual(chunks, [])

    async def test_cancel_mid_stream(self):
        llm = TransformersLLM(TINY, device="cpu", dtype="float32", max_new_tokens=256)
        chunks = []
        async for c in llm.stream("t2", [{"role": "user", "content": "hello"}]):
            chunks.append(c)
            llm.cancel("t2")
        self.assertLess(len(chunks), 256)
        self.assertGreaterEqual(len(chunks), 1)

    def test_default_alias_paths(self):
        llm = create_llm("qwen3-4b")
        self.assertIsInstance(llm, TransformersLLM)
        self.assertTrue(str(llm.model_path).endswith("Qwen3-4B-Instruct-2507"))
        llm2 = create_llm("qwen3-0.6b")
        self.assertTrue(str(llm2.model_path).endswith("Qwen3-0.6B"))

    async def test_preload_and_lora_adapter(self):
        import torch
        from transformers import AutoModelForCausalLM
        from train.p5.lora import adapter_config, apply_lora, save_adapter

        with tempfile.TemporaryDirectory() as td:
            model = AutoModelForCausalLM.from_pretrained(str(TINY), dtype=torch.float32, local_files_only=True)
            n = apply_lora(model, r=4, alpha=8.0, dropout=0.0)
            self.assertGreater(n, 0)
            path = Path(td) / "tiny_lora.pt"
            save_adapter(path, model, adapter_config(r=4, alpha=8.0, dropout=0.0, base_model=str(TINY)))
            llm = TransformersLLM(TINY, device="cpu", dtype="float32", max_new_tokens=8, adapter_path=path)
            load_s = llm.preload()
            self.assertGreaterEqual(load_s, 0.0)
            warm_s = llm.warmup()
            self.assertGreaterEqual(warm_s, 0.0)
            self.assertIsNotNone(llm.adapter_meta)
            self.assertIn("+lora", llm.name)
            chunks = [c async for c in llm.stream("t3", [{"role": "user", "content": "hello"}])]
            self.assertTrue(chunks)


if __name__ == "__main__":
    unittest.main()
