"""P7.2：本地 HuggingFace Transformers 流式 LLM 适配器（Qwen3-4B / tiny 测试模型）。

- 只在离线的 P7 语音服务端用本地模型（不调用外部 API）；模型放 `.cache/models/` 或主机模型目录。
- 生成在后台线程，文本 token 经 asyncio 队列回到事件循环，不阻塞音频采集/决策 tick。
- 取消：`cancel(turn_id)` 置位 StoppingCriteria + 停止 pump，服务端取消路径可立即停生成。
- Qwen3-4B-Instruct-2507 为 non-thinking 模型；chat template 优先传 `enable_thinking=False`（不支持则回退）。
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator

from runtime.audio.adapters import LLMAdapter

ROOT = Path(__file__).resolve().parents[2]


def resolve_model_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


class TransformersLLM(LLMAdapter):
    name = "transformers-llm"

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 128,
        timeout_s: float = 120.0,
        adapter_path: str | Path | None = None,
    ):
        self.model_path = resolve_model_path(model_path)
        self.adapter_path = resolve_model_path(adapter_path) if adapter_path else None
        self.name = "transformers-" + self.model_path.name + ("+lora" if self.adapter_path else "")
        self.device_arg = str(device or "auto")
        self.dtype_arg = str(dtype or "auto")
        self.max_new_tokens = int(max_new_tokens)
        self.timeout_s = float(timeout_s)
        self.load_seconds: float | None = None
        self.adapter_meta: dict[str, Any] | None = None
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._device = "cpu"
        self._cancel_events: dict[str, threading.Event] = {}
        self._cancelled: set[str] = set()

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.exists():
            raise RuntimeError(
                "缺少本地 LLM 模型目录: %s（例如 Qwen3-4B-Instruct-2507；模型不入库，需自行下载/挂载）"
                % self.model_path
            )
        os.environ.setdefault("USE_HUB_KERNELS", "0")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("TransformersLLM 需要 torch + transformers（见 .cache/vendor）: " + str(exc)) from exc
        cuda = bool(torch.cuda.is_available())
        device = self.device_arg.lower()
        if device in ("auto", ""):
            device = "cuda" if cuda else "cpu"
        if device == "cuda" and not cuda:
            raise RuntimeError("指定了 --llm-device cuda，但当前环境 torch.cuda.is_available()=False")
        if device not in ("cpu", "cuda"):
            raise ValueError("--llm-device 只支持 auto|cpu|cuda: " + self.device_arg)
        dtype_name = self.dtype_arg.lower()
        if dtype_name in ("auto", ""):
            dtype_name = "bfloat16" if device == "cuda" else "float32"
        dtype = getattr(torch, dtype_name, None)
        if dtype is None:
            raise ValueError("--llm-dtype 不支持: " + self.dtype_arg)
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path), dtype=dtype, local_files_only=True
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path), torch_dtype=dtype, local_files_only=True
            )
        model.eval()
        if self.adapter_path is not None:
            if not self.adapter_path.exists():
                raise RuntimeError("缺少 LoRA adapter 文件: %s" % self.adapter_path)
            try:
                from train.p5.lora import load_adapter
            except Exception as exc:  # pragma: no cover
                raise RuntimeError("加载 LoRA 需要 train.p5.lora（P5 代码）: " + str(exc)) from exc
            self.adapter_meta = load_adapter(model, self.adapter_path)
            model.eval()
        if device != "cpu":
            model = model.to(device)
        self._device = device
        self._model = model

    def preload(self) -> float:
        """预加载模型（服务启动时调用）；返回加载秒数。"""
        t0 = time.monotonic()
        self._load()
        if self.load_seconds is None:
            self.load_seconds = time.monotonic() - t0
        return float(self.load_seconds)

    def warmup(self) -> float:
        """启动时做一次极短生成，触发 CUDA kernel/缓存初始化；返回耗时秒数。"""
        self._load()
        import torch

        t0 = time.monotonic()
        input_ids, attention_mask = self._encode([{"role": "user", "content": "hi"}])
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": 1,
            "do_sample": False,
        }
        tokenizer = self._tokenizer
        if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
            kwargs["pad_token_id"] = tokenizer.eos_token_id
        with torch.no_grad():
            self._model.generate(**kwargs)
        return time.monotonic() - t0

    def cancel(self, turn_id: str) -> None:
        key = str(turn_id)
        self._cancelled.add(key)
        ev = self._cancel_events.get(key)
        if ev is not None:
            ev.set()

    def _encode(self, messages: list[dict[str, Any]]):
        import torch

        tokenizer = self._tokenizer
        assert tokenizer is not None
        enc = None
        for kwargs in ({"enable_thinking": False}, {}):
            try:
                enc = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", **kwargs
                )
                break
            except Exception:
                enc = None
        if enc is None:
            prompt = "\n".join(
                "%s: %s" % (m.get("role", "user"), m.get("content", "")) for m in messages
            ) + "\nassistant:"
            enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc.input_ids if hasattr(enc, "input_ids") else enc
        if hasattr(enc, "attention_mask"):
            attention_mask = enc.attention_mask
        else:
            attention_mask = torch.ones_like(input_ids)
        return input_ids.to(self._device), attention_mask.to(self._device)

    async def stream(self, turn_id: str, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        key = str(turn_id)
        if key in self._cancelled:
            return
        self._load()
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        tokenizer = self._tokenizer
        model = self._model
        assert tokenizer is not None and model is not None
        cancel_ev = threading.Event()
        self._cancel_events[key] = cancel_ev
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        try:
            def _put(item: tuple[str, Any]) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    # 事件循环已关闭（测试/会话提前结束）：丢弃迟到回调
                    pass

            input_ids, attention_mask = self._encode(messages)
            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=self.timeout_s
            )

            class _CancelCriteria(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):  # type: ignore[override]
                    return cancel_ev.is_set()

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
                "streamer": streamer,
                "stopping_criteria": StoppingCriteriaList([_CancelCriteria()]),
            }
            if getattr(tokenizer, "eos_token_id", None) is not None:
                gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

            def run_generate() -> None:
                try:
                    with torch.no_grad():
                        model.generate(**gen_kwargs)
                except Exception as exc:  # pragma: no cover - 运行时保护
                    try:
                        if hasattr(streamer, "end"):
                            streamer.end()
                    except Exception:
                        pass
                    _put(("error", exc))

            def pump() -> None:
                try:
                    for text in streamer:
                        if cancel_ev.is_set():
                            break
                        if text:
                            _put(("chunk", text))
                except Exception as exc:  # pragma: no cover
                    _put(("error", exc))
                finally:
                    _put(("done", None))

            threading.Thread(target=run_generate, daemon=True, name="p7-llm-generate").start()
            threading.Thread(target=pump, daemon=True, name="p7-llm-pump").start()
            while True:
                kind, payload = await queue.get()
                if kind == "chunk":
                    yield payload
                elif kind == "error":
                    raise RuntimeError("TransformersLLM 生成失败: %r" % (payload,))
                else:
                    break
                if cancel_ev.is_set():
                    break
        finally:
            self._cancel_events.pop(key, None)
            self._cancelled.discard(key)
