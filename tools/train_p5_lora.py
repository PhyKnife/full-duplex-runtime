"""P5：在路由后的教师数据上做语义 decoder LoRA（加权 SFT CE + KL 锚定基座）。

用法（GPU；见 docs/P5.md）：
  PYTHONPATH=.cache/vendor python3 tools/train_p5_lora.py \
      --data .cache/p5/dataset.jsonl --model .cache/models/Qwen3-4B-Instruct-2507 \
      --adapter-out .cache/p5/lora_adapter.pt \
      --metrics reports/p5_training_metrics.json --config-out reports/p5_lora_config.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 禁用 transformers 5.x 的 Hub kernels（避免联网拉 kernels-community/rotary 导致失败）
os.environ.setdefault("USE_HUB_KERNELS", "0")

from train.p5.lora import (  # noqa: E402
    DEFAULT_TARGETS,
    adapter_config,
    apply_lora,
    freeze_non_lora,
    save_adapter,
)
from train.p5.train import TrainConfig, build_examples, train_adapter  # noqa: E402


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P5 语义 decoder LoRA 训练")
    ap.add_argument("--data", default=str(ROOT / ".cache" / "p5" / "dataset.jsonl"))
    ap.add_argument("--model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter-out", default=str(ROOT / ".cache" / "p5" / "lora_adapter.pt"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p5_training_metrics.json"))
    ap.add_argument("--config-out", default=str(ROOT / "reports" / "p5_lora_config.json"))
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args(argv)

    if args.kl_coef <= 0:
        raise SystemExit("KL 锚定是必选项：--kl-coef 必须 > 0")

    t0 = time.time()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit("缺少教师数据集：%s（先运行 tools/run_p5_build_prompts.py 与 tools/run_p5_collect.py）" % data_path)
    dataset = load_dataset(data_path)
    if not dataset:
        raise SystemExit("教师数据集为空：" + str(data_path))

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = {
        "bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32,
    }[args.dtype]
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用；检查驱动/环境，或 --device cpu --allow-cpu 冒烟")
    n_lora = apply_lora(model, args.r, args.alpha, args.dropout, DEFAULT_TARGETS)
    if n_lora == 0:
        raise SystemExit("未匹配到任何 LoRA target 模块（检查模型结构）")
    freeze_non_lora(model, trainable=True)
    model.to(device)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else ""

    examples = build_examples(tokenizer, dataset, args.max_len, args.max_samples)
    if not examples:
        raise SystemExit("没有可训练的样本（检查 dataset 的 messages）")
    cfg = TrainConfig(
        r=args.r, alpha=args.alpha, dropout=args.dropout, lr=args.lr,
        epochs=args.epochs, max_len=args.max_len, grad_accum=args.grad_accum,
        kl_coef=args.kl_coef, seed=args.seed, grad_checkpointing=args.grad_checkpointing,
        max_examples=args.max_samples,
    )
    print("LoRA 模块 %d 个；样本 %d；device=%s gpu=%s dtype=%s" % (
        n_lora, len(examples), device, gpu, args.dtype), flush=True)
    result = train_adapter(model, tokenizer, examples, cfg, device)

    acfg = adapter_config(args.r, args.alpha, args.dropout, DEFAULT_TARGETS,
                          base_model=Path(args.model).name)
    meta = save_adapter(args.adapter_out, model, acfg)
    domains: dict[str, int] = {}
    for item in dataset:
        domains[item.get("domain", "?")] = domains.get(item.get("domain", "?"), 0) + 1
    weights = [float(item.get("weight", 1.0)) for item in dataset]
    data_meta = {
        "path": str(data_path),
        "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "n_samples": len(dataset),
        "n_examples_encoded": len(examples),
        "domains": domains,
        "weight_mean": sum(weights) / max(1, len(weights)),
        "weight_min": min(weights), "weight_max": max(weights),
    }
    metrics = {
        "suite": "p5-lora-v0.1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": args.model,
        "model_name": Path(args.model).name,
        "device": device,
        "gpu": gpu,
        "dtype": args.dtype,
        "torch": getattr(torch, "__version__", "?"),
        "transformers": getattr(transformers, "__version__", "?"),
        "lora_modules": n_lora,
        "adapter": meta,
        "config": asdict(cfg),
        "data": data_meta,
        "train": result,
        "elapsed_s": time.time() - t0,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    Path(args.config_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.config_out).write_text(json.dumps({
        "suite": "p5-lora-config-v0.1",
        "adapter": meta,
        "train_config": asdict(cfg),
        "data": data_meta,
        "note": "adapter 保存在 .cache（不入库）；基座权重未被修改，回滚即不加载 adapter。",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("adapter -> %s (sha256 %s, %d params)" % (
        meta["path"], meta["sha256"][:16], meta["n_params"]))
    print("metrics ->", args.metrics)
    print("config  ->", args.config_out)
    print("train: steps=%d ce_mean=%.4f kl_mean=%.4f elapsed=%.1fs" % (
        result["steps"], result["ce_mean"], result["kl_mean"], result["elapsed_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
