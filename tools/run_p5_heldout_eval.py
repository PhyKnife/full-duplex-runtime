"""P5 正式结论：held-out 对话偏好评估（base vs LoRA，LLM 裁判两两对比）。

流程：
1) 从 InteractSpeech train 抽样 held-out 对话 prompts（按 prompt 内容哈希排除训练集已用 prompt）；
2) 同一 prompt 下分别用 base 与 base+LoRA 贪心生成回复；
3) LLM 裁判两两比较（A/B 顺序按 seed 随机化），统计 LoRA 胜/负/平与胜率。

用法（GPU，需已有 adapter；judge key 从环境变量读）：
  PYTHONPATH=.cache/vendor python3 tools/run_p5_heldout_eval.py \
      --model .cache/models/Qwen3-4B-Instruct-2507 --adapter .cache/p5/lora_adapter.pt \
      --heldout-n 50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("USE_HUB_KERNELS", "0")

from train.p5.judge import PAIR_TEMPLATE, JudgeClient  # noqa: E402
from train.p5.prompts import (  # noqa: E402
    collect_dialogue_candidates,
    prompt_hash,
    select_heldout_dialogue,
)
from train.p5.teacher_api import DEFAULT_QWEN_BASE  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_heldout(ir_path: str, train_prompts_path: str, n: int, seed: int):
    train_prompts = load_jsonl(Path(train_prompts_path))
    used = {prompt_hash(p) for p in train_prompts if p.get("domain") == "dialogue"}
    candidates = collect_dialogue_candidates(ir_path, mod=20)
    chosen = select_heldout_dialogue(candidates, used, n, seed)
    prompts = []
    for i, c in enumerate(chosen):
        prompts.append({
            "prompt_id": "ho-%04d" % i, "domain": "dialogue", "subtype": "dialogue",
            "messages": c["messages"], "gold": None,
            "meta": {**dict(c.get("meta", {})), "heldout": True},
        })
    return prompts, {"n_candidates": len(candidates), "n_train_used_hashes": len(used)}


def generate_reply(tokenizer, model, device, torch, messages, max_new: int) -> str:
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = "\n".join("%s: %s" % (m["role"], m["content"]) for m in messages) + "\nassistant:"
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attn = enc.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new,
            do_sample=False, num_beams=1, pad_token_id=pad_id,
        )
    new = out[0, input_ids.shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True).strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P5 held-out 对话偏好评估（base vs LoRA）")
    ap.add_argument("--ir", default=str(ROOT / "data" / "derived" / "interactspeech_train.jsonl"))
    ap.add_argument("--train-prompts", default=str(ROOT / ".cache" / "p5" / "prompts.jsonl"))
    ap.add_argument("--heldout-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(ROOT / ".cache" / "p5"))
    ap.add_argument("--model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter", default=str(ROOT / ".cache" / "p5" / "lora_adapter.pt"))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--judge-base", default=os.environ.get(
        "P5_JUDGE_BASE", os.environ.get("P5_QWEN_BASE", DEFAULT_QWEN_BASE)))
    ap.add_argument("--judge-model", default=os.environ.get("P5_JUDGE_MODEL", "qwen3.8-flash"))
    ap.add_argument("--judge-key-env", default=os.environ.get("P5_JUDGE_KEY_ENV", "DASHSCOPE_API_KEY"))
    ap.add_argument("--judge-cache", default=str(ROOT / ".cache" / "p5" / "judge_cache.jsonl"))
    ap.add_argument("--judge-max-tokens", type=int, default=200)
    ap.add_argument("--report", default=str(ROOT / "reports" / "p5_heldout_eval.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p5_heldout_eval_metrics.json"))
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(args.ir).exists():
        raise SystemExit("缺少 %s；先 bash scripts/bootstrap.sh" % args.ir)
    if not Path(args.adapter).exists():
        raise SystemExit("缺少 adapter %s；先跑 tools/train_p5_lora.py" % args.adapter)
    judge_key = os.environ.get(args.judge_key_env, "")
    if not judge_key:
        raise SystemExit("缺少裁判 key 环境变量：%s" % args.judge_key_env)

    # 1) held-out prompts
    prompts, ho_info = build_heldout(args.ir, args.train_prompts, args.heldout_n, args.seed)
    if not prompts:
        raise SystemExit("held-out 为空（检查 train prompts / 候选池）")
    ho_path = out_dir / "heldout_prompts.jsonl"
    with open(ho_path, "w", encoding="utf-8") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print("held-out prompts: %d（候选 %d；排除训练哈希 %d）" % (
        len(prompts), ho_info["n_candidates"], ho_info["n_train_used_hashes"]), flush=True)

    # 2) 生成 base / LoRA 回复（带缓存）
    adapter_sha = sha256_file(Path(args.adapter))
    outputs_path = out_dir / "heldout_outputs.jsonl"
    cache_key = lambda p: (prompt_hash(p), adapter_sha, args.max_new_tokens)
    existing: dict[tuple, dict] = {}
    for rec in load_jsonl(outputs_path):
        k = (rec.get("prompt_hash"), rec.get("adapter_sha256"), rec.get("max_new_tokens"))
        existing[k] = rec
    need_gen = [p for p in prompts if cache_key(p) not in existing]
    if need_gen:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.p5.lora import load_adapter, set_lora_enabled

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
        load_adapter(model, args.adapter)
        device = "cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        if args.device == "cuda" and device != "cuda" and not args.allow_cpu:
            raise SystemExit("CUDA 不可用")
        if device == "cpu" and args.device != "cpu" and not args.allow_cpu:
            raise SystemExit("CUDA 不可用；如确需 CPU 加 --allow-cpu --device cpu")
        model.to(device)
        model.eval()
        with open(outputs_path, "a", encoding="utf-8") as fout:
            for i, p in enumerate(need_gen):
                set_lora_enabled(model, False)
                base = generate_reply(tokenizer, model, device, torch, p["messages"], args.max_new_tokens)
                set_lora_enabled(model, True)
                lora = generate_reply(tokenizer, model, device, torch, p["messages"], args.max_new_tokens)
                rec = {
                    "prompt_id": p["prompt_id"], "prompt_hash": prompt_hash(p),
                    "adapter_sha256": adapter_sha, "model": args.model,
                    "max_new_tokens": args.max_new_tokens, "base": base, "lora": lora,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                existing[cache_key(p)] = rec
                if (i + 1) % 5 == 0 or (i + 1) == len(need_gen):
                    print("  生成进度 %d/%d" % (i + 1, len(need_gen)), flush=True)
    else:
        print("生成缓存命中 %d 条，跳过模型生成" % len(prompts), flush=True)

    # 3) 裁判两两比较
    judge = JudgeClient(args.judge_base, judge_key, args.judge_model,
                        cache_path=args.judge_cache, max_tokens=args.judge_max_tokens)
    rng = random.Random(args.seed)
    wins = losses = ties = unknown = judge_errors = 0
    base_lens: list[int] = []
    lora_lens: list[int] = []
    samples: list[dict] = []
    for p in prompts:
        rec = existing[cache_key(p)]
        user_text = next((m.get("content", "") for m in reversed(p.get("messages", []))
                          if m.get("role") == "user"), "")
        swap = rng.random() < 0.5
        resp_a = rec["lora"] if swap else rec["base"]
        resp_b = rec["base"] if swap else rec["lora"]
        out = judge.pairwise_winner(user_text, resp_a, resp_b)
        winner = out.get("winner")
        label = "unknown"
        if out.get("error"):
            judge_errors += 1
        if winner == "Tie":
            ties += 1
            label = "tie"
        elif winner == "A":
            lora_won = bool(swap)
            if lora_won:
                wins += 1
                label = "lora"
            else:
                losses += 1
                label = "base"
        elif winner == "B":
            lora_won = not bool(swap)
            if lora_won:
                wins += 1
                label = "lora"
            else:
                losses += 1
                label = "base"
        else:
            unknown += 1
        base_lens.append(len(rec["base"]))
        lora_lens.append(len(rec["lora"]))
        if len(samples) < 5:
            samples.append({
                "prompt_id": p["prompt_id"], "user": user_text[:200],
                "base": rec["base"][:300], "lora": rec["lora"][:300],
                "winner": label, "swapped": swap,
            })
        if (len(base_lens) % 10) == 0:
            print("  裁判进度 %d/%d" % (len(base_lens), len(prompts)), flush=True)

    decided = wins + losses
    win_rate = (wins / decided) if decided else 0.0
    ci95 = 1.96 * math.sqrt(win_rate * (1 - win_rate) / decided) if decided else 0.0
    metrics = {
        "suite": "p5-heldout-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_heldout": len(prompts),
        "heldout_prompts_sha256": sha256_file(ho_path),
        "heldout_info": ho_info,
        "model": args.model,
        "adapter": args.adapter,
        "adapter_sha256": adapter_sha,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "judge": {"model": args.judge_model, "base": args.judge_base,
                  "template": PAIR_TEMPLATE, "n_calls": len(prompts),
                  "errors": judge_errors},
        "wins_lora": wins, "wins_base": losses, "ties": ties, "unknown": unknown,
        "win_rate_excl_ties": win_rate, "ci95": ci95,
        "mean_chars_base": sum(base_lens) / max(1, len(base_lens)),
        "mean_chars_lora": sum(lora_lens) / max(1, len(lora_lens)),
        "samples": samples,
        "elapsed_s": time.time() - t0,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")

    lines = ["# P5 held-out 对话偏好评估（base vs LoRA）", ""]
    lines.append("> 同一 held-out prompt 下 base 与 base+LoRA 各自贪心生成，LLM 裁判两两比较（A/B 顺序按 seed 随机化）；仅离线评估。")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| held-out 数 | %d（从 InteractSpeech train 抽样，排除训练集 prompt 哈希） |" % len(prompts))
    lines.append("| 模型 / adapter | %s + LoRA（sha256 %s…） |" % (
        Path(args.model).name, adapter_sha[:16]))
    lines.append("| 生成 | greedy，max_new_tokens=%d，seed=%d |" % (args.max_new_tokens, args.seed))
    lines.append("| 裁判 | %s @ %s（模板 %s） |" % (
        args.judge_model, args.judge_base, PAIR_TEMPLATE))
    lines.append("| LoRA 胜 / 负 / 平 / 未知 | %d / %d / %d / %d |" % (wins, losses, ties, unknown))
    lines.append("| 胜率（不含平/未知） | %.3f ± %.3f（95%% CI，n=%d） |" % (win_rate, ci95, decided))
    lines.append("| 平均长度（字符） | base %.0f / LoRA %.0f |" % (
        metrics["mean_chars_base"], metrics["mean_chars_lora"]))
    lines.append("| 裁判失败调用 | %d |" % judge_errors)
    lines.append("")
    if samples:
        lines.append("## 样例（前 5 条）")
        lines.append("")
        for s in samples:
            lines.append("- %s（winner=%s，swapped=%s）" % (s["prompt_id"], s["winner"], s["swapped"]))
            lines.append("  - 用户：%s" % s["user"].replace("\n", " "))
            lines.append("  - base：%s" % s["base"].replace("\n", " "))
            lines.append("  - LoRA：%s" % s["lora"].replace("\n", " "))
        lines.append("")
    lines.append("## 限制")
    lines.append("")
    lines.append("- 裁判与 Qwen 教师同厂（有偏差风险）；可用 P5_JUDGE_MODEL / P5_JUDGE_BASE 换裁判，结果会变。")
    lines.append("- held-out n=%d，单次生成（greedy）；仅能作为方向性证据，不能替代人工评测/更大样本。" % len(prompts))
    lines.append("- held-out 来自同一数据集 train 分布，不等于真实线上分布；不含音频/实时链路。")
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print("heldout: wins_lora=%d wins_base=%d ties=%d unknown=%d win_rate=%.3f±%.3f" % (
        wins, losses, ties, unknown, win_rate, ci95))
    print("report ->", args.report)
    print("metrics ->", args.metrics)
    print("elapsed %.1fs" % metrics["elapsed_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
