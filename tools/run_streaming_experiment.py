"""P2：流式解码 + 预填充测量 + 打断时 KV Cache 截断与恢复实验（Qwen3-4B，需 GPU）。

用法（GPU 上）：
  PYTHONPATH=.cache/vendor python3 tools/run_streaming_experiment.py \
      --model .cache/models/Qwen3-4B-Instruct-2507 \
      --ir data/derived/interactspeech_val.jsonl \
      --n-prompts 20 --max-new-tokens 48 \
      --report reports/p2_streaming_report.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 禁用 transformers 5.x Hub kernels（避免离线时联网拉 kernels-community/rotary 失败）
os.environ.setdefault("USE_HUB_KERNELS", "0")

from runtime.kv.cache_utils import cache_bytes, cache_length, crop_cache, find_commit_boundary  # noqa: E402

SYSTEM_PROMPT = "你是一个简洁、乐于助人的对话助手。"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def ms(seconds: float) -> float:
    return seconds * 1000.0


def choose_chunk_size(prompt_len: int, base_chunk: int) -> int:
    """prompt 不足 2×base_chunk 时自动缩小 chunk，保证真正分块（至少 2 块）。"""
    if prompt_len > 2 * base_chunk:
        return base_chunk
    return max(8, prompt_len // 3)


def collect_prompts(ir_path: str, n_prompts: int, tokenizer, max_history: int = 10) -> list[dict]:
    """每条 episode 取“历史最长”的一个 ready_to_speak/speak 决策生成 prompt。"""
    out: list[dict] = []
    with open(ir_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            best = None
            best_n = -1
            for dp in ep["decision_points"]:
                if dp.get("state_before") != "ready_to_speak" or dp.get("gold_action") != "speak":
                    continue
                t = int(dp["t_ms"])
                evs = [
                    e
                    for e in ep["events"]
                    if int(e["t_end_ms"]) <= t and str(e.get("text") or "").strip()
                ]
                if not evs:
                    continue
                evs.sort(key=lambda e: (int(e["t_start_ms"]), int(e["t_end_ms"])))
                if evs[-1].get("actor") != "user":
                    continue
                if len(evs) >= best_n:
                    best_n = len(evs)
                    best = (dp, evs)
            if best is None:
                continue
            dp, evs = best
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
            for e in evs[-max_history:]:
                role = "user" if e.get("actor") == "user" else "assistant"
                msgs.append({"role": role, "content": str(e["text"]).strip()[:400]})
            ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            ids = [int(x) for x in ids]
            intr = "等一下，我打断一下。"
            for e in ep["events"]:
                if e.get("actor") == "user" and e.get("kind") == "interruption" and str(e.get("text") or "").strip():
                    intr = str(e["text"]).strip()
                    break
            out.append({
                "episode_id": ep["episode_id"],
                "decision_id": dp["decision_id"],
                "prompt_ids": ids,
                "last_user_text": msgs[-1]["content"],
                "interrupt_text": intr,
            })
            if len(out) >= n_prompts:
                break
    return out


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def greedy_generate(model, prompt_ids: list[int], max_new_tokens: int, device: str) -> dict:
    import torch

    input_ids = torch.tensor([prompt_ids], device=device)
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    _sync(device)
    prefill_s = time.perf_counter() - t0
    past = out.past_key_values
    nxt = int(torch.argmax(out.logits[0, -1], dim=-1).item())
    ttft_s = time.perf_counter() - t0
    gen = [nxt]
    step_times: list[float] = []
    pos = len(prompt_ids)
    for _ in range(max(0, max_new_tokens - 1)):
        t1 = time.perf_counter()
        cur = torch.tensor([[gen[-1]]], device=device)
        cpos = torch.tensor([pos], device=device)
        mask = torch.ones((1, pos + 1), dtype=torch.long, device=device)
        out = model(
            input_ids=cur,
            past_key_values=past,
            use_cache=True,
            cache_position=cpos,
            position_ids=cpos.unsqueeze(0),
            attention_mask=mask,
        )
        _sync(device)
        step_times.append(time.perf_counter() - t1)
        past = out.past_key_values
        gen.append(int(torch.argmax(out.logits[0, -1], dim=-1).item()))
        pos += 1
    kv_bytes = cache_bytes(past)
    del past
    return {
        "generated_ids": gen,
        "prefill_s": prefill_s,
        "ttft_s": ttft_s,
        "step_times": step_times,
        "cache_len": pos,
        "kv_cache_bytes": kv_bytes,
    }


def chunked_prefill(model, prompt_ids: list[int], chunk_size: int, device: str) -> dict:
    import torch

    past = None
    pos = 0
    last_logits = None
    t0 = time.perf_counter()
    for i in range(0, len(prompt_ids), chunk_size):
        chunk = prompt_ids[i : i + chunk_size]
        inp = torch.tensor([chunk], device=device)
        kwargs = {"input_ids": inp, "use_cache": True}
        if past is not None:
            cpos = torch.arange(pos, pos + len(chunk), device=device)
            kwargs["past_key_values"] = past
            kwargs["cache_position"] = cpos
            kwargs["position_ids"] = cpos.unsqueeze(0)
            kwargs["attention_mask"] = torch.ones((1, pos + len(chunk)), dtype=torch.long, device=device)
        out = model(**kwargs)
        past = out.past_key_values
        pos += len(chunk)
        last_logits = out.logits[0, -1]
    _sync(device)
    total_s = time.perf_counter() - t0
    tok = int(torch.argmax(last_logits, dim=-1).item())
    kv_bytes = cache_bytes(past)
    del past
    return {"total_s": total_s, "first_token": tok, "kv_cache_bytes": kv_bytes}


def rollback_experiment(
    model,
    tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int,
    interrupt_text: str,
    device: str,
    rollback_new_tokens: int,
) -> dict:
    import torch

    k = max(1, int(max_new_tokens * 0.6))
    input_ids = torch.tensor([prompt_ids], device=device)
    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    gen = [int(torch.argmax(out.logits[0, -1], dim=-1).item())]
    pos = len(prompt_ids)
    for _ in range(k - 1):
        cur = torch.tensor([[gen[-1]]], device=device)
        cpos = torch.tensor([pos], device=device)
        mask = torch.ones((1, pos + 1), dtype=torch.long, device=device)
        out = model(
            input_ids=cur,
            past_key_values=past,
            use_cache=True,
            cache_position=cpos,
            position_ids=cpos.unsqueeze(0),
            attention_mask=mask,
        )
        past = out.past_key_values
        gen.append(int(torch.argmax(out.logits[0, -1], dim=-1).item()))
        pos += 1

    pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen]
    c = min(find_commit_boundary(pieces), len(gen))
    committed_ids = gen[:c]
    dropped_ids = gen[c:]
    committed_text = tokenizer.decode(committed_ids, skip_special_tokens=True) if committed_ids else ""
    dropped_text = tokenizer.decode(dropped_ids, skip_special_tokens=True) if dropped_ids else ""

    target_len = len(prompt_ids) + c
    crop_cache(past, target_len)
    cropped_len = cache_length(past)

    seg_text = "\n[用户打断] " + interrupt_text.strip() + "\n请简短回应用户。"
    seg_ids = [int(x) for x in tokenizer.encode(seg_text, add_special_tokens=False)]

    t0 = time.perf_counter()
    inp = torch.tensor([seg_ids], device=device)
    cpos = torch.arange(target_len, target_len + len(seg_ids), device=device)
    mask = torch.ones((1, target_len + len(seg_ids)), dtype=torch.long, device=device)
    out = model(
        input_ids=inp,
        past_key_values=past,
        use_cache=True,
        cache_position=cpos,
        position_ids=cpos.unsqueeze(0),
        attention_mask=mask,
    )
    past = out.past_key_values
    logits_rb = out.logits[0, -1].detach().float().cpu()
    ttft_rb_s = time.perf_counter() - t0
    rb = [int(torch.argmax(out.logits[0, -1], dim=-1).item())]
    pos = target_len + len(seg_ids)
    for _ in range(max(0, rollback_new_tokens - 1)):
        cur = torch.tensor([[rb[-1]]], device=device)
        cpos = torch.tensor([pos], device=device)
        mask = torch.ones((1, pos + 1), dtype=torch.long, device=device)
        out = model(
            input_ids=cur,
            past_key_values=past,
            use_cache=True,
            cache_position=cpos,
            position_ids=cpos.unsqueeze(0),
            attention_mask=mask,
        )
        past = out.past_key_values
        rb.append(int(torch.argmax(out.logits[0, -1], dim=-1).item()))
        pos += 1
    _sync(device)
    rb_s = time.perf_counter() - t0
    kv_rb_bytes = cache_bytes(past)
    del past

    base_ids = list(prompt_ids) + committed_ids + seg_ids
    t1 = time.perf_counter()
    out = model(input_ids=torch.tensor([base_ids], device=device), use_cache=True)
    past2 = out.past_key_values
    logits_base = out.logits[0, -1].detach().float().cpu()
    ttft_base_s = time.perf_counter() - t1
    bb = [int(torch.argmax(out.logits[0, -1], dim=-1).item())]
    pos2 = len(base_ids)
    for _ in range(max(0, rollback_new_tokens - 1)):
        cur = torch.tensor([[bb[-1]]], device=device)
        cpos = torch.tensor([pos2], device=device)
        mask = torch.ones((1, pos2 + 1), dtype=torch.long, device=device)
        out = model(
            input_ids=cur,
            past_key_values=past2,
            use_cache=True,
            cache_position=cpos,
            position_ids=cpos.unsqueeze(0),
            attention_mask=mask,
        )
        past2 = out.past_key_values
        bb.append(int(torch.argmax(out.logits[0, -1], dim=-1).item()))
        pos2 += 1
    _sync(device)
    base_s = time.perf_counter() - t1
    kv_base_bytes = cache_bytes(past2)
    del past2

    matches = sum(1 for a, b in zip(rb, bb) if a == b)
    max_diff = float((logits_rb - logits_base).abs().max().item())
    return {
        "k": k,
        "commit_tokens": c,
        "dropped_tokens": len(gen) - c,
        "committed_text": committed_text[:200],
        "dropped_text": dropped_text[:200],
        "cropped_len": cropped_len,
        "target_len": target_len,
        "interrupt_ids": len(seg_ids),
        "rollback_new_tokens": len(rb),
        "tokens_match": matches,
        "rollback_text": tokenizer.decode(rb, skip_special_tokens=True)[:200],
        "baseline_text": tokenizer.decode(bb, skip_special_tokens=True)[:200],
        "rollback_s": rb_s,
        "baseline_s": base_s,
        "first_token_match": 1 if rb[0] == bb[0] else 0,
        "logits_max_diff": max_diff,
        "ttft_rollback_s": ttft_rb_s,
        "ttft_baseline_s": ttft_base_s,
        "kv_cache_bytes_rollback": kv_rb_bytes,
        "kv_cache_bytes_baseline": kv_base_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2 流式解码与 KV Cache 打断实验")
    ap.add_argument("--model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--ir", default=str(ROOT / "data" / "derived" / "interactspeech_val.jsonl"))
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--rollback-new-tokens", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--report", default=str(ROOT / "reports" / "p2_streaming_report.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p2_streaming_metrics.json"))
    ap.add_argument("--samples", default=str(ROOT / "reports" / "p2_streaming_samples.json"))
    args = ap.parse_args(argv)

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        print("需要 torch/transformers：先运行 bash scripts/setup_gpu_env.sh；错误: " + str(exc), file=sys.stderr)
        return 1
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        if not args.allow_cpu:
            print("CUDA 不可用：请先运行 bash scripts/setup_gpu_env.sh；如确实要用 CPU 加 --allow-cpu", file=sys.stderr)
            return 1
        device = "cpu"
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print("模型已加载: device=%s gpu=%s dtype=%s" % (device, gpu_name, args.dtype), flush=True)

    prompts = collect_prompts(args.ir, args.n_prompts, tokenizer)
    if not prompts:
        print("没有找到可用 prompt（需要 ready_to_speak/gold=speak 的 episode）", file=sys.stderr)
        return 1
    print("收集到 %d 条 prompt" % len(prompts), flush=True)

    prefill_ms: list[float] = []
    ttft_ms: list[float] = []
    step_ms: list[float] = []
    chunk_ms: list[float] = []
    chunk_first_match = 0
    chunk_sizes: list[int] = []
    chunk_counts: list[int] = []
    rollback_rows: list[dict] = []
    samples: list[dict] = []
    prompt_lens: list[int] = []
    kv_greedy_bytes: list[int] = []
    kv_rb_bytes: list[int] = []
    n_ok = 0

    with torch.inference_mode():
        for idx, p in enumerate(prompts):
            pid = p["prompt_ids"]
            prompt_lens.append(len(pid))
            res = greedy_generate(model, pid, args.max_new_tokens, device)
            prefill_ms.append(ms(res["prefill_s"]))
            ttft_ms.append(ms(res["ttft_s"]))
            step_ms.extend(ms(t) for t in res["step_times"])
            kv_greedy_bytes.append(int(res.get("kv_cache_bytes", 0)))
            chunk_for_prompt = choose_chunk_size(len(pid), args.chunk_size)
            chunk_sizes.append(chunk_for_prompt)
            chunk_counts.append((len(pid) + chunk_for_prompt - 1) // chunk_for_prompt)
            ch = chunked_prefill(model, pid, chunk_for_prompt, device)
            chunk_ms.append(ms(ch["total_s"]))
            if ch["first_token"] == res["generated_ids"][0]:
                chunk_first_match += 1
            rb = rollback_experiment(
                model, tokenizer, pid, args.max_new_tokens, p["interrupt_text"], device, args.rollback_new_tokens
            )
            rb["episode_id"] = p["episode_id"]
            rollback_rows.append(rb)
            kv_rb_bytes.append(int(rb.get("kv_cache_bytes_rollback", 0)))
            if idx < 3:
                samples.append(
                    {
                        "episode_id": p["episode_id"],
                        "turn_text": p["last_user_text"][:200],
                        "generated_text": tokenizer.decode(res["generated_ids"], skip_special_tokens=True)[:300],
                        "interrupt_text": p["interrupt_text"][:200],
                        "committed_text": rb["committed_text"],
                        "dropped_text": rb["dropped_text"],
                        "rollback_text": rb["rollback_text"],
                        "baseline_text": rb["baseline_text"],
                    }
                )
            n_ok += 1
            print(
                "prompt %d/%d: len=%d prefill=%.0fms ttft=%.0fms rollback_match=%d/%d"
                % (idx + 1, len(prompts), len(pid), ms(res["prefill_s"]), ms(res["ttft_s"]), rb["tokens_match"], rb["rollback_new_tokens"]),
                flush=True,
            )

    total_tokens = sum(len(p["prompt_ids"]) + args.max_new_tokens for p in prompts)
    total_time_s = sum(prefill_ms) / 1000.0 + sum(step_ms) / 1000.0
    chunk_total_s = sum(chunk_ms) / 1000.0
    prefill_total_s = sum(prefill_ms) / 1000.0
    match_total = sum(r["tokens_match"] for r in rollback_rows)
    rollback_tokens_total = sum(r["rollback_new_tokens"] for r in rollback_rows)
    base_ms = [ms(r["baseline_s"]) for r in rollback_rows]
    rb_ms = [ms(r["rollback_s"]) for r in rollback_rows]
    rb_speedup = (sum(base_ms) / sum(rb_ms)) if sum(rb_ms) > 0 else 0.0
    first_tok_match = sum(r["first_token_match"] for r in rollback_rows)
    logit_diffs = [r["logits_max_diff"] for r in rollback_rows]
    rb_ttft_ms = [ms(r["ttft_rollback_s"]) for r in rollback_rows]
    base_ttft_ms = [ms(r["ttft_baseline_s"]) for r in rollback_rows]
    rb_ttft_speedup = (sum(base_ttft_ms) / sum(rb_ttft_ms)) if sum(rb_ttft_ms) > 0 else 0.0

    metrics = {
        "model": args.model,
        "gpu": gpu_name,
        "torch": torch.__version__,
        "n_prompts": n_ok,
        "max_new_tokens": args.max_new_tokens,
        "chunk_size": args.chunk_size,
        "prompt_tokens_p50": percentile(prompt_lens, 0.5),
        "prompt_tokens_p95": percentile(prompt_lens, 0.95),
        "prefill_ms_p50": percentile(prefill_ms, 0.5),
        "prefill_ms_p95": percentile(prefill_ms, 0.95),
        "ttft_ms_p50": percentile(ttft_ms, 0.5),
        "ttft_ms_p95": percentile(ttft_ms, 0.95),
        "decode_ms_per_token_p50": percentile(step_ms, 0.5),
        "decode_ms_per_token_p95": percentile(step_ms, 0.95),
        "tokens_per_s_total": total_tokens / total_time_s if total_time_s else 0.0,
        "chunked_prefill_ms_p50": percentile(chunk_ms, 0.5),
        "chunked_prefill_ms_p95": percentile(chunk_ms, 0.95),
        "chunked_prefill_slowdown": (chunk_total_s / prefill_total_s) if prefill_total_s else 0.0,
        "chunked_first_token_match": chunk_first_match,
        "chunk_size_used_p50": percentile(chunk_sizes, 0.5),
        "chunk_count_p50": percentile(chunk_counts, 0.5),
        "rollback_tokens_match": match_total,
        "rollback_tokens_total": rollback_tokens_total,
        "rollback_match_rate": match_total / rollback_tokens_total if rollback_tokens_total else 0.0,
        "rollback_ms_p50": percentile(rb_ms, 0.5),
        "rollback_ms_p95": percentile(rb_ms, 0.95),
        "baseline_recompute_ms_p50": percentile(base_ms, 0.5),
        "baseline_recompute_ms_p95": percentile(base_ms, 0.95),
        "rollback_speedup": rb_speedup,
        "rollback_first_token_match": first_tok_match,
        "rollback_first_token_match_rate": (first_tok_match / n_ok) if n_ok else 0.0,
        "rollback_logits_max_diff_p50": percentile(logit_diffs, 0.5),
        "rollback_ttft_ms_p50": percentile(rb_ttft_ms, 0.5),
        "rollback_ttft_ms_p95": percentile(rb_ttft_ms, 0.95),
        "baseline_ttft_ms_p50": percentile(base_ttft_ms, 0.5),
        "baseline_ttft_ms_p95": percentile(base_ttft_ms, 0.95),
        "rollback_ttft_speedup": rb_ttft_speedup,
        "commit_tokens_p50": percentile([r["commit_tokens"] for r in rollback_rows], 0.5),
        "kv_cache_mb_p50": percentile(kv_greedy_bytes, 0.5) / 1e6,
        "kv_cache_mb_p95": percentile(kv_greedy_bytes, 0.95) / 1e6,
        "kv_cache_rollback_mb_p50": percentile(kv_rb_bytes, 0.5) / 1e6,
        "cuda_max_memory_allocated_mb": (
            torch.cuda.max_memory_allocated() / 1e6
            if device == "cuda" and torch.cuda.is_available() else None),
        "cuda_max_memory_reserved_mb": (
            torch.cuda.max_memory_reserved() / 1e6
            if device == "cuda" and torch.cuda.is_available() else None),
        "cuda_total_memory_mb": (
            torch.cuda.get_device_properties(0).total_memory / 1e6
            if device == "cuda" and torch.cuda.is_available() else None),
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.samples).parent.mkdir(parents=True, exist_ok=True)
    Path(args.samples).write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    lines.append("# P2 流式解码与 KV Cache 打断实验")
    lines.append("")
    lines.append("- 模型：%s；GPU：%s；torch：%s；dtype：%s" % (args.model, gpu_name, torch.__version__, args.dtype))
    lines.append("- 样本：%d 条 prompt（%s 中 state=ready_to_speak / gold=speak 的决策）；max_new_tokens=%d；chunk_size=%d" % (n_ok, Path(args.ir).name, args.max_new_tokens, args.chunk_size))
    lines.append("")
    lines.append("## 流式解码延迟（单条、greedy）")
    lines.append("")
    lines.append("| 指标 | p50 | p95 |")
    lines.append("|---|---|---|")
    lines.append("| prompt tokens | %.0f | %.0f |" % (metrics["prompt_tokens_p50"], metrics["prompt_tokens_p95"]))
    lines.append("| prefill | %.1f ms | %.1f ms |" % (metrics["prefill_ms_p50"], metrics["prefill_ms_p95"]))
    lines.append("| TTFT（prefill + 首 token） | %.1f ms | %.1f ms |" % (metrics["ttft_ms_p50"], metrics["ttft_ms_p95"]))
    lines.append("| decode 每 token | %.1f ms | %.1f ms |" % (metrics["decode_ms_per_token_p50"], metrics["decode_ms_per_token_p95"]))
    lines.append("")
    lines.append("- 总吞吐（prefill+decode）：%.1f tokens/s" % metrics["tokens_per_s_total"])
    lines.append("")
    lines.append("## 分块预填充（chunked prefill, chunk=%d；prompt 较短时自适应分块）" % args.chunk_size)
    lines.append("")
    lines.append("- 实际 chunk 大小 p50：%.0f tokens；chunk 数 p50：%.0f" % (metrics["chunk_size_used_p50"], metrics["chunk_count_p50"]))
    lines.append("- chunked prefill p50：%.1f ms；相对整段 prefill 的耗时比：%.2f×" % (metrics["chunked_prefill_ms_p50"], metrics["chunked_prefill_slowdown"]))
    lines.append("- chunked 与整段的首 token 一致数：%d/%d" % (chunk_first_match, n_ok))
    lines.append("")
    lines.append("## 打断时 KV Cache 截断与恢复")
    lines.append("")
    lines.append("- 提交边界（句末标点）保留 token 数 p50：%.0f" % metrics["commit_tokens_p50"])
    lines.append("- 回滚（截断 KV + 复用缓存 + 新增打断段）与全量重算的贪心 token 匹配率：%d/%d（%.1f%%）" % (match_total, rollback_tokens_total, 100.0 * metrics["rollback_match_rate"]))
    lines.append("- 回滚后首 token 与全量重算一致：%d/%d；首步 logits 最大绝对差 p50：%.4f" % (first_tok_match, n_ok, metrics["rollback_logits_max_diff_p50"]))
    lines.append("- 回滚重生成耗时：p50 %.1f ms / p95 %.1f ms；全量重算基线：p50 %.1f ms / p95 %.1f ms；加速比（总耗时）：%.2f×" % (
        metrics["rollback_ms_p50"], metrics["rollback_ms_p95"],
        metrics["baseline_recompute_ms_p50"], metrics["baseline_recompute_ms_p95"], metrics["rollback_speedup"]))
    lines.append("- 打断响应（到新首 token）耗时：回滚 p50 %.1f ms / p95 %.1f ms vs 全量重算 p50 %.1f ms / p95 %.1f ms；加速比 %.2f×" % (
        metrics["rollback_ttft_ms_p50"], metrics["rollback_ttft_ms_p95"],
        metrics["baseline_ttft_ms_p50"], metrics["baseline_ttft_ms_p95"], metrics["rollback_ttft_speedup"]))
    lines.append("- 保留策略：只保留到最后一个完整句子的已提交 token 的 KV；未完成的半句 token 从 KV 丢弃，其文本作为 dropped 记录不入缓存。")
    lines.append("")
    lines.append("## KV Cache 与显存")
    lines.append("")
    lines.append("- KV cache 字节（生成 %d token 后统计 key/value 张量）：p50 %.1f MB / p95 %.1f MB；回滚后 p50 %.1f MB" % (
        args.max_new_tokens, metrics["kv_cache_mb_p50"], metrics["kv_cache_mb_p95"], metrics["kv_cache_rollback_mb_p50"]))
    if metrics.get("cuda_max_memory_allocated_mb") is not None:
        lines.append("- CUDA 显存峰值：allocated %.0f MB / reserved %.0f MB / 总显存 %.0f MB（单条串行实验，含模型权重；非并发稳态）" % (
            metrics["cuda_max_memory_allocated_mb"], metrics["cuda_max_memory_reserved_mb"],
            metrics["cuda_total_memory_mb"]))
    else:
        lines.append("- CUDA 显存峰值：N/A（CPU 运行）")
    lines.append("")
    lines.append("## 示例")
    lines.append("")
    for s in samples:
        lines.append("- episode %s：用户：%s" % (s["episode_id"], s["turn_text"].replace("\n", " ")))
        lines.append("  - 已提交：%s" % (s["committed_text"].replace("\n", " ") or "（无）"))
        lines.append("  - 丢弃：%s" % (s["dropped_text"].replace("\n", " ") or "（无）"))
        lines.append("  - 打断：%s" % s["interrupt_text"].replace("\n", " "))
        lines.append("  - 回滚后回复：%s" % s["rollback_text"].replace("\n", " "))
    lines.append("")
    lines.append("## 说明与限制")
    lines.append("")
    lines.append("- 单条串行、greedy 解码；不含并发与调度开销；4090 上的绝对延迟仅供参考。")
    lines.append("- 打断文本取该 episode 里的第一个 user interruption（没有则用固定句），属于离线模拟，不是真实音频打断。")
    lines.append("- 回滚一致性用贪心 token 匹配衡量；bfloat16 下重算与复用可能有极小数值差异，匹配率<100% 属正常。")
    lines.append("- 不涵盖 chunked prefill 的流水线调度与带宽优化；不含语音链路（VAD/AEC/TTS）。")
    lines.append("- KV cache 字节按张量 numel×element_size 统计；CUDA 显存峰值为 PyTorch allocator 口径（含权重与临时激活），仅作参考。")
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print("report ->", args.report)
    print("metrics:", json.dumps({k: metrics[k] for k in [
        "ttft_ms_p50", "ttft_ms_p95", "decode_ms_per_token_p50", "rollback_match_rate",
        "rollback_ttft_ms_p50", "rollback_ttft_ms_p95", "kv_cache_mb_p50"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
