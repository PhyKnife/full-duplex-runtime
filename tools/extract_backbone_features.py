"""从共享 backbone（默认 Qwen3-4B-Instruct-2507）抽取每个决策点的隐藏表征。

用法：
  PYTHONPATH=.cache/vendor python3 tools/extract_backbone_features.py \
      --ir data/derived/interactspeech_train.jsonl \
      --out data/derived/backbone_train_2000.npz --max-eps 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.timing_head.backbone_prompt import build_prompt, observable_features  # noqa: E402


def apply_ablation(dp: dict, mode: str) -> dict:
    """返回带消融修改的决策点副本（只影响 user_partial_text）。"""
    if mode == "none":
        return dp
    ss = dict(dp["semantic_state"])
    text = str(ss.get("user_partial_text") or "")
    if mode == "no-partial":
        ss["user_partial_text"] = ""
    elif mode == "partial-1word":
        toks = text.split()
        ss["user_partial_text"] = toks[0] if toks else ""
    new_dp = dict(dp)
    new_dp["semantic_state"] = ss
    return new_dp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="抽取共享 backbone 表征")
    ap.add_argument("--ir", required=True)
    ap.add_argument("--model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-eps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--allow-cpu", action="store_true", help="CUDA 不可用时允许退回 CPU（很慢）")
    ap.add_argument("--ablation", choices=["none", "no-partial", "partial-1word"], default="none")
    ap.add_argument("--sample-mod", type=int, default=0, help="按 episode_id 哈希取模抽样（0=不抽样）")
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
            print(
                "CUDA 不可用：请先运行 bash scripts/setup_gpu_env.sh 修复 torch 与驱动匹配；"
                "如确实要用 CPU，加 --allow-cpu。",
                file=sys.stderr,
            )
            return 1
        print("CUDA 不可用，退回 cpu（会非常慢）", file=sys.stderr)
        device = "cpu"
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print("模型加载完成 %.1fs; device=%s; dtype=%s" % (time.time() - t0, device, args.dtype), flush=True)

    system = "你是全双工对话系统的语义编码器，只输出内部状态。"

    def encode(prompt: str) -> list[int]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return [int(x) for x in list(ids)[-args.max_length:]]

    feats: list[np.ndarray] = []
    timings: list[list[float]] = []
    labels: list[str] = []
    states: list[str] = []
    ep_ids: list[str] = []
    dec_ids: list[str] = []
    n_ep = 0

    with open(args.ir, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            if args.sample_mod and (zlib.crc32(ep["episode_id"].encode("utf-8")) % args.sample_mod) != 0:
                continue
            if args.max_eps and n_ep >= args.max_eps:
                break
            n_ep += 1
            dps = ep["decision_points"]
            if args.ablation != "none":
                dps = [apply_ablation(dp, args.ablation) for dp in dps]
            prompts = [build_prompt(ep, dp) for dp in dps]
            encoded = [encode(p) for p in prompts]
            order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
            for start in range(0, len(order), args.batch_size):
                idxs = order[start : start + args.batch_size]
                batch_ids = [encoded[i] for i in idxs]
                maxlen = max(len(x) for x in batch_ids)
                input_ids = torch.full((len(batch_ids), maxlen), pad_id, dtype=torch.long)
                attn = torch.zeros((len(batch_ids), maxlen), dtype=torch.long)
                for j, ids in enumerate(batch_ids):
                    input_ids[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                    attn[j, : len(ids)] = 1
                input_ids = input_ids.to(device)
                attn = attn.to(device)
                with torch.inference_mode():
                    out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True, use_cache=False)
                hidden = out.hidden_states[args.layer]
                for j, i in enumerate(idxs):
                    last = len(batch_ids[j]) - 1
                    vec = hidden[j, last].float().cpu().numpy().astype(np.float16)
                    dp = dps[i]
                    feats.append(vec)
                    timings.append(observable_features(dp["state_before"], dp["semantic_state"]))
                    labels.append(dp["gold_action"])
                    states.append(dp["state_before"])
                    ep_ids.append(ep["episode_id"])
                    dec_ids.append(dp["decision_id"])
            if n_ep % 100 == 0:
                print(
                    "episodes=%d decisions=%d elapsed=%.0fs" % (n_ep, len(feats), time.time() - t0),
                    flush=True,
                )

    if not feats:
        print("没有抽到任何决策点", file=sys.stderr)
        return 1
    X = np.stack(feats).astype(np.float16)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        features=X,
        timing=np.asarray(timings, dtype=np.float32),
        labels=np.asarray(labels),
        states=np.asarray(states),
        episode_ids=np.asarray(ep_ids),
        decision_ids=np.asarray(dec_ids),
    )
    meta = {
        "ir": args.ir,
        "model": args.model,
        "layer": args.layer,
        "max_length": args.max_length,
        "episodes": n_ep,
        "decisions": int(len(labels)),
        "feature_dim": int(X.shape[1]),
        "timing_dim": int(len(timings[0])),
        "dtype": args.dtype,
        "ablation": args.ablation,
        "sample_mod": args.sample_mod,
    }
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved %d decisions, feature_dim=%d -> %s (%.0fs)" % (len(labels), X.shape[1], str(out_path), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
