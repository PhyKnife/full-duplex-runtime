#!/usr/bin/env python3
"""P7.2 语义离线对照：4090 本地 4B 生成 + Qwen API 裁判/云端参考（仅离线评估）。

两种对照：
- local_vs_cloud：本地 4B（可选 P5 LoRA）vs 云端 Qwen API 回复；Qwen API 生成云端参考 + 裁判。
- local_vs_lora：本地 4B base vs 本地 4B + P5 LoRA（同一模型开关 LoRA）；Qwen API 只做裁判。

安全/约束：
- API key 只从环境变量读（默认 DASHSCOPE_API_KEY），不打印、不写文件；
- 只用标准 OpenAI 兼容端点（默认 DashScope，可用 P5_QWEN_BASE 覆盖）；
- 只作离线对照，不进入 P7 在线路径；裁判与 Qwen 同厂，存在偏差风险；
- 默认 prompts 为仓库内合成数据（data/seed/p7_semantic_prompts.jsonl），不上传用户录音/真实会话。

用法（4090 + API，例）：
  export DASHSCOPE_API_KEY=...   # read -s 输入
  PYTHONPATH=.cache/vendor:. python3 tools/run_p7_semantic_eval.py \
    --compare local_vs_cloud \
    --model .cache/models/Qwen3-4B-Instruct-2507 \
    --metrics reports/p7_semantic_cloud_metrics.json \
    --report reports/p7_semantic_cloud_report.md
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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("USE_HUB_KERNELS", "0")

from train.p5.judge import JudgeClient  # noqa: E402
from train.p5.teacher_api import DEFAULT_QWEN_BASE, call_teacher  # noqa: E402
from tools.run_p5_heldout_eval import generate_reply  # noqa: E402

DEFAULT_SYSTEM = "你是全双工语音助手。回答简短（1-2 句），使用与用户相同的语言。"
PROMPTS_DEFAULT = ROOT / "data" / "seed" / "p7_semantic_prompts.jsonl"


def load_prompts(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            pid = p.get("prompt_id")
            msgs = p.get("messages")
            if not isinstance(pid, str) or not pid or pid in seen:
                raise ValueError("第 %d 行 prompt_id 非法/重复" % lineno)
            if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and m.get("role") and "content" in m for m in msgs):
                raise ValueError("第 %d 行 messages 非法" % lineno)
            seen.add(pid)
            rows.append(p)
    return rows


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ab_swap(seed: int, prompt_id: str) -> bool:
    """按 (seed, prompt_id) 确定性地决定 A/B 顺序，减少位置偏差。"""
    return random.Random("%s:%s" % (seed, prompt_id)).random() < 0.5


def winner_label(winner: str | None, swap: bool, left: str, right: str) -> str:
    """把裁判 A/B/Tie 转成 left/right 标签（A 位置在 swap=False 时为 left）。"""
    if winner == "Tie":
        return "tie"
    if winner == "A":
        return right if swap else left
    if winner == "B":
        return left if swap else right
    return "unknown"


def compute_stats(labels: list[str], target: str, opponent: str) -> dict[str, Any]:
    wins = sum(1 for x in labels if x == target)
    losses = sum(1 for x in labels if x == opponent)
    ties = sum(1 for x in labels if x == "tie")
    unknown = len(labels) - wins - losses - ties
    decided = wins + losses
    rate = (wins / decided) if decided else 0.0
    ci95 = 1.96 * math.sqrt(rate * (1.0 - rate) / decided) if decided else 0.0
    return {
        "n": len(labels),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "unknown": unknown,
        "decided": decided,
        "win_rate_excl_ties": rate,
        "ci95": ci95,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_messages(p: dict[str, Any], system_prompt: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt}] + [
        {"role": str(m["role"]), "content": str(m["content"])} for m in p["messages"]
    ]


def user_text_of(p: dict[str, Any]) -> str:
    for m in reversed(p.get("messages", [])):
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def generate_local(
    prompts: list[dict[str, Any]],
    args: argparse.Namespace,
    variants: list[str],
    out_dir: Path,
) -> dict[tuple[str, str], str]:
    """在本地 4B（可挂 P5 LoRA）生成回复并缓存；variants = base/lora 或 local。"""
    path = out_dir / "local_outputs.jsonl"
    existing = {(r.get("prompt_id"), r.get("variant")): r for r in _read_jsonl(path)}
    adapter_sha = file_sha256(args.adapter) if args.adapter and Path(args.adapter).exists() else None
    # 只有缺失或缓存参数不匹配的样本才加载模型
    need = []
    for p in prompts:
        for variant in variants:
            rec = existing.get((p["prompt_id"], variant))
            if not (rec and rec.get("model") == str(args.model) and rec.get("adapter_sha256") == adapter_sha
                    and rec.get("max_new_tokens") == args.max_new_tokens and rec.get("system_prompt") == args.system_prompt):
                need.append((p, variant))
    if not need:
        print("本地生成缓存命中 %d 条" % (len(prompts) * len(variants)), flush=True)
        return {(k[0], k[1]): r.get("reply", "") for k, r in existing.items()}
    if args.adapter and not Path(args.adapter).exists():
        raise SystemExit("缺少 LoRA adapter: %s" % args.adapter)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train.p5.lora import load_adapter, set_lora_enabled

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA 不可用；4090 上请确认驱动/torch；本地可用 --device cpu --allow-cpu（慢）")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(args.model), dtype=dtype, local_files_only=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(args.model), torch_dtype=dtype, local_files_only=True)
    if args.adapter:
        load_adapter(model, args.adapter)
    model.to(device)
    model.eval()
    for i, (p, variant) in enumerate(need):
        if args.adapter:
            # local_vs_lora: base 关闭 LoRA / lora 开启；local_vs_cloud: local 使用 adapter（若提供）
            set_lora_enabled(model, variant != "base")
        reply = generate_reply(tokenizer, model, device, torch, build_messages(p, args.system_prompt), args.max_new_tokens)
        rec = {
            "prompt_id": p["prompt_id"], "variant": variant, "model": str(args.model),
            "adapter_sha256": adapter_sha, "max_new_tokens": args.max_new_tokens,
            "system_prompt": args.system_prompt, "reply": reply,
        }
        existing[(p["prompt_id"], variant)] = rec
        _append_jsonl(path, rec)
        if (i + 1) % 5 == 0 or (i + 1) == len(need):
            print("  本地生成进度 %d/%d" % (i + 1, len(need)), flush=True)
    return {(k[0], k[1]): r.get("reply", "") for k, r in existing.items()}


def generate_cloud(prompts: list[dict[str, Any]], args: argparse.Namespace, out_dir: Path) -> dict[str, str]:
    path = out_dir / "cloud_outputs.jsonl"
    existing = {r.get("prompt_id"): r for r in _read_jsonl(path)}
    base_url = args.cloud_base or os.environ.get("P5_QWEN_BASE", DEFAULT_QWEN_BASE)
    model = args.cloud_model or os.environ.get("P5_QWEN_MODEL", "qwen3.8-max")
    key = os.environ.get(args.cloud_key_env, "")
    need = [p for p in prompts if not (p["prompt_id"] in existing and existing[p["prompt_id"]].get("model") == model
                                       and existing[p["prompt_id"]].get("base_url") == base_url
                                       and existing[p["prompt_id"]].get("max_tokens") == args.cloud_max_tokens)]
    if need and not key:
        raise SystemExit("缺少云端生成 key 环境变量: %s（用 read -s 输入，不要写进仓库）" % args.cloud_key_env)
    for i, p in enumerate(need):
        res = call_teacher(base_url, key, model, build_messages(p, args.system_prompt),
                           temperature=0.0, max_tokens=args.cloud_max_tokens, timeout=120.0, retries=2)
        rec = {
            "prompt_id": p["prompt_id"], "reply": str(res.get("content") or "").strip(),
            "model": model, "base_url": base_url, "max_tokens": args.cloud_max_tokens,
            "system_prompt": args.system_prompt, "latency_ms": res.get("latency_ms"),
        }
        existing[p["prompt_id"]] = rec
        _append_jsonl(path, rec)
        if (i + 1) % 5 == 0 or (i + 1) == len(need):
            print("  云端生成进度 %d/%d" % (i + 1, len(need)), flush=True)
    return {k: r.get("reply", "") for k, r in existing.items()}


def judge_pairs(
    prompts: list[dict[str, Any]],
    args: argparse.Namespace,
    left: dict[str, str],
    right: dict[str, str],
    left_label: str,
    right_label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.skip_judge:
        return [], {"skipped": True}
    key = os.environ.get(args.judge_key_env, "")
    if not key:
        raise SystemExit("缺少裁判 key 环境变量: %s（用 read -s 输入，不要写进仓库）" % args.judge_key_env)
    base_url = args.judge_base or os.environ.get("P5_JUDGE_BASE") or os.environ.get("P5_QWEN_BASE", DEFAULT_QWEN_BASE)
    model = args.judge_model or os.environ.get("P5_JUDGE_MODEL", "qwen3.8-flash")
    judge = JudgeClient(base_url, key, model, cache_path=args.judge_cache, max_tokens=args.judge_max_tokens)
    rows: list[dict[str, Any]] = []
    for p in prompts:
        pid = p["prompt_id"]
        l_reply, r_reply = left.get(pid, ""), right.get(pid, "")
        swap = ab_swap(args.seed, pid)
        resp_a = r_reply if swap else l_reply
        resp_b = l_reply if swap else r_reply
        out = judge.pairwise_winner(user_text_of(p), resp_a, resp_b)
        winner = out.get("winner")
        label = winner_label(winner, swap, left_label, right_label)
        rows.append({
            "prompt_id": pid, "language": p.get("language"), "winner": label,
            "raw_winner": winner, "swapped": swap, "judge_error": out.get("error"),
            "left": l_reply, "right": r_reply,
        })
        if len(rows) % 10 == 0:
            print("  裁判进度 %d/%d" % (len(rows), len(prompts)), flush=True)
    stats = compute_stats([r["winner"] for r in rows], left_label, right_label)
    return rows, {"judge_model": model, "judge_base": base_url, "stats": stats}


def render_report(metrics: dict[str, Any]) -> str:
    stats = metrics["stats"]
    lines = ["# P7.2 4B 语义离线对照（Qwen API 裁判%s）" % (
        " + 云端参考" if metrics["compare"] == "local_vs_cloud" else ""), ""]
    lines.append("> 生成：%s；对照：`%s`；prompts=%d；**仅离线评估，不进入 P7 在线路径，不是 P7.2 本地门禁数字**。"
                 % (metrics["created_at"], metrics["compare"], metrics["n_prompts"]))
    lines.append("> 说明：prompts 来自 `data/seed/p7_semantic_prompts.jsonl`（合成数据，不上传真实录音/会话）；"
                 "本地生成在 4090 上运行；云端参考/裁判走标准 OpenAI 兼容 API。裁判与 Qwen 同厂，存在偏差风险；"
                 "样本量小、单次 greedy，结论只作方向性参考，不据此做架构决策。")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 对照 | %s |" % metrics["compare"])
    lines.append("| 本地模型 | %s |" % metrics["model"])
    lines.append("| P5 LoRA adapter | %s |" % (metrics.get("adapter") or "未使用"))
    lines.append("| 本地 max_new_tokens | %d |" % metrics["max_new_tokens"])
    if metrics.get("cloud_model"):
        lines.append("| 云端参考模型 | %s（%s） |" % (metrics["cloud_model"], metrics.get("cloud_base")))
    lines.append("| 裁判模型 | %s |" % (metrics.get("judge_model") or "未运行"))
    lines.append("")
    lines.append("## 结果")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| n | %d |" % stats["n"])
    lines.append("| %s 胜 | %d |" % (metrics["target_label"], stats["wins"]))
    lines.append("| %s 胜 | %d |" % (metrics["opponent_label"], stats["losses"]))
    lines.append("| 平 | %d |" % stats["ties"])
    lines.append("| 未知/裁判失败 | %d |" % stats["unknown"])
    lines.append("| 胜率（不含平/未知） | %.3f ± %.3f（95%% CI，n=%d） |" % (
        stats["win_rate_excl_ties"], stats["ci95"], stats["decided"]))
    lines.append("")
    if metrics.get("samples"):
        lines.append("## 样例（前 5 条，截断）")
        lines.append("")
        for s in metrics["samples"]:
            lines.append("- `%s`：winner=%s（swapped=%s）" % (s["prompt_id"], s["winner"], s["swapped"]))
            lines.append("  - user: %s" % str(s.get("user") or "")[:120])
            lines.append("  - A/left: %s" % str(s.get("left") or "")[:200])
            lines.append("  - B/right: %s" % str(s.get("right") or "")[:200])
        lines.append("")
    lines.append("## 边界与后续")
    lines.append("")
    lines.append("- 仅用于 P7.2 语义方向性对照；不替代 P7.1 人工验收，不替代 P7.2 本地 4B 延迟/对齐门禁。")
    lines.append("- 若比较本地 4B 与云端 Qwen：云端模型能力/延迟/隐私与本地 4B 不同，不能把云端结果当成本地 4B 达标证明；")
    lines.append("- 如需 LoRA 对比，请确认 `.cache/p5/lora_adapter.pt` 存在且与 Qwen3-4B 基座匹配（P5 adapter 格式 `p5-lora-v0.1`）。")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7.2 4B 语义离线对照（4090 生成 + Qwen API 裁判/参考）")
    ap.add_argument("--compare", choices=["local_vs_cloud", "local_vs_lora"], default="local_vs_cloud")
    ap.add_argument("--prompts", default=str(PROMPTS_DEFAULT))
    ap.add_argument("--out-dir", default=str(ROOT / ".cache" / "p7" / "semantic_eval"))
    ap.add_argument("--model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter", default="", help="可选 P5 LoRA adapter（local_vs_lora 必需；local_vs_cloud 可选）")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--system-prompt", default=DEFAULT_SYSTEM)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 条 prompt（0=全部）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-judge", action="store_true", help="只生成本地输出，不调用裁判 API（本地测试用）")
    ap.add_argument("--dry-run", action="store_true", help="只读取 prompts 并打印数量，不加载模型/API")
    ap.add_argument("--cloud-base", default="")
    ap.add_argument("--cloud-model", default="")
    ap.add_argument("--cloud-key-env", default="DASHSCOPE_API_KEY")
    ap.add_argument("--cloud-max-tokens", type=int, default=128)
    ap.add_argument("--judge-base", default="")
    ap.add_argument("--judge-model", default="")
    ap.add_argument("--judge-key-env", default="DASHSCOPE_API_KEY")
    ap.add_argument("--judge-cache", default=str(ROOT / ".cache" / "p7" / "semantic_judge_cache.jsonl"))
    ap.add_argument("--judge-max-tokens", type=int, default=200)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    prompts = load_prompts(args.prompts)
    if args.limit and args.limit > 0:
        prompts = prompts[: args.limit]
    if args.dry_run:
        print("prompts=%d: %s" % (len(prompts), ", ".join(p["prompt_id"] for p in prompts)))
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.compare == "local_vs_lora":
        if not args.adapter:
            raise SystemExit("local_vs_lora 需要 --adapter")
        variants = ["base", "lora"]
    else:
        variants = ["local"]
    local = generate_local(prompts, args, variants, out_dir)
    cloud: dict[str, str] = {}
    if args.compare == "local_vs_cloud":
        try:
            cloud = generate_cloud(prompts, args, out_dir)
        except SystemExit:
            if args.skip_judge:
                cloud = {}
            else:
                raise
    if args.compare == "local_vs_lora":
        left = {p["prompt_id"]: local.get((p["prompt_id"], "base"), "") for p in prompts}
        right = {p["prompt_id"]: local.get((p["prompt_id"], "lora"), "") for p in prompts}
        left_label, right_label, target_label, opponent_label = "base", "lora", "lora", "base"
    else:
        left = {p["prompt_id"]: local.get((p["prompt_id"], "local"), "") for p in prompts}
        right = {p["prompt_id"]: cloud.get(p["prompt_id"], "") for p in prompts}
        left_label, right_label, target_label, opponent_label = "local", "cloud", "local", "cloud"
    rows, judge_meta = judge_pairs(prompts, args, left, right, left_label, right_label)
    stats = judge_meta.get("stats") or {
        "n": len(prompts), "wins": 0, "losses": 0, "ties": 0, "unknown": len(prompts),
        "decided": 0, "win_rate_excl_ties": 0.0, "ci95": 0.0,
    }
    target_stats = compute_stats([r["winner"] for r in rows], target_label, opponent_label) if rows else stats
    # 报告统一用 target（lora/local）视角统计
    samples = []
    for r in rows[:5]:
        user = next((m.get("content") for p in prompts if p["prompt_id"] == r["prompt_id"]
                     for m in reversed(p["messages"]) if m.get("role") == "user"), "")
        samples.append({"prompt_id": r["prompt_id"], "winner": r["winner"], "swapped": r["swapped"],
                        "user": user, "left": r["left"], "right": r["right"]})
    metrics = {
        "suite": "p7-semantic-eval-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compare": args.compare,
        "n_prompts": len(prompts),
        "prompts_path": str(args.prompts),
        "prompts_sha256": file_sha256(args.prompts),
        "model": str(args.model),
        "adapter": args.adapter or None,
        "adapter_sha256": (file_sha256(args.adapter) if args.adapter and Path(args.adapter).exists() else None),
        "max_new_tokens": args.max_new_tokens,
        "cloud_model": (args.cloud_model or os.environ.get("P5_QWEN_MODEL", "qwen3.8-max")) if args.compare == "local_vs_cloud" else None,
        "cloud_base": (args.cloud_base or os.environ.get("P5_QWEN_BASE", DEFAULT_QWEN_BASE)) if args.compare == "local_vs_cloud" else None,
        "judge_model": judge_meta.get("judge_model"),
        "judge_base": judge_meta.get("judge_base"),
        "target_label": target_label,
        "opponent_label": opponent_label,
        "stats": target_stats,
        "stats_all": judge_meta,
        "samples": samples,
        "seed": args.seed,
        "judge_skipped": bool(args.skip_judge),
    }
    text = render_report(metrics)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("语义对照 %s: n=%d %s胜=%d %s胜=%d 平=%d 胜率=%.3f±%.3f" % (
        args.compare, target_stats["n"], target_label, target_stats["wins"],
        opponent_label, target_stats["losses"], target_stats["ties"],
        target_stats["win_rate_excl_ties"], target_stats["ci95"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
