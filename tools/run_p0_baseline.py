"""P0：基座通用能力基线（MMLU + GSM8K），用于灾难性遗忘监控。

用法（GPU 上，见 docs/P0.md）：
  PYTHONPATH=.cache/vendor python3 tools/run_p0_baseline.py \
      --model .cache/models/Qwen3-4B-Instruct-2507 \
      --mmlu-n 0 --gsm8k-n 200 \
      --report reports/p0_base_baseline.md \
      --metrics reports/p0_base_baseline_metrics.json

微调后对照：
  ... --compare reports/p0_base_baseline_metrics.json \
      --report reports/p5_semantic_compare.md --metrics reports/p5_semantic_compare_metrics.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import ssl
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 禁用 transformers 5.x 的 Hub kernels（否则会联网拉 kernels-community/rotary）
os.environ.setdefault("USE_HUB_KERNELS", "0")

SUITE = "p0-base-capability-v1"
MMLU_TEMPLATE = "p0-mmlu-zero-shot-v1"
GSM8K_TEMPLATE = "p0-gsm8k-zero-shot-cot-v1"
MMLU_URLS = [
    "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet",
    "https://hf-mirror.com/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet",
]
GSM8K_SOURCES = [
    ("parquet", [
        "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
        "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
    ]),
    ("jsonl", [
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "https://cdn.jsdelivr.net/gh/openai/grade-school-math@master/grade_school_math/data/test.jsonl",
        "https://github.com/openai/grade-school-math/raw/master/grade_school_math/data/test.jsonl",
    ]),
]
MMLU_OPTIONS = ("A", "B", "C", "D")
MMLU_SYSTEM = "You are a knowledgeable assistant. Answer multiple-choice questions with a single letter."
GSM8K_SYSTEM = (
    "You are a helpful math assistant. Solve the problem step by step. "
    "At the end, write the final answer on its own line as: #### <number>"
)


# ---------------------------------------------------------------------------
# 纯函数（可单测）
# ---------------------------------------------------------------------------


def build_mmlu_prompt(question: str, choices: list[str]) -> str:
    lines = ["Question: " + str(question).strip()]
    for letter, choice in zip(MMLU_OPTIONS, choices):
        lines.append("%s. %s" % (letter, str(choice).strip()))
    lines.append("Answer with the letter of the correct option (A, B, C, or D).")
    return "\n".join(lines)


def build_gsm8k_prompt(question: str) -> str:
    return (
        str(question).strip()
        + "\n\nSolve step by step, then give the final answer after ####."
    )


def render_chat(tokenizer, system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return system + "\n\n" + user + "\n\nAnswer:"


def normalize_answer(answer) -> int:
    """MMLU 金标：int（0-3）或字符串（A-D / 0-3）。"""
    if isinstance(answer, bool):
        raise ValueError("bad MMLU answer: bool")
    if isinstance(answer, int):
        v = answer
    else:
        s = str(answer).strip().upper()
        if s in ("A", "B", "C", "D"):
            v = ord(s) - ord("A")
        else:
            v = int(s)
    if not (0 <= v <= 3):
        raise ValueError("bad MMLU answer: %r" % (answer,))
    return v


def parse_gold_answer(answer: str) -> str:
    """GSM8K 金标形如 '... #### 123'；取最后一段并去逗号。"""
    text = str(answer or "").strip()
    if "####" in text:
        text = text.split("####")[-1]
    return text.strip().replace(",", "")


def extract_final_number(text: str) -> str | None:
    """取生成文本里的最终数字：优先 #### 后，否则最后一个数字。"""
    text = str(text or "")
    m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    candidate = m.group(1) if m else None
    if candidate is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        candidate = nums[-1] if nums else None
    if candidate is None:
        return None
    return candidate.replace(",", "")


def same_number(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except (TypeError, ValueError):
        return str(pred).strip() == str(gold).strip()


def count_truncated(rows: list[list[int]], eos_token_id: int) -> int:
    """生成序列里没有 eos 即视为被 max_new_tokens 截断（padding 不算截断）。"""
    return sum(1 for row in rows if eos_token_id not in row)


def sample_indices(n_total: int, n: int, seed: int = 0) -> list[int]:
    """固定 seed 随机抽 n 题（n<=0 或 n>=n_total 取全量），按原始顺序返回。"""
    if n <= 0 or n >= n_total:
        return list(range(n_total))
    return sorted(random.Random(seed).sample(range(n_total), n))


def accuracy_stats(correct: list[bool]) -> dict:
    n = len(correct)
    k = sum(1 for c in correct if c)
    acc = (k / n) if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n else 0.0
    return {
        "n": n,
        "correct": k,
        "accuracy": acc,
        "se": se,
        "ci95": 1.96 * se,
    }


def compare_scores(current: dict, baseline: dict, gate: float = 0.98) -> dict:
    out = {"gate": gate, "axes": {}, "passed": True}
    for axis in ("mmlu", "gsm8k"):
        if axis not in current or axis not in baseline:
            continue
        ca = float(current[axis].get("accuracy", 0.0))
        ba = float(baseline[axis].get("accuracy", 0.0))
        ratio = (ca / ba) if ba > 0 else 0.0
        ok = ratio >= gate
        out["axes"][axis] = {
            "baseline_accuracy": ba,
            "current_accuracy": ca,
            "ratio": ratio,
            "passed": ok,
        }
        out["passed"] = out["passed"] and ok
    return out


# ---------------------------------------------------------------------------
# 数据下载与读取
# ---------------------------------------------------------------------------


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        return urllib.request.urlopen(req, timeout=60)
    except Exception as exc:
        if "CERTIFICATE" in str(exc).upper() or isinstance(exc, ssl.SSLError):
            return urllib.request.urlopen(req, timeout=60, context=ssl._create_unverified_context())
        raise


def _validate_parquet(path: Path) -> None:
    import pyarrow.parquet as pq

    pq.read_metadata(path)


def _validate_jsonl(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        line = f.readline().strip()
    if not line:
        raise ValueError("empty jsonl")
    json.loads(line)


def download_file(urls: list[str], dest: Path, validate=None, attempts: int = 1) -> Path:
    """下载到 dest；已有非空文件直接复用；多 URL 与多轮尝试。"""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for _attempt in range(max(1, attempts)):
        for url in urls:
            try:
                print("downloading " + url, flush=True)
                with _open(url) as r, open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                if tmp.stat().st_size <= 0:
                    last = "empty file"
                    continue
                if validate is not None:
                    validate(tmp)
                tmp.replace(dest)
                return dest
            except Exception as exc:  # 换镜像/重试
                last = exc
                print("failed: %s -> %s" % (url, exc), flush=True)
        time.sleep(1.0)
    raise RuntimeError("download failed for %s: %s" % (dest, last))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def load_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_mmlu(data_dir: Path) -> tuple[list[dict], dict]:
    path = download_file(MMLU_URLS, data_dir / "mmlu_test.parquet",
                         validate=_validate_parquet)
    rows = load_parquet_rows(path)
    meta = {
        "source": "cais/mmlu", "license": "MIT", "split": "all/test",
        "format": "parquet", "n_total": len(rows), "sha256": sha256_file(path),
    }
    return rows, meta


def ensure_gsm8k(data_dir: Path) -> tuple[list[dict], dict]:
    """GSM8K：先试 HF/hf-mirror 的 parquet，再回退 GitHub 原始 JSONL（均 MIT）。"""
    errors: list[str] = []
    for fmt, urls in GSM8K_SOURCES:
        dest = data_dir / ("gsm8k_test.parquet" if fmt == "parquet" else "gsm8k_test.jsonl")
        try:
            if fmt == "parquet":
                path = download_file(urls, dest, validate=_validate_parquet)
                rows = load_parquet_rows(path)
                source = "openai/gsm8k (parquet)"
            else:
                path = download_file(urls, dest, validate=_validate_jsonl)
                rows = load_jsonl_rows(path)
                source = "openai/grade-school-math (github jsonl)"
            meta = {
                "source": source, "license": "MIT", "split": "test",
                "format": fmt, "n_total": len(rows), "sha256": sha256_file(path),
            }
            return rows, meta
        except Exception as exc:
            errors.append("%s: %s" % (fmt, exc))
            print("gsm8k source %s failed: %s" % (fmt, exc), flush=True)
    raise RuntimeError("GSM8K download failed from all sources: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# 模型与评测
# ---------------------------------------------------------------------------


def load_model(model_path: str, dtype_name: str, device_arg: str, allow_cpu: bool,
               lora_adapter: str = ""):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    if lora_adapter:
        from train.p5.lora import load_adapter
        load_adapter(model, lora_adapter)
        print("loaded LoRA adapter:", lora_adapter, flush=True)
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用；检查驱动/环境，或加 --device cpu --allow-cpu 冒烟")
    if device == "cpu" and not allow_cpu and device_arg == "cuda":
        raise SystemExit("CUDA 不可用")
    model.to(device)
    model.eval()
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else ""
    return model, tokenizer, device, gpu, torch


def option_token_ids(tokenizer, options=MMLU_OPTIONS) -> list[int]:
    ids: list[int] = []
    for letter in options:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        if len(toks) != 1:
            toks = tokenizer.encode(" " + letter, add_special_tokens=False)
        ids.append(int(toks[-1]))
    return ids


def _last_logits(model, device, torch, input_ids, attention_mask):
    with torch.no_grad():
        try:
            out = model(
                input_ids=input_ids, attention_mask=attention_mask,
                use_cache=False, logits_to_keep=1,
            )
        except TypeError:
            try:
                out = model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    use_cache=False, num_logits_to_keep=1,
                )
            except TypeError:
                out = model(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                )
        return out.logits[:, -1, :]


def eval_mmlu(model, tokenizer, rows: list[dict], cand_ids: list[int],
              batch_size: int, device: str, torch, n: int = 0, seed: int = 0) -> dict:
    t0 = time.time()
    indices = sample_indices(len(rows), n, seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded: list[tuple[int, list[int]]] = []
    for i in indices:
        r = rows[i]
        text = render_chat(tokenizer, MMLU_SYSTEM, build_mmlu_prompt(r["question"], list(r["choices"])))
        encoded.append((i, tokenizer.encode(text, add_special_tokens=False)))
    correct: list[bool] = []
    per_subject: dict[str, list[bool]] = {}
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start:start + batch_size]
        maxlen = max(len(ids) for _, ids in batch)
        input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for j, (_, ids) in enumerate(batch):
            input_ids[j, maxlen - len(ids):] = torch.tensor(ids, dtype=torch.long)
            attn[j, maxlen - len(ids):] = 1
        logits = _last_logits(model, device, torch, input_ids.to(device), attn.to(device))
        scores = logits[:, cand_ids]
        pred = scores.argmax(dim=-1).tolist()
        for (i, _), p in zip(batch, pred):
            gold = normalize_answer(rows[i]["answer"])
            ok = int(p) == int(gold)
            correct.append(ok)
            per_subject.setdefault(str(rows[i].get("subject", "unknown")), []).append(ok)
        if (start // batch_size) % 50 == 0:
            print("  mmlu %d/%d" % (min(start + batch_size, len(encoded)), len(encoded)), flush=True)
    stats = accuracy_stats(correct)
    stats["macro_by_subject"] = (
        sum(sum(v) / len(v) for v in per_subject.values() if v) / max(1, len([v for v in per_subject.values() if v]))
    )
    stats["per_subject"] = {
        k: accuracy_stats(v) for k, v in sorted(per_subject.items())
    }
    stats["protocol"] = "logprob over A/B/C/D candidate tokens; 0-shot"
    stats["runtime_s"] = time.time() - t0
    return stats


def eval_gsm8k(model, tokenizer, rows: list[dict], batch_size: int, max_new: int,
               device: str, torch, n: int = 0, seed: int = 0) -> dict:
    t0 = time.time()
    indices = sample_indices(len(rows), n, seed)
    prompts: list[str] = []
    golds: list[str] = []
    for i in indices:
        r = rows[i]
        prompts.append(render_chat(tokenizer, GSM8K_SYSTEM, build_gsm8k_prompt(r["question"])))
        golds.append(parse_gold_answer(r["answer"]))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    correct: list[bool] = []
    extraction_failures = 0
    truncated = 0
    samples: list[dict] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=False,
                        add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new, do_sample=False, num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for j, text in enumerate(texts):
            gi = start + j
            pred = extract_final_number(text)
            ok = same_number(pred, golds[gi])
            correct.append(ok)
            if pred is None:
                extraction_failures += 1
            if tokenizer.eos_token_id not in gen[j].tolist():
                truncated += 1
            if len(samples) < 10:
                samples.append({
                    "index": int(indices[gi]),
                    "gold": golds[gi],
                    "pred": pred,
                    "correct": bool(ok),
                    "output_tail": text[-200:],
                })
        print("  gsm8k %d/%d" % (min(start + batch_size, len(prompts)), len(prompts)), flush=True)
    stats = accuracy_stats(correct)
    stats.update({
        "protocol": "0-shot CoT greedy; max_new_tokens=%d; numbers matched exactly" % max_new,
        "max_new_tokens": int(max_new),
        "extraction_failures": int(extraction_failures),
        "truncated": int(truncated),
        "samples": samples,
        "runtime_s": time.time() - t0,
    })
    return stats


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def write_report(args, metrics: dict) -> None:
    lines: list[str] = []
    lines.append("# P0 基座通用能力基线（灾难性遗忘监控）")
    lines.append("")
    lines.append("> 口径见 docs/P0.md；suite=%s。用于 P5 蒸馏 / 后续 LoRA 微调后的语义退化对照。" % SUITE)
    lines.append("")
    lines.append("## 环境")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 模型 | %s%s |" % (
        metrics.get("model_name", metrics.get("model")),
        (" + LoRA adapter（sha256 %s…）" % (metrics.get("lora_adapter_sha256") or "")[:16])
        if metrics.get("lora_adapter") else ""))
    lines.append("| 设备 / dtype | %s / %s%s |" % (
        metrics.get("device"), metrics.get("dtype"),
        ("（%s）" % metrics["gpu"]) if metrics.get("gpu") else ""))
    lines.append("| torch / transformers | %s / %s |" % (metrics.get("torch"), metrics.get("transformers")))
    lines.append("| 时间（UTC） | %s |" % metrics.get("created_at"))
    lines.append("| seed | %d |" % metrics.get("seed", 0))
    lines.append("")
    lines.append("## 结果")
    lines.append("")
    lines.append("| 轴 | 数据 | n | 准确率 | 95% CI | 说明 |")
    lines.append("|---|---|---|---|---|---|")
    ds = metrics.get("datasets", {})
    if "mmlu" in metrics.get("scores", {}):
        m = metrics["scores"]["mmlu"]
        lines.append("| 知识（MMLU） | cais/mmlu test（%s） | %d | %s | ±%.2fpp | 按学科 macro %s；4 选 1 logprob |" % (
            ds.get("mmlu", {}).get("license", "?"), m["n"], pct(m["accuracy"]),
            100.0 * m["ci95"], pct(m.get("macro_by_subject", 0.0))))
    if "gsm8k" in metrics.get("scores", {}):
        g = metrics["scores"]["gsm8k"]
        lines.append("| 数学（GSM8K） | openai/gsm8k test（%s） | %d | %s | ±%.2fpp | 0-shot CoT greedy，max_new=%s；截断 %d，抽数失败 %d |" % (
            ds.get("gsm8k", {}).get("license", "?"), g["n"], pct(g["accuracy"]),
            100.0 * g["ci95"], g.get("max_new_tokens", "-"), g.get("truncated", 0),
            g.get("extraction_failures", 0)))
    missing = [a for a in ("mmlu", "gsm8k") if a not in metrics.get("scores", {})]
    if missing:
        lines.append("")
        lines.append("- **未完成轴**：%s（数据不可用或未运行；补齐后可 `--resume` 续跑）。" % ", ".join(missing))
    lines.append("")
    lines.append("- 数据文件 sha256：" + "；".join(
        "%s=%s" % (k, (v.get("sha256") or "")[:16]) for k, v in ds.items()) + "（完整值见 metrics JSON）")
    lines.append("- 样本量分辨力：CI 以实测 p 计算；MMLU 全量 n=14,042（p≈0.7 时约 ±0.8pp）；GSM8K n=200（p≈0.92 时约 ±3.8pp，粗筛；正式对照可 GSM8K_N=0 跑全量 1,319）。")
    lines.append("- 判分模板：%s / %s。" % (MMLU_TEMPLATE, GSM8K_TEMPLATE))
    lines.append("")

    compare = metrics.get("compare")
    if compare:
        lines.append("## 相对基线的语义门禁（≥ %.2f×）" % compare.get("gate", 0.98))
        lines.append("")
        lines.append("| 轴 | 基线 | 当前 | ratio | 判定 |")
        lines.append("|---|---|---|---|---|")
        for axis, r in compare.get("axes", {}).items():
            lines.append("| %s | %s | %s | %.4f | %s |" % (
                axis, pct(r["baseline_accuracy"]), pct(r["current_accuracy"]),
                r["ratio"], "通过" if r["passed"] else "未通过"))
        lines.append("")
        lines.append("- 总体判定：**%s**" % ("通过" if compare.get("passed") else "未通过"))
        lines.append("")

    lines.append("## 限制")
    lines.append("")
    lines.append("- 0-shot、单一 prompt 模板；未用 lm-eval 等标准 harness，数值可与公开榜单不同，**只用同一脚本前后对照**。")
    lines.append("- 只覆盖知识/数学两轴；未覆盖指令遵循、安全、中文、长上下文。")
    lines.append("- 基座尚未微调；本基线不代表时机头或语音链路能力。")
    lines.append("- 数据许可：MMLU / GSM8K 均为 MIT；原始 parquet 不入库（下载到 `.cache/p0_data/`）。")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("bash scripts/run_p0_baseline.sh")
    lines.append("bash scripts/push_results.sh")
    lines.append("```")
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 基座通用能力基线（MMLU + GSM8K）")
    ap.add_argument("--model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--mmlu-n", type=int, default=0, help="MMLU 抽题数；0=全量 14042")
    ap.add_argument("--gsm8k-n", type=int, default=200, help="GSM8K 抽题数；0=全量 1319")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gsm8k-batch-size", type=int, default=8)
    ap.add_argument("--gsm8k-max-new", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=str(ROOT / ".cache" / "p0_data"))
    ap.add_argument("--skip-mmlu", action="store_true")
    ap.add_argument("--skip-gsm8k", action="store_true")
    ap.add_argument("--allow-missing-axis", action="store_true",
                    help="某一轴数据下载失败时跳过该轴继续（报告会标注缺失）")
    ap.add_argument("--resume", action="store_true",
                    help="复用已有 --metrics 中已完成的轴，只补跑缺失轴")
    ap.add_argument("--redo-axis", default="",
                    help="与 --resume 配合：忽略已有结果并重跑指定轴（逗号分隔，如 gsm8k）")
    ap.add_argument("--compare", default="", help="基线 metrics JSON，用于 ≥0.98× 语义门禁比较")
    ap.add_argument("--lora-adapter", default="", help="可选：P5 LoRA adapter 路径（base 权重不改）")
    ap.add_argument("--report", default=str(ROOT / "reports" / "p0_base_baseline.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p0_base_baseline_metrics.json"))
    args = ap.parse_args(argv)

    t_start = time.time()
    data_dir = Path(args.data_dir)

    # ---- 1) 先下载所有需要的数据（网络失败不浪费 GPU 计算）----
    resume: dict = {}
    if args.resume and Path(args.metrics).exists():
        resume = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
        if resume.get("model_name") != Path(args.model).name:
            raise SystemExit("--resume 的 metrics 模型名不一致：%s vs %s" % (
                resume.get("model_name"), Path(args.model).name))
        print("resume：已有轴 %s" % list(resume.get("scores", {}).keys()), flush=True)
    for axis in [a.strip() for a in args.redo_axis.split(",") if a.strip()]:
        resume.get("scores", {}).pop(axis, None)
        resume.get("datasets", {}).pop(axis, None)
        print("redo axis：%s（忽略已有结果，将重跑）" % axis, flush=True)
    done_axes = set(resume.get("scores", {}).keys())
    rows_mmlu = None
    rows_gsm = None
    datasets: dict = {}
    if not args.skip_mmlu and "mmlu" not in done_axes:
        rows_mmlu, datasets["mmlu"] = ensure_mmlu(data_dir)
        print("MMLU 数据就绪：n_total=%d" % len(rows_mmlu), flush=True)
    if not args.skip_gsm8k and "gsm8k" not in done_axes:
        try:
            rows_gsm, datasets["gsm8k"] = ensure_gsm8k(data_dir)
            print("GSM8K 数据就绪：n_total=%d" % len(rows_gsm), flush=True)
        except Exception as exc:
            if not args.allow_missing_axis:
                raise
            print("WARN: GSM8K 数据不可用，跳过该轴：%s" % exc, flush=True)

    import torch
    import transformers

    device_for_load = args.device
    gpu = ""
    model, tokenizer, device, gpu, torch = load_model(
        args.model, args.dtype, device_for_load, args.allow_cpu, args.lora_adapter)
    print("模型已加载: device=%s gpu=%s dtype=%s" % (device, gpu, args.dtype), flush=True)

    metrics: dict = {
        "suite": SUITE,
        "model": args.model,
        "model_name": Path(args.model).name,
        "device": device,
        "gpu": gpu,
        "dtype": args.dtype,
        "torch": getattr(torch, "__version__", "?"),
        "transformers": getattr(transformers, "__version__", "?"),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "templates": {"mmlu": MMLU_TEMPLATE, "gsm8k": GSM8K_TEMPLATE},
        "datasets": {**resume.get("datasets", {}), **datasets},
        "scores": dict(resume.get("scores", {})),
        "limits": {"mmlu_n": args.mmlu_n, "gsm8k_n": args.gsm8k_n},
        "lora_adapter": args.lora_adapter or None,
        "lora_adapter_sha256": (
            hashlib.sha256(Path(args.lora_adapter).read_bytes()).hexdigest()
            if args.lora_adapter and Path(args.lora_adapter).exists() else None
        ),
    }

    def save_outputs() -> None:
        metrics["runtime_s"] = time.time() - t_start
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_report(args, metrics)

    if rows_mmlu is not None:
        cand_ids = option_token_ids(tokenizer)
        print("MMLU n_total=%d, 评测 %s 题, option token ids=%s" % (
            len(rows_mmlu), ("全量" if args.mmlu_n <= 0 else args.mmlu_n), cand_ids), flush=True)
        metrics["scores"]["mmlu"] = eval_mmlu(
            model, tokenizer, rows_mmlu, cand_ids, args.batch_size, device, torch,
            n=args.mmlu_n, seed=args.seed)
        save_outputs()

    if rows_gsm is not None:
        print("GSM8K n_total=%d, 评测 %s 题, max_new=%d" % (
            len(rows_gsm), ("全量" if args.gsm8k_n <= 0 else args.gsm8k_n),
            args.gsm8k_max_new), flush=True)
        metrics["scores"]["gsm8k"] = eval_gsm8k(
            model, tokenizer, rows_gsm, args.gsm8k_batch_size, args.gsm8k_max_new,
            device, torch, n=args.gsm8k_n, seed=args.seed)
        save_outputs()

    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        base_scores = baseline.get("scores", baseline)
        metrics["compare"] = compare_scores(metrics["scores"], base_scores)
        metrics["baseline_path"] = args.compare

    save_outputs()

    print("=" * 60)
    for axis, s in metrics["scores"].items():
        print("%-5s n=%-6d acc=%.4f ±%.4f (95%% CI)" % (
            axis, s["n"], s["accuracy"], s["ci95"]))
    for axis in ("mmlu", "gsm8k"):
        if axis not in metrics["scores"]:
            print("%-5s 缺失（该轴未运行/数据不可用）" % axis)
    if metrics.get("compare"):
        print("compare:", json.dumps(metrics["compare"], ensure_ascii=False))
    print("report ->", args.report)
    print("metrics ->", args.metrics)
    print("elapsed %.1fs" % metrics["runtime_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
