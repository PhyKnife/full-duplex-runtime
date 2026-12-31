"""P5：构建 pilot prompt 集（对话域 InteractSpeech train + 知识域 MMLU validation + 数学域 GSM8K train）。

用法（本地/主机均可，需网络下载 MMLU validation 与 GSM8K train，均 MIT）：
  PYTHONPATH=.cache/vendor python3 tools/run_p5_build_prompts.py \
      --dialogues 100 --knowledge 100 --out .cache/p5/prompts.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train.p5.prompts import (  # noqa: E402
    build_knowledge_messages,
    build_math_messages,
    collect_dialogue_candidates,
)
from tools.run_p0_baseline import (  # noqa: E402
    _validate_jsonl,
    _validate_parquet,
    download_file,
    load_jsonl_rows,
    load_parquet_rows,
    sample_indices,
    sha256_file,
)

MMLU_VALIDATION_URLS = [
    "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/validation-00000-of-00001.parquet",
    "https://hf-mirror.com/datasets/cais/mmlu/resolve/main/all/validation-00000-of-00001.parquet",
]
GSM8K_TRAIN_SOURCES = [
    ("parquet", [
        "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
        "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
    ]),
    ("jsonl", [
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
        "https://cdn.jsdelivr.net/gh/openai/grade-school-math@master/grade_school_math/data/train.jsonl",
        "https://github.com/openai/grade-school-math/raw/master/grade_school_math/data/train.jsonl",
    ]),
]


def ensure_mmlu_validation(data_dir: Path) -> tuple[list[dict], dict]:
    path = download_file(MMLU_VALIDATION_URLS, data_dir / "mmlu_validation.parquet",
                         validate=_validate_parquet)
    rows = load_parquet_rows(path)
    return rows, {
        "source": "cais/mmlu validation", "license": "MIT", "format": "parquet",
        "n_total": len(rows), "sha256": sha256_file(path),
    }


def ensure_gsm8k_train(data_dir: Path) -> tuple[list[dict], dict]:
    errors = []
    for fmt, urls in GSM8K_TRAIN_SOURCES:
        dest = data_dir / ("gsm8k_train.parquet" if fmt == "parquet" else "gsm8k_train.jsonl")
        try:
            if fmt == "parquet":
                path = download_file(urls, dest, validate=_validate_parquet)
                rows = load_parquet_rows(path)
                source = "openai/gsm8k train (parquet)"
            else:
                path = download_file(urls, dest, validate=_validate_jsonl)
                rows = load_jsonl_rows(path)
                source = "openai/grade-school-math train (github jsonl)"
            return rows, {
                "source": source, "license": "MIT", "format": fmt,
                "n_total": len(rows), "sha256": sha256_file(path),
            }
        except Exception as exc:
            errors.append("%s: %s" % (fmt, exc))
    raise RuntimeError("GSM8K train download failed: " + "; ".join(errors))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P5 构建 pilot prompt 集")
    ap.add_argument("--ir", default=str(ROOT / "data" / "derived" / "interactspeech_train.jsonl"))
    ap.add_argument("--dialogues", type=int, default=100)
    ap.add_argument("--knowledge", type=int, default=100, help="knowledge+math 合计数量")
    ap.add_argument("--mmlu-share", type=float, default=0.5, help="knowledge 中 MMLU 占比")
    ap.add_argument("--dialogue-mod", type=int, default=20, help="对话域 episode crc32 预筛模数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-dir", default=str(ROOT / ".cache" / "p5" / "raw"))
    ap.add_argument("--out", default=str(ROOT / ".cache" / "p5" / "prompts.jsonl"))
    ap.add_argument("--summary", default=str(ROOT / ".cache" / "p5" / "prompts_summary.json"))
    args = ap.parse_args(argv)

    t0 = time.time()
    raw_dir = Path(args.raw_dir)
    prompts: list[dict] = []
    summary: dict = {
        "suite": "p5-prompts-v0.1",
        "seed": args.seed,
        "requested": {"dialogues": args.dialogues, "knowledge": args.knowledge,
                      "mmlu_share": args.mmlu_share},
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {},
    }

    # ---- dialogue domain ----
    if args.dialogues > 0:
        ir_path = Path(args.ir)
        if not ir_path.exists():
            raise SystemExit("缺少 %s；先 bash scripts/bootstrap.sh" % ir_path)
        candidates = collect_dialogue_candidates(str(ir_path), mod=args.dialogue_mod)
        n = min(args.dialogues, len(candidates))
        rng = random.Random(args.seed)
        chosen = rng.sample(candidates, n) if n < len(candidates) else list(candidates)
        chosen.sort(key=lambda x: x["episode_id"])
        for i, c in enumerate(chosen):
            prompts.append({
                "prompt_id": "dlg-%04d" % i,
                "domain": "dialogue",
                "subtype": "dialogue",
                "messages": c["messages"],
                "gold": None,
                "meta": c["meta"],
            })
        summary["sources"]["dialogue"] = {
            "origin": str(ir_path), "n_candidates": len(candidates), "n_used": n,
            "note": "InteractSpeech train（派生文本不入库；API 外发需确认许可）",
        }
        print("dialogue prompts: %d (candidates=%d)" % (n, len(candidates)), flush=True)

    # ---- knowledge / math domain ----
    if args.knowledge > 0:
        mmlu_n = int(round(args.knowledge * args.mmlu_share))
        math_n = args.knowledge - mmlu_n
        if mmlu_n > 0:
            rows, meta = ensure_mmlu_validation(raw_dir)
            summary["sources"]["mmlu_validation"] = meta
            idx = sample_indices(len(rows), mmlu_n, args.seed)
            for j, i in enumerate(idx):
                messages, gold, m = build_knowledge_messages(rows[i])
                prompts.append({
                    "prompt_id": "kn-%04d" % j, "domain": "knowledge",
                    "subtype": "knowledge", "messages": messages, "gold": gold,
                    "meta": {**m, "index": int(i)},
                })
            print("knowledge prompts: %d (MMLU validation n_total=%d)" % (mmlu_n, len(rows)), flush=True)
        if math_n > 0:
            rows, meta = ensure_gsm8k_train(raw_dir)
            summary["sources"]["gsm8k_train"] = meta
            idx = sample_indices(len(rows), math_n, args.seed)
            for j, i in enumerate(idx):
                messages, gold, m = build_math_messages(rows[i])
                prompts.append({
                    "prompt_id": "math-%04d" % j, "domain": "math",
                    "subtype": "math", "messages": messages, "gold": gold,
                    "meta": {**m, "index": int(i)},
                })
            print("math prompts: %d (GSM8K train n_total=%d)" % (math_n, len(rows)), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary["counts"] = {
        "dialogue": sum(1 for p in prompts if p["domain"] == "dialogue"),
        "knowledge": sum(1 for p in prompts if p["domain"] == "knowledge"),
        "math": sum(1 for p in prompts if p["domain"] == "math"),
        "total": len(prompts),
    }
    summary["prompts_sha256"] = sha256_file(out)
    summary["elapsed_s"] = time.time() - t0
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print("prompts ->", out)
    print("counts:", json.dumps(summary["counts"]))
    print("elapsed %.1fs" % summary["elapsed_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
