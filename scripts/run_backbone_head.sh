#!/usr/bin/env bash
# GPU 阶段：下载 Qwen3-4B-Instruct-2507 -> 抽取共享 backbone 表征 -> 训练/对比时机头
# 环境变量：TRAIN_EPS（默认 2000）、VAL_EPS（默认 1000）、MAX_LENGTH（512）、BATCH_SIZE（8）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -f data/derived/interactspeech_train.jsonl ]; then
  echo "缺少 data/derived/interactspeech_*.jsonl，请先运行 bash scripts/bootstrap.sh" >&2
  exit 1
fi
if ! python3 -c "import torch" >/dev/null 2>&1; then
  echo "torch 不可用，先运行 bash scripts/setup_gpu_env.sh" >&2
  exit 1
fi
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
TRAIN_EPS="${TRAIN_EPS:-2000}"
VAL_EPS="${VAL_EPS:-1000}"
MAX_LENGTH="${MAX_LENGTH:-512}"
BATCH_SIZE="${BATCH_SIZE:-8}"

bash scripts/download_model.sh
echo "[1/3] 抽取 train 共享表征（$TRAIN_EPS episodes）"
python3 tools/extract_backbone_features.py --ir data/derived/interactspeech_train.jsonl --model "$MODEL_DIR" \
  --out "data/derived/backbone_train_${TRAIN_EPS}.npz" --max-eps "$TRAIN_EPS" --max-length "$MAX_LENGTH" --batch-size "$BATCH_SIZE"
echo "[2/3] 抽取 val 共享表征（$VAL_EPS episodes）"
python3 tools/extract_backbone_features.py --ir data/derived/interactspeech_val.jsonl --model "$MODEL_DIR" \
  --out "data/derived/backbone_val_${VAL_EPS}.npz" --max-eps "$VAL_EPS" --max-length "$MAX_LENGTH" --batch-size "$BATCH_SIZE"
echo "[3/3] 训练共享表征时机头并对比规则/特征基线"
python3 tools/train_backbone_head.py --train-npz "data/derived/backbone_train_${TRAIN_EPS}.npz" --val-npz "data/derived/backbone_val_${VAL_EPS}.npz"
echo "完成：报告在 reports/backbone_head_report.md"
