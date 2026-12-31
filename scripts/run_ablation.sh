#!/usr/bin/env bash
# 鲁棒性消融 + 随机子集公平复测（GPU；约 20-40 分钟）
# 环境变量：TRAIN_EPS=1000 VAL_EPS=500 TRAIN_MOD=24 VAL_MOD=12 MAX_LENGTH=512 BATCH_SIZE=8
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -f data/derived/interactspeech_train.jsonl ]; then echo "缺少 data/derived/*.jsonl，先 bash scripts/bootstrap.sh" >&2; exit 1; fi
if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then echo "CUDA 不可用，先 bash scripts/setup_gpu_env.sh" >&2; exit 1; fi
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
[ -f "$MODEL_DIR/config.json" ] || bash scripts/download_model.sh
TRAIN_EPS="${TRAIN_EPS:-1000}"; VAL_EPS="${VAL_EPS:-500}"
TRAIN_MOD="${TRAIN_MOD:-24}"; VAL_MOD="${VAL_MOD:-12}"
MAX_LENGTH="${MAX_LENGTH:-512}"; BATCH_SIZE="${BATCH_SIZE:-8}"

for mode in none no-partial partial-1word; do
  echo "== 抽取 train/val：ablation=$mode =="
  python3 tools/extract_backbone_features.py --ir data/derived/interactspeech_train.jsonl --model "$MODEL_DIR" \
    --out "data/derived/backbone_train_${mode}_${TRAIN_EPS}.npz" --max-eps "$TRAIN_EPS" --sample-mod "$TRAIN_MOD" \
    --ablation "$mode" --max-length "$MAX_LENGTH" --batch-size "$BATCH_SIZE"
  python3 tools/extract_backbone_features.py --ir data/derived/interactspeech_val.jsonl --model "$MODEL_DIR" \
    --out "data/derived/backbone_val_${mode}_${VAL_EPS}.npz" --max-eps "$VAL_EPS" --sample-mod "$VAL_MOD" \
    --ablation "$mode" --max-length "$MAX_LENGTH" --batch-size "$BATCH_SIZE"
  echo "== 训练并对比：ablation=$mode =="
  python3 tools/train_backbone_head.py \
    --train-npz "data/derived/backbone_train_${mode}_${TRAIN_EPS}.npz" \
    --val-npz "data/derived/backbone_val_${mode}_${VAL_EPS}.npz" \
    --report "reports/ablation_${mode}_report.md" \
    --metrics "reports/ablation_${mode}_metrics.json" \
    --weights-out "runtime/timing_head/weights_backbone_${mode}.npz"
done
python3 tools/summarize_ablation.py
echo "完成：reports/ablation_summary.md；推送：bash scripts/push_results.sh"
