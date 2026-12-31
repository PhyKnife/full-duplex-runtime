#!/usr/bin/env bash
# P0 基座通用能力基线（GPU；MMLU 全量 + GSM8K 抽样，约 15-40 分钟）
# 环境变量：MMLU_N=0（0=全量 14042） GSM8K_N=200（0=全量 1319）
#           BATCH_SIZE=8 GSM8K_BATCH_SIZE=8 GSM8K_MAX_NEW=768
#           MODEL_DIR=...  COMPARE=reports/p0_base_baseline_metrics.json（微调后对照）
#           续跑：bash scripts/run_p0_baseline.sh --resume --redo-axis gsm8k
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"

if ! python3 -c "import torch" >/dev/null 2>&1; then
  echo "torch 不可用，先 bash scripts/setup_gpu_env.sh" >&2
  exit 1
fi
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
[ -f "$MODEL_DIR/config.json" ] || bash scripts/download_model.sh
MMLU_N="${MMLU_N:-0}"
GSM8K_N="${GSM8K_N:-200}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GSM8K_BATCH_SIZE="${GSM8K_BATCH_SIZE:-8}"
GSM8K_MAX_NEW="${GSM8K_MAX_NEW:-768}"
REPORT="${REPORT:-$ROOT/reports/p0_base_baseline.md}"
METRICS="${METRICS:-$ROOT/reports/p0_base_baseline_metrics.json}"

args=(--model "$MODEL_DIR" --mmlu-n "$MMLU_N" --gsm8k-n "$GSM8K_N"
      --batch-size "$BATCH_SIZE" --gsm8k-batch-size "$GSM8K_BATCH_SIZE"
      --gsm8k-max-new "$GSM8K_MAX_NEW" --report "$REPORT" --metrics "$METRICS")
if [ -n "${COMPARE:-}" ]; then args+=(--compare "$COMPARE"); fi

python3 tools/run_p0_baseline.py "${args[@]}" "$@"
echo "完成：$REPORT"
