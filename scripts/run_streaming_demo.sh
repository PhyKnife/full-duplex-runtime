#!/usr/bin/env bash
# P2：流式解码 + 分块预填充 + 打断时 KV Cache 截断实验（需 GPU + 已下载 Qwen3-4B 模型）
# 环境变量：N_PROMPTS（默认 20）、MAX_NEW_TOKENS（64）、ROLLBACK_NEW_TOKENS（32）、CHUNK_SIZE（64）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

if [ ! -f data/derived/interactspeech_val.jsonl ]; then
  echo "缺少 data/derived/interactspeech_val.jsonl，请先运行 bash scripts/bootstrap.sh" >&2
  exit 1
fi
if ! PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "CUDA 不可用，请先运行 bash scripts/setup_gpu_env.sh" >&2
  exit 1
fi
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
if [ ! -f "$MODEL_DIR/config.json" ]; then
  bash scripts/download_model.sh
fi
python3 tools/run_streaming_experiment.py \
  --model "$MODEL_DIR" \
  --ir data/derived/interactspeech_val.jsonl \
  --n-prompts "${N_PROMPTS:-20}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-64}" \
  --rollback-new-tokens "${ROLLBACK_NEW_TOKENS:-32}" \
  --chunk-size "${CHUNK_SIZE:-64}"
echo "完成：报告 reports/p2_streaming_report.md；推送：bash scripts/push_results.sh"
