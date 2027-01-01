#!/usr/bin/env bash
# P7.2 语义离线对照（4090 本地 4B 生成 + Qwen API 裁判/云端参考）。
# 需要：4090 + 环境变量 DASHSCOPE_API_KEY（用 read -s 输入，不要写仓库/对话）；可选 P5_QWEN_BASE / P5_QWEN_MODEL。
# 产物：reports/p7_semantic_cloud_*.{md,json}（local_vs_cloud）、reports/p7_semantic_lora_*.{md,json}（有 adapter 时）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

if [ -z "${DASHSCOPE_API_KEY:-}" ]; then
  echo "缺少 DASHSCOPE_API_KEY；请在终端 read -rsp 'DASHSCOPE_API_KEY: ' DASHSCOPE_API_KEY; echo; export DASHSCOPE_API_KEY" >&2
  exit 2
fi
MODEL="${P7_LLM_MODEL:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
ADAPTER="${P5_ADAPTER:-$ROOT/.cache/p5/lora_adapter.pt}"
if [ ! -f "$MODEL/config.json" ]; then
  echo "缺少 4B 模型: $MODEL" >&2
  exit 1
fi
if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "CUDA 不可用：本对照的本地生成需要 4090" >&2
  exit 1
fi

echo "[1/2] local_vs_cloud（本地 4B vs 云端 Qwen 回复，Qwen API 裁判）"
python3 tools/run_p7_semantic_eval.py \
  --compare local_vs_cloud --model "$MODEL" --device cuda --dtype bfloat16 \
  --max-new-tokens "${P7_SEMANTIC_MAX_NEW:-128}" \
  --metrics reports/p7_semantic_cloud_metrics.json \
  --report reports/p7_semantic_cloud_report.md

if [ -f "$ADAPTER" ]; then
  echo "[2/2] local_vs_lora（本地 4B base vs 4B+P5 LoRA，Qwen API 裁判）"
  python3 tools/run_p7_semantic_eval.py \
    --compare local_vs_lora --model "$MODEL" --adapter "$ADAPTER" --device cuda --dtype bfloat16 \
    --max-new-tokens "${P7_SEMANTIC_MAX_NEW:-128}" \
    --metrics reports/p7_semantic_lora_metrics.json \
    --report reports/p7_semantic_lora_report.md
else
  echo "[2/2] 跳过 local_vs_lora：没有 $ADAPTER" >&2
fi
echo "完成：reports/p7_semantic_*.md；结果只作离线方向性对照，不进入在线路径/不作本地门禁。"
echo "推送：bash scripts/push_results.sh"
