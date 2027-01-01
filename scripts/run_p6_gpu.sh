#!/usr/bin/env bash
# P6 GPU 补测：重跑 P2（记录打断响应 p95、KV/显存）+ 本地审计/门禁报告
# 约 10-20 分钟；不需要 API key。结果推送：bash scripts/push_results.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "CUDA 不可用：需要 4090 主机（先 bash scripts/setup_gpu_env.sh）" >&2
  exit 1
fi
echo "[1/2] 重跑 P2 流式/KV 实验（记录打断 p95 与 KV/显存）"
bash scripts/run_streaming_demo.sh
echo "[2/2] P6 审计抽检 + 门禁报告（主机平台 + 新 P2 数据）"
bash scripts/run_p6_local.sh
echo "完成：reports/p2_streaming_report.md、p6_gate_report.md；推送：bash scripts/push_results.sh"
