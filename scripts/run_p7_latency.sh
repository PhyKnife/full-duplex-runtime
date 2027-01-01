#!/usr/bin/env bash
# P7.2 延迟拆账（CPU/stub 基线；非最终门禁数字）。
# 默认先跑 RUN_REAL=1 全部冒烟再汇总；已有会话时可用 P7_SKIP_SMOKE=1 复用。
# 产物：reports/p7_latency_cpu_report.md / reports/p7_latency_cpu_metrics.json
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [ "${P7_SKIP_SMOKE:-0}" != "1" ]; then
  RUN_REAL=1 bash scripts/run_p7_smoke.sh
fi

python3 tools/p7_latency_report.py \
  --root "$ROOT/.cache/p7/sessions" --include 'smoke-*' --latest-per-scenario \
  --metrics reports/p7_latency_cpu_metrics.json \
  --report reports/p7_latency_cpu_report.md
echo "完成：reports/p7_latency_cpu_report.md（CPU/stub 基线；4090 真实 4B 数字待 P7.2）"
