#!/usr/bin/env bash
# P8 模拟用户门禁（CPU/stub；约 1–2 分钟）：断线降级不在这里，见 tests/test_p8_reconnect.py。
# 产物：reports/p8_gate_report.md、reports/p8_gate_metrics.json；会话时间轴在 .cache/p7/sessions/（不入库）。
# 注意：stub/模拟数字不代替 P7.1 人工验收与 P7.2 真实设备门禁。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! PYTHONPATH="$ROOT/.cache/vendor" python3 -c "import fastapi, websockets" >/dev/null 2>&1; then
  echo "缺少 P7/P8 依赖，先运行 bash scripts/setup_p7_env.sh" >&2
  exit 1
fi

python3 tools/p8_sim_user.py \
  --runs "${P8_RUNS:-3}" \
  --turns "${P8_TURNS:-3}" \
  --metrics reports/p8_gate_metrics.json \
  --report reports/p8_gate_report.md
echo "完成：reports/p8_gate_report.md、reports/p8_gate_metrics.json"
