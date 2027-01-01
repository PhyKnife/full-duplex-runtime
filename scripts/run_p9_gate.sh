#!/usr/bin/env bash
# P9.0 产品化门禁（本地自动部分，CPU/stub，约 30–60 秒）：
# 并发会话（默认 4 会话 × 2 轮）+ 超限保护（--max-active-sessions 1）+ /metrics 监控 + 隐私/安全审核。
# 产物：reports/p9_gate_report.md / .json、reports/p9_privacy_security_audit.md / .json。
# 注意：真实设备人工验收、P7.2 正式门禁、真实网络抖动与 4090 真实 4B 并发/性能仍阻塞（见 docs/P9.md）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! PYTHONPATH="$ROOT/.cache/vendor" python3 -c "import fastapi, websockets" >/dev/null 2>&1; then
  echo "缺少 P7/P8/P9 依赖，先运行 bash scripts/setup_p7_env.sh" >&2
  exit 1
fi

python3 -m audit.privacy_check \
  --report reports/p9_privacy_security_audit.md \
  --metrics reports/p9_privacy_security_audit.json

python3 tools/p9_product_gate.py \
  --clients "${P9_CLIENTS:-4}" \
  --turns "${P9_TURNS:-2}" \
  --metrics reports/p9_gate_metrics.json \
  --report reports/p9_gate_report.md
echo "完成：reports/p9_gate_report.md、reports/p9_privacy_security_audit.md"
