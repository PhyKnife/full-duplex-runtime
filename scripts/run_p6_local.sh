#!/usr/bin/env bash
# P6 本地门禁与审计（CPU，无需 GPU/API；约几秒）
# 可选：AUDIT_EPISODES=20 BENCH_N=2000
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

if [ ! -f data/derived/interactspeech_val.jsonl ]; then
  echo "缺少 data/derived/interactspeech_val.jsonl，先 bash scripts/bootstrap.sh" >&2
  exit 1
fi
echo "[1/2] 审计链抽检（字段/log_hash/重放确定性）"
python3 -m audit.spotcheck --n-episodes "${AUDIT_EPISODES:-20}"
echo "[2/2] 门禁报告（汇总 P1–P5 + 本地时机头延迟基准）"
python3 tools/build_p6_gate_report.py --latency-n "${BENCH_N:-2000}"
echo "完成：reports/p6_audit_spotcheck.md、reports/p6_gate_report.md"
