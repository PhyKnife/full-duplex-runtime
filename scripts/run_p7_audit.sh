#!/usr/bin/env bash
# P7 会话审计（CPU，无需 GPU/人工）：时间轴/log_hash/决策字段/回合/AEC/取消路径。
# 默认审计最新 smoke-* 自动会话；人工会话需显式 P7_AUDIT_INCLUDE='p7-*'（审计不输出转写文本）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python3 -m audit.audio_session \
  --root "$ROOT/.cache/p7/sessions" \
  --include "${P7_AUDIT_INCLUDE:-smoke-*}" \
  --latest-per-scenario \
  --report reports/p7_session_audit.md \
  --metrics reports/p7_session_audit_metrics.json
echo "完成：reports/p7_session_audit.md、reports/p7_session_audit_metrics.json"
