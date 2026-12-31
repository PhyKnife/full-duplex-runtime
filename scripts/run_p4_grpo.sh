#!/usr/bin/env bash
# P4 事件级 GRPO 微调特征时机头（CPU，约 1 分钟；无需 GPU）
# 可选环境变量：CONFIGS="4:3:0.001,4:0.05:0.001"（scale:beta:lr 逗号分隔）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -f data/derived/interactspeech_train.jsonl ]; then
  echo "缺少 data/derived/interactspeech_train.jsonl，先 bash scripts/bootstrap.sh" >&2
  exit 1
fi
CONFIGS="${CONFIGS:-4:0.05:0.001,4:0.2:0.001,4:1:0.001,4:3:0.001,2:0.05:0.001,8:0.05:0.001}"
python3 tools/train_grpo_head.py --configs "$CONFIGS" "$@"
echo "完成：reports/p4_grpo_report.md；权重 runtime/timing_head/weights_grpo_v0.1.json"
