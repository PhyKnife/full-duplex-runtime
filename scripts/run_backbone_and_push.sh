#!/usr/bin/env bash
# 租用主机：跑共享 backbone 时机头并自动推送结果
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
bash scripts/run_backbone_head.sh
bash scripts/push_results.sh
