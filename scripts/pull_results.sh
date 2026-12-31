#!/usr/bin/env bash
# 在本地/任意机器上拉取并展示远端最新结果（报告/指标/权重）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
git pull --ff-only origin main
echo
echo "== 最近提交 =="
git log --oneline -5
echo
if [ -f reports/backbone_head_report.md ]; then
  echo "== backbone_head_report.md（前 80 行）=="
  head -80 reports/backbone_head_report.md
else
  echo "尚未找到 reports/backbone_head_report.md（远端还未推送结果）"
fi
