#!/usr/bin/env bash
# 在租用主机上把结果（报告/指标/权重）提交并推送到 GitHub 的 main
# 建议用法：bash scripts/run_backbone_head.sh && bash scripts/push_results.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! git remote get-url origin >/dev/null 2>&1; then
  echo "未配置 git origin，请先运行 bash scripts/setup_git_push.sh" >&2
  exit 1
fi
if [ -z "$(git config user.name || true)" ]; then git config user.name "Frank Li"; fi
if [ -z "$(git config user.email || true)" ]; then git config user.email "frankanepc@gmail.com"; fi

echo "== 同步远端 =="
git pull --rebase --autostash origin main || { echo "git pull 失败：检查网络/SSH（ssh -T git@github.com）" >&2; exit 1; }

git add -A reports runtime/timing_head runtime/kv
if git diff --cached --quiet; then
  echo "没有需要提交的新结果（reports/ runtime/timing_head/ 无变化）"
  exit 0
fi
echo "== 将提交以下文件 =="
git diff --cached --stat
MSG="${MSG:-results: $(date +%F_%H:%M) 实验报告与指标}"
git commit -q -m "$MSG"
echo "== 推送到 origin main =="
git push origin HEAD:main
echo "推送完成。最新提交：$(git log --oneline -1)"
