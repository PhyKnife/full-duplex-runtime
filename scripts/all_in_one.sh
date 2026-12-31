#!/usr/bin/env bash
# 新租用主机一键：bootstrap + GPU 环境 + DSH
# 环境变量：SKIP_BOOTSTRAP=1 / SKIP_GPU_ENV=1 / SKIP_DSH=1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ "${SKIP_BOOTSTRAP:-0}" != "1" ]; then
  echo "== 1/3 bootstrap（依赖/数据/测试/时机头/报告）=="
  bash scripts/bootstrap.sh
else
  echo "== 1/3 跳过 bootstrap =="
fi

if [ "${SKIP_GPU_ENV:-0}" != "1" ]; then
  echo "== 2/3 GPU 环境 =="
  bash scripts/setup_gpu_env.sh
else
  echo "== 2/3 跳过 GPU 环境 =="
fi

if [ "${SKIP_DSH:-0}" != "1" ]; then
  echo "== 3/3 DSH =="
  bash scripts/setup_dsh.sh
else
  echo "== 3/3 跳过 DSH =="
fi

echo "全部完成。启动 AI：bash scripts/start_dsh_web.sh"
