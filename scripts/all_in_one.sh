#!/usr/bin/env bash
# 新实例一键重建：bootstrap + GPU 环境 + DSH，并可选下载模型 / 重跑实验
# 环境变量：SKIP_BOOTSTRAP=1 / SKIP_GPU_ENV=1 / SKIP_DSH=1
#           WITH_MODEL=1（下载 Qwen3-4B，约 8GB）
#           WITH_BACKBONE=1（重跑共享 backbone 抽取与训练，需 GPU+模型）
#           WITH_P2=1（重跑 P2 流式/KV 打断实验，需 GPU+模型）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ "${SKIP_BOOTSTRAP:-0}" != "1" ]; then
  echo "== 1/6 bootstrap（依赖/数据/测试/特征时机头/报告）=="
  bash scripts/bootstrap.sh
else
  echo "== 1/6 跳过 bootstrap =="
fi

if [ "${SKIP_GPU_ENV:-0}" != "1" ]; then
  echo "== 2/6 GPU 环境（按驱动 CUDA 版本匹配 torch）=="
  bash scripts/setup_gpu_env.sh
else
  echo "== 2/6 跳过 GPU 环境 =="
fi

if [ "${SKIP_DSH:-0}" != "1" ]; then
  echo "== 3/6 DSH（Node 26 + @deepseek-ai/dsh）=="
  bash scripts/setup_dsh.sh
else
  echo "== 3/6 跳过 DSH =="
fi

if [ "${WITH_MODEL:-0}" = "1" ]; then
  echo "== 4/6 下载基座模型 =="
  bash scripts/download_model.sh
else
  echo "== 4/6 跳过模型下载（WITH_MODEL=1 开启）=="
fi

if [ "${WITH_BACKBONE:-0}" = "1" ]; then
  echo "== 5/6 共享 backbone 机遇头 =="
  bash scripts/run_backbone_head.sh
else
  echo "== 5/6 跳过 backbone（WITH_BACKBONE=1 开启）=="
fi

if [ "${WITH_P2:-0}" = "1" ]; then
  echo "== 6/6 P2 流式/KV 打断实验 =="
  bash scripts/run_streaming_demo.sh
else
  echo "== 6/6 跳过 P2（WITH_P2=1 开启）=="
fi

echo "全部完成。启动 AI：bash scripts/start_dsh_web.sh；自检：bash scripts/check_env.sh；推送结果：bash scripts/push_results.sh"
