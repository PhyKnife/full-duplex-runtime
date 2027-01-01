#!/usr/bin/env bash
# 4090 上一键执行 P7.2 自动测量（无需人工验收）：同步代码 → 装 P7 依赖(可跳过模型) → 检查 GPU/4B →
# N 次 llm_local 4B 冒烟 → 延迟拆账 → 推送报告到 GitHub。
# 用法（在租用 4090 主机 /root/full-duplex-runtime）：
#   bash scripts/run_p7_gpu.sh
# 可选：P7_RUNS=3 、P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 、
#       P7_AUTO_DOWNLOAD=1（模型缺失时先跑 scripts/download_model.sh）、
#       P7_SKIP_MODELS=0（顺便下载 faster-whisper/piper 模型；自动测量默认 1 不需要）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

echo "== 1/5 同步远端代码 =="
git pull --rebase --autostash origin main

echo "== 2/5 安装 P7 核心依赖（P7_DEPS=${P7_DEPS:-minimal}；不装 Piper/语音依赖、不下载模型） =="
# P7.2 自动测量只跑 --llm transformers + stub ASR/VAD + 浏览器 TTS 协议，不需要 Piper/语音依赖。
P7_DEPS="${P7_DEPS:-minimal}" P7_SKIP_MODELS="${P7_SKIP_MODELS:-1}" bash scripts/setup_p7_env.sh

echo "== 3/5 检查 GPU 与 4B 模型 =="
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "vram_gb", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))
PY
MODEL="${P7_LLM_MODEL:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
if [ ! -f "$MODEL/config.json" ]; then
  if [ "${P7_AUTO_DOWNLOAD:-0}" = "1" ]; then
    echo "4B 模型缺失，尝试下载到 $MODEL ..."
    MODEL_DIR="$MODEL" bash scripts/download_model.sh
  else
    echo "缺少 4B 模型: $MODEL（可设 P7_AUTO_DOWNLOAD=1 或先 MODEL_DIR=$MODEL bash scripts/download_model.sh）" >&2
    exit 1
  fi
fi
echo "使用模型: $MODEL"

echo "== 4/5 llm_local 4B 自动冒烟 ×${P7_RUNS:-3} + 延迟拆账 =="
P7_LLM_MODEL="$MODEL" P7_RUNS="${P7_RUNS:-3}" bash scripts/run_p7_4b_measure.sh

echo "== 5/5 推送报告/指标到 GitHub main =="
bash scripts/push_results.sh
echo "P7.2 自动测量完成：reports/p7_smoke_llm_4b_*.md、reports/p7_latency_4b_report.md 已推送；请在本地 git pull 查看，并把 4090 时长记入 reports/demo_budget.md（如需）"
