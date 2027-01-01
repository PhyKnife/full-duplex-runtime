#!/usr/bin/env bash
# 4090 非人工验收自动补测（无需人工听感/设备；仍**不替代**真实设备人工验收与 P7.2 正式门禁）：
#   A) 真实 4B 下的 P8 模拟用户门禁：sim_latency / sim_bargein / sim_backchannel
#      → reports/p8_gate_4b_report.md / .json
#   B) 真实 4B 下的 P9 并发/超限/监控门禁（并发会话 + --max-active-sessions 1 拒绝 + /metrics）
#      → reports/p9_gate_4b_report.md / .json
#   C) push_results.sh 推送 reports（模型/adapter/.cache 不入库）
#
# 用法（在租用 4090 主机 /root/full-duplex-runtime）：
#   bash scripts/run_p8_p9_gpu_auto.sh
# 可选环境变量：
#   P8_GPU_RUNS=3 / P8_GPU_TURNS=2 / P9_GPU_CLIENTS=4 / P9_GPU_TURNS=2
#   P8_P9_LLM_MAX_NEW_TOKENS=160 / P8_P9_TIMEOUT=240
#   P8_P9_SKIP_P8=1 / P8_P9_SKIP_P9=1 / P8_P9_PUSH=0
#   P7_LLM_MODEL=...（默认 $ROOT/.cache/models/Qwen3-4B-Instruct-2507）
#   P7_LLM_ADAPTER=...（可选 P5 LoRA；默认空=基座 4B）
#   P7_AUTO_DOWNLOAD=1（模型缺失时先尝试 scripts/download_model.sh）
# 约束：不贴凭据；模型/adapter/录音/.cache 不入库；stub VAD/ASR + 浏览器 TTS 协议；跑完记 reports/demo_budget.md 并停实例。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

LLM_MAX="${P8_P9_LLM_MAX_NEW_TOKENS:-160}"
TIMEOUT="${P8_P9_TIMEOUT:-240}"
EXTRA_RC=0

echo "== 1/5 同步远端代码（分支 main） =="
git fetch origin main
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "$BRANCH" != "main" ]; then
  echo "当前分支为 ${BRANCH}（非 main），切换到 main 后再拉取 ..."
  if ! git checkout main; then
    echo "无法切到 main：请先处理本地改动（git status），或手动 git checkout main 后重试" >&2
    exit 1
  fi
fi
git pull --rebase --autostash origin main

echo "== 2/5 安装 P7 核心依赖（P7_DEPS=minimal；不装 Piper/语音依赖、不下载模型） =="
P7_DEPS="${P7_DEPS:-minimal}" P7_SKIP_MODELS="${P7_SKIP_MODELS:-1}" bash scripts/setup_p7_env.sh

echo "== 3/5 检查 GPU 与 4B 模型 =="
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          "vram_gb", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
else:
    raise SystemExit("未检测到可用 CUDA（本脚本需 4090；本机 CPU 请只跑 P8/P9 的 stub 门禁）")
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
ADAPTER="${P7_LLM_ADAPTER:-}"
if [ -n "$ADAPTER" ] && [ ! -f "$ADAPTER" ]; then
  echo "缺少 LoRA adapter: $ADAPTER（清空 P7_LLM_ADAPTER 或用基座 4B）" >&2
  exit 1
fi
echo "LoRA adapter: ${ADAPTER:-（无，基座 4B）}"

echo "== 4/5 A: 真实 4B P8 模拟用户门禁（runs=${P8_GPU_RUNS:-3}, turns=${P8_GPU_TURNS:-2}） =="
if [ "${P8_P9_SKIP_P8:-0}" = "1" ]; then
  echo "P8_P9_SKIP_P8=1，跳过 A"
elif ! python3 tools/p8_sim_user.py \
  --llm transformers --llm-model "$MODEL" \
  --llm-device cuda --llm-dtype bfloat16 \
  --llm-adapter "$ADAPTER" --llm-max-new-tokens "$LLM_MAX" \
  --runs "${P8_GPU_RUNS:-3}" --turns "${P8_GPU_TURNS:-2}" \
  --timeout "$TIMEOUT" \
  --metrics reports/p8_gate_4b_metrics.json \
  --report reports/p8_gate_4b_report.md; then
  echo "警告：4B P8 模拟用户门禁未通过（结果已写入报告，按报告排查）" >&2
  EXTRA_RC=1
fi

echo "== 5/5 B: 真实 4B P9 并发/超限/监控门禁（clients=${P9_GPU_CLIENTS:-4}, turns=${P9_GPU_TURNS:-2}） =="
if [ "${P8_P9_SKIP_P9:-0}" = "1" ]; then
  echo "P8_P9_SKIP_P9=1，跳过 B"
elif ! python3 tools/p9_product_gate.py \
  --llm transformers --llm-model "$MODEL" \
  --llm-device cuda --llm-dtype bfloat16 \
  --llm-adapter "$ADAPTER" --llm-max-new-tokens "$LLM_MAX" \
  --clients "${P9_GPU_CLIENTS:-4}" --turns "${P9_GPU_TURNS:-2}" \
  --timeout "$TIMEOUT" \
  --metrics reports/p9_gate_4b_metrics.json \
  --report reports/p9_gate_4b_report.md; then
  echo "警告：4B P9 产品化自动门禁未通过（结果已写入报告，按报告排查）" >&2
  EXTRA_RC=1
fi

if [ "${P8_P9_PUSH:-1}" = "1" ]; then
  bash scripts/push_results.sh
else
  echo "P8_P9_PUSH=0，跳过 push"
fi

echo "P8/P9 真实 4B 自动补测完成（退出码=${EXTRA_RC}）：reports/p8_gate_4b_report.md、reports/p9_gate_4b_report.md；"
echo "注意：仍不替代真实设备人工验收与 P7.2 正式门禁；请把 4090 时长记入 reports/demo_budget.md 并停止实例"
exit "$EXTRA_RC"
