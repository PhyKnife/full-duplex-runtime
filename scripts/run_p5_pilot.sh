#!/usr/bin/env bash
# P5 多教师蒸馏 pilot（4090 + 标准 API 教师；约 30-60 分钟）
# 先在当前 shell export DEEPSEEK_API_KEY / DASHSCOPE_API_KEY（用 read -s，不要发到对话/写进仓库）
# 可调：P5_DIALOGUES=100 P5_KNOWLEDGE=100 P5_CONCURRENCY=4 P5_TEMPERATURE=0 P5_MAX_TOKENS=512
#       P5_LORA_EPOCHS=2 P5_KL_COEF=0.1 P5_LORA_R=16 P5_LORA_ALPHA=32 P5_LORA_LR=2e-4
#       P5_MAX_LEN=768 P5_GRAD_ACCUM=4 P5_GRAD_CHECKPOINTING=1
#       P5_EVAL_MMLU_N=0 P5_EVAL_GSM8K_N=200 P5_EVAL_GSM8K_MAX_NEW=768
#       P5_QWEN_BASE=https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1 P5_QWEN_MODEL=qwen3.8-max
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"
# 禁用 transformers 5.x 的 Hub kernels（否则会联网拉 kernels-community/rotary；离线/网络受限时失败）
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
P5_DIR="${P5_DIR:-$ROOT/.cache/p5}"
DIALOGUES="${P5_DIALOGUES:-100}"
KNOWLEDGE="${P5_KNOWLEDGE:-100}"
CONCURRENCY="${P5_CONCURRENCY:-4}"
EPOCHS="${P5_LORA_EPOCHS:-2}"
KL="${P5_KL_COEF:-0.1}"
R="${P5_LORA_R:-16}"
ALPHA="${P5_LORA_ALPHA:-32}"
LR="${P5_LORA_LR:-2e-4}"
MAX_LEN="${P5_MAX_LEN:-768}"
GRAD_ACCUM="${P5_GRAD_ACCUM:-4}"

if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "CUDA 不可用：P5 pilot 需要 GPU（先 bash scripts/setup_gpu_env.sh）" >&2
  exit 1
fi
if [ -z "${DEEPSEEK_API_KEY:-}" ] || [ -z "${DASHSCOPE_API_KEY:-}" ]; then
  echo "缺少 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY：请在主机终端 read -s 后 export；不要发到对话/写入仓库" >&2
  exit 2
fi
[ -f data/derived/interactspeech_train.jsonl ] || { echo "缺少 data/derived/interactspeech_train.jsonl，先 bash scripts/bootstrap.sh" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || bash scripts/download_model.sh

echo "[1/5] 构建 pilot prompts（对话域 + 知识/数学域）"
python3 tools/run_p5_build_prompts.py \
  --dialogues "$DIALOGUES" --knowledge "$KNOWLEDGE" \
  --out "$P5_DIR/prompts.jsonl" --summary "$P5_DIR/prompts_summary.json" --raw-dir "$P5_DIR/raw"

echo "[2/5] 调用双教师 → 兼容性诊断 → 动态加权"
python3 tools/run_p5_collect.py \
  --prompts "$P5_DIR/prompts.jsonl" --out-dir "$P5_DIR" \
  --concurrency "$CONCURRENCY" --temperature "${P5_TEMPERATURE:-0}" \
  --max-tokens "${P5_MAX_TOKENS:-512}"

echo "[3/5] 语义 decoder LoRA 训练（加权 CE + KL 锚定基座）"
GC_ARGS=()
if [ "${P5_GRAD_CHECKPOINTING:-1}" = "1" ]; then GC_ARGS+=(--grad-checkpointing); fi
python3 tools/train_p5_lora.py \
  --data "$P5_DIR/dataset.jsonl" --model "$MODEL_DIR" \
  --adapter-out "$P5_DIR/lora_adapter.pt" \
  --metrics "$ROOT/reports/p5_training_metrics.json" \
  --config-out "$ROOT/reports/p5_lora_config.json" \
  --epochs "$EPOCHS" --kl-coef "$KL" --r "$R" --alpha "$ALPHA" --lr "$LR" \
  --max-len "$MAX_LEN" --grad-accum "$GRAD_ACCUM" "${GC_ARGS[@]}"

echo "[4/5] P0 语义对照（≥0.98× 门禁）"
CMP_ARGS=()
if [ -f "$ROOT/reports/p0_base_baseline_metrics.json" ]; then
  CMP_ARGS+=(--compare "$ROOT/reports/p0_base_baseline_metrics.json")
else
  echo "WARN: 缺少 reports/p0_base_baseline_metrics.json，跳过 ≥0.98× 对照" >&2
fi
python3 tools/run_p0_baseline.py \
  --model "$MODEL_DIR" --lora-adapter "$P5_DIR/lora_adapter.pt" \
  --mmlu-n "${P5_EVAL_MMLU_N:-0}" --gsm8k-n "${P5_EVAL_GSM8K_N:-200}" \
  --gsm8k-max-new "${P5_EVAL_GSM8K_MAX_NEW:-768}" \
  --report "$ROOT/reports/p5_semantic_compare.md" \
  --metrics "$ROOT/reports/p5_semantic_compare_metrics.json" "${CMP_ARGS[@]}"

echo "[5/5] 汇总"
python3 tools/summarize_p5.py
echo "完成：reports/p5_compatibility_report.md、p5_pilot_summary.md、p5_semantic_compare.md、p5_training_metrics.json"
echo "adapter 在 $P5_DIR/lora_adapter.pt（不入库）；推送：bash scripts/push_results.sh"
