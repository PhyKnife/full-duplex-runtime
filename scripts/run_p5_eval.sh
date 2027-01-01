#!/usr/bin/env bash
# P5 正式结论：对话域语义裁判兼容性 + 重新加权/重训 + P0 对照 + held-out 偏好评估
# 需在主机环境变量已有：DEEPSEEK_API_KEY、DASHSCOPE_API_KEY、P5_DEEPSEEK_BASE/MODEL、P5_QWEN_BASE/MODEL
# 可选：P5_JUDGE_BASE / P5_JUDGE_MODEL（默认 P5_QWEN_BASE + qwen3.8-flash）
# 约 30-45 分钟（复用已缓存教师响应；裁判调用 + LoRA 重训 + P0/held-out 评测）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
P5_DIR="${P5_DIR:-$ROOT/.cache/p5}"
HELDOUT_N="${P5_HELDOUT_N:-50}"
EPOCHS="${P5_LORA_EPOCHS:-2}"
KL="${P5_KL_COEF:-0.1}"

if [ -z "${DEEPSEEK_API_KEY:-}" ] || [ -z "${DASHSCOPE_API_KEY:-}" ]; then
  echo "缺少教师/裁判 key 环境变量（DEEPSEEK_API_KEY / DASHSCOPE_API_KEY）；用 read -s 在终端输入" >&2
  exit 2
fi
if [ ! -f "$P5_DIR/prompts.jsonl" ] || [ ! -f "$P5_DIR/teacher_responses.jsonl" ]; then
  echo "缺少 $P5_DIR 的 prompts/teacher_responses；先在主机跑过 scripts/run_p5_pilot.sh" >&2
  exit 1
fi
if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "CUDA 不可用：需 4090 主机（LoRA 重训 + held-out 生成）" >&2
  exit 1
fi

echo "[1/5] 对话域语义裁判兼容性（复用缓存教师响应，仅追加裁判调用）"
python3 tools/run_p5_collect.py --prompts "$P5_DIR/prompts.jsonl" --out-dir "$P5_DIR"   --judge-dialogue --concurrency "${P5_CONCURRENCY:-4}"   --temperature "${P5_TEMPERATURE:-0}" --max-tokens "${P5_MAX_TOKENS:-512}"

echo "[2/5] 用裁判加权后的数据集重训 LoRA"
GC_ARGS=()
if [ "${P5_GRAD_CHECKPOINTING:-1}" = "1" ]; then GC_ARGS+=(--grad-checkpointing); fi
python3 tools/train_p5_lora.py --data "$P5_DIR/dataset.jsonl" --model "$MODEL_DIR"   --adapter-out "$P5_DIR/lora_adapter.pt"   --metrics "$ROOT/reports/p5_training_metrics.json" --config-out "$ROOT/reports/p5_lora_config.json"   --epochs "$EPOCHS" --kl-coef "$KL" --r "${P5_LORA_R:-16}" --alpha "${P5_LORA_ALPHA:-32}"   --lr "${P5_LORA_LR:-2e-4}" --max-len "${P5_MAX_LEN:-768}" --grad-accum "${P5_GRAD_ACCUM:-4}" "${GC_ARGS[@]}"

echo "[3/5] P0 语义门禁对照（≥0.98×）"
CMP_ARGS=()
if [ -f "$ROOT/reports/p0_base_baseline_metrics.json" ]; then
  CMP_ARGS+=(--compare "$ROOT/reports/p0_base_baseline_metrics.json")
fi
python3 tools/run_p0_baseline.py --model "$MODEL_DIR" --lora-adapter "$P5_DIR/lora_adapter.pt"   --mmlu-n "${P5_EVAL_MMLU_N:-0}" --gsm8k-n "${P5_EVAL_GSM8K_N:-200}"   --gsm8k-max-new "${P5_EVAL_GSM8K_MAX_NEW:-768}"   --report "$ROOT/reports/p5_semantic_compare.md" --metrics "$ROOT/reports/p5_semantic_compare_metrics.json" "${CMP_ARGS[@]}"

echo "[4/5] held-out 对话偏好评估（base vs LoRA，LLM 裁判）"
python3 tools/run_p5_heldout_eval.py --ir data/derived/interactspeech_train.jsonl   --train-prompts "$P5_DIR/prompts.jsonl" --heldout-n "$HELDOUT_N"   --model "$MODEL_DIR" --adapter "$P5_DIR/lora_adapter.pt" --out-dir "$P5_DIR"

echo "[5/5] 汇总"
python3 tools/summarize_p5.py
echo "完成：reports/p5_compatibility_report.md、p5_pilot_summary.md、p5_semantic_compare.md、p5_heldout_eval.md、p5_training_metrics.json"
echo "推送：bash scripts/push_results.sh"
