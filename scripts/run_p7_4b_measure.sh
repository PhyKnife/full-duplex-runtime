#!/usr/bin/env bash
# 4090 上测 Qwen3-4B：N 次 llm_local 冒烟 + 延迟拆账。命令复用已测组件，但本机未在 GPU 上验证。
# 用法：P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 P7_RUNS=3 bash scripts/run_p7_4b_measure.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

MODEL="${P7_LLM_MODEL:?请设置 P7_LLM_MODEL=/path/to/Qwen3-4B-Instruct-2507}"
RUNS="${P7_RUNS:-3}"
DEVICE="${P7_LLM_DEVICE:-cuda}"
DTYPE="${P7_LLM_DTYPE:-bfloat16}"
MAX_TOKENS="${P7_LLM_MAX_NEW_TOKENS:-64}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"

for i in $(seq 1 "$RUNS"); do
  SID="smoke-llm_local-${RUN_STAMP}-${i}"
  echo "[${i}/${RUNS}] llm_local 4B smoke（session=${SID}）"
  python3 tools/p7_smoke.py --scenario llm_local \
    --session-id "$SID" \
    --llm-model "$MODEL" --llm-device "$DEVICE" --llm-dtype "$DTYPE" \
    --llm-max-new-tokens "$MAX_TOKENS" \
    --llm-adapter "${P7_LLM_ADAPTER:-}" \
    --llm-turns "${P7_LLM_TURNS:-2}" \
    --metrics "reports/p7_smoke_llm_4b_${i}.json" \
    --report "reports/p7_smoke_llm_4b_${i}.md"
done

python3 tools/p7_latency_report.py \
  --root "$ROOT/.cache/p7/sessions" --include 'smoke-llm_local-*' \
  --min-turns 2 --llm-contains Qwen3-4B \
  --since "$RUN_STAMP" \
  --metrics reports/p7_latency_4b_metrics.json \
  --report reports/p7_latency_4b_report.md
echo "完成：reports/p7_smoke_llm_4b_*.md、reports/p7_latency_4b_report.md（4090 实测；记得记录 demo_budget）"
