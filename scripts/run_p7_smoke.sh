#!/usr/bin/env bash
# P7.0 冒烟：stub PTT 全链路 + duplex 取消路径（CPU，约 30–60s）；RUN_REAL=1 追加 Silero+faster-whisper 真实冒烟。
# 产物：reports/p7_smoke_<scenario>.json / .md；会话时间轴在 .cache/p7/sessions/（不入库）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! PYTHONPATH="$ROOT/.cache/vendor" python3 -c "import fastapi, websockets" >/dev/null 2>&1; then
  echo "缺少 P7 依赖，先运行 bash scripts/setup_p7_env.sh" >&2
  exit 1
fi

SCENARIOS="${P7_SCENARIOS:-stub_ptt duplex_cancel multi_turn aec_check aec_echo}"
for s in $SCENARIOS; do
  python3 tools/p7_smoke.py --scenario "$s" \
    --metrics "reports/p7_smoke_${s}.json" \
    --report "reports/p7_smoke_${s}.md"
done

if [ -f ".cache/models/piper/en_US-ljspeech-high/en_US-ljspeech-high.onnx" ]; then
  python3 tools/p7_smoke.py --scenario tts_piper \
    --metrics reports/p7_smoke_tts_piper.json \
    --report reports/p7_smoke_tts_piper.md
else
  echo "跳过 tts_piper：缺少 Piper 声音模型（bash scripts/setup_p7_env.sh 下载；许可核对见 reports/p7_audio_report.md）" >&2
fi

if [ "${RUN_REAL:-0}" = "1" ]; then
  python3 tools/p7_smoke.py --scenario real \
    --metrics reports/p7_smoke_real.json \
    --report reports/p7_smoke_real.md
fi

if [ -d ".cache/tiny_qwen3" ]; then
  python3 tools/p7_smoke.py --scenario llm_local \
    --llm-model .cache/tiny_qwen3 --llm-device cpu --llm-dtype float32 --llm-max-new-tokens 16 \
    --metrics reports/p7_smoke_llm_tiny.json \
    --report reports/p7_smoke_llm_tiny.md
else
  echo "跳过 llm_local：缺少 .cache/tiny_qwen3（4090 上可用 --llm-model <Qwen3-4B> --llm-device cuda --llm-dtype bfloat16 运行同一场景）" >&2
fi
echo "完成：reports/p7_smoke_*.json / .md"
