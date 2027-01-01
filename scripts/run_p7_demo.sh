#!/usr/bin/env bash
# 启动 P7.0 语音闭环服务端（浏览器打开 http://127.0.0.1:${P7_PORT:-8000}/）。
# 默认：stub VAD/ASR/LLM + 浏览器 SpeechSynthesis + ptt（无 GPU 路径）。
# 真实组件示例（本机 CPU）：
#   P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=en bash scripts/run_p7_demo.sh
# 服务端本地流式 TTS 示例（Piper 1.2.0 MIT + LJSpeech 公有领域声音）：
#   P7_TTS=piper bash scripts/run_p7_demo.sh
# duplex 示例（AEC 回环检查通过后才允许打断判定）：
#   P7_MODE=duplex P7_AEC_CHECK=1 bash scripts/run_p7_demo.sh   # 客户端点“AEC 回环检查”
#   P7_MODE=duplex P7_AEC_OK=1 bash scripts/run_p7_demo.sh      # 已知回环检查通过
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! PYTHONPATH="$ROOT/.cache/vendor" python3 -c "import fastapi, uvicorn, websockets" >/dev/null 2>&1; then
  echo "缺少 P7 依赖，先运行 bash scripts/setup_p7_env.sh" >&2
  exit 1
fi

HOST="${P7_HOST:-127.0.0.1}"
PORT="${P7_PORT:-8000}"
echo "P7.0 语音闭环：http://${HOST}:${PORT}/ （仅本机/局域网；不对公网开放）"
echo "参数：mode=${P7_MODE:-ptt} policy=${P7_POLICY:-sft} vad=${P7_VAD:-stub} asr=${P7_ASR:-stub} tts=${P7_TTS:-browser}"
exec python3 -m runtime.audio.server \
  --host "$HOST" --port "$PORT" \
  --llm "${P7_LLM:-stub}" \
  --asr "${P7_ASR:-stub}" --asr-model "${P7_ASR_MODEL:-base}" \
  --asr-language "${P7_ASR_LANGUAGE:-}" --asr-partial-ms "${P7_ASR_PARTIAL_MS:-600}" \
  --vad "${P7_VAD:-stub}" --vad-threshold "${P7_VAD_THRESHOLD:-0.5}" \
  --tts "${P7_TTS:-browser}" \
  --tts-model "${P7_TTS_MODEL:-$ROOT/.cache/models/piper/en_US-ljspeech-high/en_US-ljspeech-high.onnx}" \
  --mode "${P7_MODE:-ptt}" \
  --policy "${P7_POLICY:-sft}" \
  ${P7_AEC_OK:+--aec-ok} ${P7_AEC_CHECK:+--aec-check}
