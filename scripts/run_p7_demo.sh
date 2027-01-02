#!/usr/bin/env bash
# 启动 P7.0 语音闭环服务端（浏览器打开 http://127.0.0.1:${P7_PORT:-8000}/）。
# 默认：stub VAD/ASR/LLM + 浏览器 SpeechSynthesis + ptt（无 GPU 路径）。
# 真实组件示例（本机 CPU）：
#   P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=en bash scripts/run_p7_demo.sh
# 服务端本地流式 TTS 示例（Piper 1.2.0 MIT + LJSpeech 公有领域声音）：
#   P7_TTS=piper P7_STUB_ASR_PHRASE="Hello, please introduce yourself." \
#   P7_LLM_REPLY="Hello. This is a local streaming text to speech test." bash scripts/run_p7_demo.sh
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

# faster-whisper/ctranslate2 在 CUDA 上需要 cuBLAS/cuDNN 动态库；torch 的 nvidia-* 轮子装在
# .cache/vendor/nvidia/*/lib，加入 LD_LIBRARY_PATH 以便 ctranslate2 找到（CPU ASR 不受影响）。
NV_LIB_PATH=""
for d in "$ROOT"/.cache/vendor/nvidia/*/lib; do
  if [ -d "$d" ]; then NV_LIB_PATH="${NV_LIB_PATH:+$NV_LIB_PATH:}$d"; fi
done
if [ -n "$NV_LIB_PATH" ]; then
  export LD_LIBRARY_PATH="$ROOT/.cache/vendor:$NV_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if ! PYTHONPATH="$ROOT/.cache/vendor" python3 -c "import fastapi, uvicorn, websockets" >/dev/null 2>&1; then
  echo "缺少 P7 依赖，先运行 bash scripts/setup_p7_env.sh" >&2
  exit 1
fi

HOST="${P7_HOST:-127.0.0.1}"
PORT="${P7_PORT:-8000}"
echo "P7.0 语音闭环：http://${HOST}:${PORT}/ （仅本机/局域网；不对公网开放）"
echo "参数：mode=${P7_MODE:-ptt} policy=${P7_POLICY:-sft} vad=${P7_VAD:-stub} asr=${P7_ASR:-stub} tts=${P7_TTS:-browser}"
SSL_ARGS=()
if [ -n "${P7_SSL_KEYFILE:-}" ] && [ -n "${P7_SSL_CERTFILE:-}" ]; then
  SSL_ARGS+=(--ssl-keyfile "$P7_SSL_KEYFILE" --ssl-certfile "$P7_SSL_CERTFILE")
  echo "HTTPS 已启用：https://${HOST}:${PORT}/（证书/私钥来自 P7_SSL_KEYFILE/P7_SSL_CERTFILE；仅本地/受信网络，用完关闭）"
elif [ -n "${P7_SSL_KEYFILE:-}" ] || [ -n "${P7_SSL_CERTFILE:-}" ]; then
  echo "错误：P7_SSL_KEYFILE 与 P7_SSL_CERTFILE 必须同时提供" >&2
  exit 2
fi
exec python3 -m runtime.audio.server \
  --host "$HOST" --port "$PORT" \
  --llm "${P7_LLM:-stub}" \
  --llm-model "${P7_LLM_MODEL:-}" \
  --llm-device "${P7_LLM_DEVICE:-auto}" \
  --llm-dtype "${P7_LLM_DTYPE:-auto}" \
  --llm-max-new-tokens "${P7_LLM_MAX_NEW_TOKENS:-96}" \
  --llm-adapter "${P7_LLM_ADAPTER:-}" \
  --llm-reply "${P7_LLM_REPLY:-}" \
  --llm-chunk-delay-ms "${P7_LLM_CHUNK_DELAY_MS:-80}" \
  --llm-chunk-chars "${P7_LLM_CHUNK_CHARS:-2}" \
  --asr "${P7_ASR:-stub}" --asr-model "${P7_ASR_MODEL:-base}" \
  --asr-device "${P7_ASR_DEVICE:-cpu}" --asr-compute-type "${P7_ASR_COMPUTE_TYPE:-int8}" \
  --asr-language "${P7_ASR_LANGUAGE:-}" --asr-partial-ms "${P7_ASR_PARTIAL_MS:-1500}" \
  --stub-asr-phrase "${P7_STUB_ASR_PHRASE:-你好，请介绍一下你自己。}" \
  --vad "${P7_VAD:-stub}" --vad-threshold "${P7_VAD_THRESHOLD:-0.5}" \
  --tts "${P7_TTS:-browser}" \
  --tts-model "${P7_TTS_MODEL:-$ROOT/.cache/models/piper/en_US-ljspeech-high/en_US-ljspeech-high.onnx}" \
  --mode "${P7_MODE:-ptt}" \
  --policy "${P7_POLICY:-sft}" \
  ${P7_AEC_OK:+--aec-ok} ${P7_AEC_CHECK:+--aec-check} \
  ${P7_SAVE_AUDIO:+--save-audio} \
  "${SSL_ARGS[@]}"
