#!/usr/bin/env bash
# P7 本地环境：依赖装到 .cache/vendor（不污染系统），模型/样本放 .cache（不入库）。
# 用法：bash scripts/setup_p7_env.sh
# 可选环境变量：P7_SKIP_MODELS=1（只装依赖不下载模型）、P7_ASR_MODEL=base、HF_ENDPOINT=...
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
PY="${PYTHON:-python3}"
mkdir -p "$VENDOR"

need_install=0
if ! PYTHONPATH="$VENDOR" "$PY" -c "import fastapi, starlette, uvicorn, websockets, onnxruntime, ctranslate2, av, faster_whisper, silero_vad, piper, piper_phonemize" >/dev/null 2>&1; then
  need_install=1
fi
if [ "$need_install" = "1" ]; then
  echo "[1/3] 安装 P7 依赖到 $VENDOR（fastapi 0.115.6 + starlette 0.41.3，no-deps 避免解析回溯）"
  "$PY" -m pip install --target "$VENDOR" --no-cache-dir --no-deps --upgrade \
    "fastapi==0.115.6" "starlette==0.41.3" \
    uvicorn websockets onnxruntime ctranslate2 av faster-whisper silero-vad \
    "piper-tts==1.2.0" "piper-phonemize==1.1.0" scipy \
    protobuf flatbuffers coloredlogs
else
  echo "[1/3] P7 依赖已存在，跳过安装"
fi

echo "[2/3] 校验 Silero VAD（ONNX 模型随 silero-vad 包内置）"
PYTHONPATH="$VENDOR" "$PY" - <<'PY'
from silero_vad import load_silero_vad
m = load_silero_vad(onnx=True)
print("silero_vad ONNX ok:", type(m).__name__)
PY

if [ "${P7_SKIP_MODELS:-0}" != "1" ]; then
  echo "[3/3] 下载 faster-whisper ${P7_ASR_MODEL:-base} 模型与冒烟样本到 .cache（不入库）"
  export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
  export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
  export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  mkdir -p "$ROOT/.cache/models/faster-whisper" "$ROOT/.cache/p7/samples"
  PYTHONPATH="$VENDOR" "$PY" - <<PY
from faster_whisper import WhisperModel
WhisperModel("${P7_ASR_MODEL:-base}", device="cpu", compute_type="int8",
             download_root="$ROOT/.cache/models/faster-whisper")
print("faster-whisper model ok")
PY
  if [ ! -f "$ROOT/.cache/p7/samples/asr_dummy.flac" ]; then
    curl -sL -o "$ROOT/.cache/p7/samples/asr_dummy.flac" \
      "https://hf-mirror.com/datasets/Narsil/asr_dummy/resolve/main/1.flac" || \
      echo "警告：样本下载失败（仅影响 real 冒烟；stub 冒烟不受影响）" >&2
  fi
  echo "下载 Piper 声音模型 en_US-ljspeech-high（piper-tts 1.2.0 MIT、piper-phonemize MIT、LJSpeech public domain）"
  mkdir -p "$ROOT/.cache/models/piper/en_US-ljspeech-high"
  for f in en_US-ljspeech-high.onnx en_US-ljspeech-high.onnx.json; do
    if [ ! -f "$ROOT/.cache/models/piper/en_US-ljspeech-high/$f" ]; then
      curl -sL -o "$ROOT/.cache/models/piper/en_US-ljspeech-high/$f" \
        "https://hf-mirror.com/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/high/$f" || \
        echo "警告：Piper 声音模型下载失败（仅影响 tts_piper 冒烟/本地 TTS）" >&2
    fi
  done
else
  echo "[3/3] 跳过模型下载（P7_SKIP_MODELS=1）"
fi
echo "完成：P7 依赖与模型就绪（.cache，不入库）"
