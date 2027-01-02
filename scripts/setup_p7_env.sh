#!/usr/bin/env bash
# P7 本地环境：依赖装到 .cache/vendor（不污染系统），模型/样本放 .cache（不入库）。
# 用法：
#   P7_DEPS=minimal bash scripts/setup_p7_env.sh   # 只装 P7 服务端/WS 核心依赖（4090 上 P7.2 llm_local 自动测量用）
#   bash scripts/setup_p7_env.sh                    # full：核心 + Silero/faster-whisper/Piper 可选 + 模型下载
# 可选环境变量：P7_DEPS=minimal|full（默认 full）、P7_SKIP_MODELS=1（只装依赖不下载模型）、
#               P7_ASR_MODEL=base、HF_ENDPOINT=...、P7_EXTRA_INDEX_URL（Piper 回退索引，默认 pypi.org）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
PY="${PYTHON:-python3}"
MODE="${P7_DEPS:-full}"
PIP_OPTS=(--target "$VENDOR" --no-cache-dir --timeout 60 --retries 2)
mkdir -p "$VENDOR"

fetch_url() {  # $1=url $2=dest；优先 curl，新镜像常无 curl 时回退到 python urllib
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -o "$2" "$1"
    return $?
  fi
  PYTHONPATH="$VENDOR" "$PY" - "$1" "$2" <<'PY'
import sys, urllib.request
url, dest = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as f:
    while True:
        chunk = resp.read(1 << 20)
        if not chunk:
            break
        f.write(chunk)
PY
}

if ! PYTHONPATH="$VENDOR" "$PY" -c "import fastapi, starlette, uvicorn, websockets" >/dev/null 2>&1; then
  echo "[core] 安装 P7 核心依赖（fastapi 0.115.6 / starlette 0.41.3 / uvicorn / websockets）到 $VENDOR"
  "$PY" -m pip install "${PIP_OPTS[@]}" --upgrade \
    "fastapi==0.115.6" "starlette==0.41.3" "pydantic>=2.9,<3" "anyio>=4.1,<5" \
    uvicorn websockets
else
  echo "[core] P7 核心依赖已存在"
fi

# 新 GPU 镜像常见缺 numpy 等基础运行时依赖：语音依赖用 --no-deps 安装不会自动补，
# 会导致 silero-vad/onnxruntime/scipy/faster-whisper 在实例化时才报 ModuleNotFoundError。
# 注意：tokenizers 不在这里无约束安装（它必须与 transformers 的严格版本区间匹配，
# 无约束会装成 1.x 导致 transformers ImportError）；交给下面的 transformers 依赖解析。
if ! PYTHONPATH="$VENDOR" "$PY" -c "import numpy, yaml, tqdm, huggingface_hub, safetensors, packaging, requests" >/dev/null 2>&1; then
  echo "[core] 补齐基础运行时依赖（numpy/pyyaml/tqdm/huggingface_hub/safetensors/packaging/requests）到 $VENDOR"
  "$PY" -m pip install "${PIP_OPTS[@]}" --upgrade \
    numpy pyyaml tqdm huggingface_hub safetensors packaging requests
else
  echo "[core] 基础运行时依赖已存在"
fi

# transformers 可导入即说明 tokenizers 版本匹配；导入失败（如 tokenizers 版本冲突）时按
# transformers 自己的依赖约束重装，先清掉 vendor 里不兼容的旧 tokenizers。
if ! PYTHONPATH="$VENDOR" "$PY" -c "import transformers" >/dev/null 2>&1; then
  if PYTHONPATH="$VENDOR" "$PY" -c "import torch" >/dev/null 2>&1; then
    echo "[core] 修复/安装 transformers 及其依赖（按 transformers 约束解析 tokenizers，不重装 torch）"
    rm -rf "$VENDOR/tokenizers" "$VENDOR"/tokenizers-*.dist-info "$VENDOR"/tokenizers-*.data 2>/dev/null || true
    "$PY" -m pip install "${PIP_OPTS[@]}" --upgrade transformers
  else
    echo "[core] 未装 torch，跳过 transformers 补齐（llm_local 需先运行 setup_gpu_env.sh 或安装 torch）"
  fi
else
  echo "[core] transformers 可用"
fi

if [ "$MODE" = "minimal" ]; then
  echo "[minimal] 跳过语音依赖（Silero/faster-whisper/Piper）与模型下载；P7.2 llm_local 自动测量只需要核心依赖"
  exit 0
fi

if ! PYTHONPATH="$VENDOR" "$PY" -c "import onnxruntime, ctranslate2, av, faster_whisper, silero_vad" >/dev/null 2>&1; then
  echo "[voice] 安装语音依赖（onnxruntime/ctranslate2/av/faster-whisper/silero-vad 等，no-deps）"
  "$PY" -m pip install "${PIP_OPTS[@]}" --no-deps --upgrade \
    onnxruntime ctranslate2 av faster-whisper silero-vad scipy \
    protobuf flatbuffers coloredlogs numpy
else
  echo "[voice] 语音依赖已存在"
fi

# Piper 仅需在 P7_TTS=piper 时使用；某些镜像源没有 piper-phonemize，失败不应阻断语音 ASR/VAD 与浏览器 TTS。
if ! PYTHONPATH="$VENDOR" "$PY" -c "import piper, piper_phonemize" >/dev/null 2>&1; then
  echo "[piper] 安装 piper-tts==1.2.0（MIT）+ piper-phonemize==1.1.0（MIT）；失败不影响 llm_local/浏览器 TTS"
  if ! "$PY" -m pip install "${PIP_OPTS[@]}" --no-deps --upgrade "piper-tts==1.2.0" "piper-phonemize==1.1.0"; then
    echo "警告：当前 pip 源缺少 piper-phonemize，尝试从 ${P7_EXTRA_INDEX_URL:-https://pypi.org/simple} 回退安装" >&2
    if ! "$PY" -m pip install "${PIP_OPTS[@]}" --no-deps --upgrade \
      --extra-index-url "${P7_EXTRA_INDEX_URL:-https://pypi.org/simple}" \
      "piper-tts==1.2.0" "piper-phonemize==1.1.0"; then
      echo "警告：Piper 仍未安装；P7_TTS=piper 不可用。piper-phonemize 1.1.0 只有部分 Python 版本的 wheel（如 cp310；当前 $($PY --version 2>&1) 常见为 3.12+ 无 wheel）。P7_TTS=browser 的 P7.2 真机门禁与自动测量不受影响。" >&2
    fi
  fi
else
  echo "[piper] piper 依赖已存在"
fi

if PYTHONPATH="$VENDOR" "$PY" -c "import silero_vad" >/dev/null 2>&1; then
  echo "[silero] 校验 Silero VAD（ONNX 模型随 silero-vad 包内置）"
  PYTHONPATH="$VENDOR" "$PY" - <<'PY'
from silero_vad import load_silero_vad
m = load_silero_vad(onnx=True)
print("silero_vad ONNX ok:", type(m).__name__)
PY
else
  echo "警告：silero_vad 未安装，P7_VAD=silero 不可用；stub VAD/llm_local 仍可用" >&2
fi

if [ "${P7_SKIP_MODELS:-0}" != "1" ]; then
  echo "[models] 下载 faster-whisper ${P7_ASR_MODEL:-base} 模型与冒烟样本到 .cache（不入库）"
  export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
  export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
  export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  mkdir -p "$ROOT/.cache/models/faster-whisper" "$ROOT/.cache/p7/samples"
  if PYTHONPATH="$VENDOR" "$PY" -c "import faster_whisper" >/dev/null 2>&1; then
    PYTHONPATH="$VENDOR" "$PY" - <<PY
from faster_whisper import WhisperModel
WhisperModel("${P7_ASR_MODEL:-base}", device="cpu", compute_type="int8",
             download_root="$ROOT/.cache/models/faster-whisper")
print("faster-whisper model ok")
PY
  else
    echo "警告：faster-whisper 未安装，跳过 ASR 模型下载" >&2
  fi
  if [ ! -f "$ROOT/.cache/p7/samples/asr_dummy.flac" ]; then
    fetch_url "$HF_ENDPOINT/datasets/Narsil/asr_dummy/resolve/main/1.flac" \
      "$ROOT/.cache/p7/samples/asr_dummy.flac" || \
      echo "警告：样本下载失败（仅影响 real 冒烟；stub 冒烟不受影响）" >&2
  fi
  echo "[models] 下载 Piper 声音模型 en_US-ljspeech-high（piper-tts 1.2.0 MIT、piper-phonemize MIT、LJSpeech public domain）"
  mkdir -p "$ROOT/.cache/models/piper/en_US-ljspeech-high"
  for f in en_US-ljspeech-high.onnx en_US-ljspeech-high.onnx.json; do
    if [ ! -f "$ROOT/.cache/models/piper/en_US-ljspeech-high/$f" ]; then
      fetch_url "$HF_ENDPOINT/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/high/$f" \
        "$ROOT/.cache/models/piper/en_US-ljspeech-high/$f" || \
        echo "警告：Piper 声音模型下载失败（仅影响 tts_piper 冒烟/本地 TTS）" >&2
    fi
  done
else
  echo "[models] 跳过模型下载（P7_SKIP_MODELS=1）"
fi
echo "完成：P7 依赖与模型就绪（.cache，不入库；P7_DEPS=$MODE）"
