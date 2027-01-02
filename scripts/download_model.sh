#!/usr/bin/env bash
# 下载基座模型（默认 Qwen3-4B-Instruct-2507）；先 huggingface.co，失败自动回退 hf-mirror
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"

if [ -f "$MODEL_DIR/config.json" ]; then
  echo "模型已存在: $MODEL_DIR"
  exit 0
fi
mkdir -p "$ROOT/.cache/models"
python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" huggingface_hub hf_xet >/dev/null 2>&1 \
  || python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" huggingface_hub >/dev/null 2>&1 \
  || true

for ep in "${HF_ENDPOINT:-https://huggingface.co}" "https://hf-mirror.com"; do
  echo "尝试从 $ep 下载 $MODEL_ID（支持断点续传；中断后重跑本脚本会继续）..."
  if HF_ENDPOINT="$ep" python3 - "$MODEL_ID" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
  then
    echo "下载完成: $MODEL_DIR"
    exit 0
  fi
  echo "该源失败，换下一个..."
done
echo "模型下载失败：可设代理或手动下载 $MODEL_ID 到 $MODEL_DIR" >&2
exit 1
