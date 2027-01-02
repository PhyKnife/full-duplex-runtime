#!/usr/bin/env bash
# 下载基座模型（默认 Qwen3-4B-Instruct-2507）；先 huggingface.co，失败自动回退 hf-mirror
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"

model_complete() {  # 不只检查 config.json：还要有权重分片且没有 .incomplete 残片
  local d="$1"
  [ -f "$d/config.json" ] || return 1
  if [ -n "$(find "$d/.cache/huggingface" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
    return 1
  fi
  if [ -f "$d/model.safetensors.index.json" ]; then
    python3 - "$d" >/dev/null 2>&1 <<'PY' || return 1
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
idx = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
shards = set((idx.get("weight_map") or {}).values())
sys.exit(0 if shards and all((d / s).exists() for s in shards) else 1)
PY
  else
    ls "$d"/*.safetensors >/dev/null 2>&1 || return 1
  fi
  return 0
}

if [ "${1:-}" = "--check" ]; then
  if model_complete "$MODEL_DIR"; then
    echo "模型完整: $MODEL_DIR"
    exit 0
  fi
  echo "模型缺失或不完整: $MODEL_DIR"
  exit 1
fi

if model_complete "$MODEL_DIR"; then
  echo "模型已存在: $MODEL_DIR"
  exit 0
fi
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "检测到不完整模型（上次下载可能中断），继续补齐（断点续传）: $MODEL_DIR"
fi
mkdir -p "$ROOT/.cache/models"
python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" huggingface_hub hf_xet >/dev/null 2>&1 \
  || python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" huggingface_hub >/dev/null 2>&1 \
  || true

ENDPOINTS=()
for ep in "${HF_ENDPOINT:-https://huggingface.co}" "https://hf-mirror.com"; do
  [ -n "$ep" ] || continue
  case " ${ENDPOINTS[*]:-} " in *" $ep "*) continue ;; esac
  ENDPOINTS+=("$ep")
done
for ep in "${ENDPOINTS[@]}"; do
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
