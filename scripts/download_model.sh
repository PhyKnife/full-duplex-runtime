#!/usr/bin/env bash
# 下载基座模型（默认 Qwen3-4B-Instruct-2507）；先 huggingface.co，失败自动回退 hf-mirror
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"

model_complete() {  # 完整性判据：config + 权重分片齐全 + 分片总大小与 index 一致 + tokenizer；残留 .incomplete 只告警
  local d="$1"
  local inc=""
  [ -f "$d/config.json" ] || { echo "缺少 config.json"; return 1; }
  if [ -f "$d/model.safetensors.index.json" ]; then
    python3 - "$d" <<'PY' || return 1
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
idx = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
shards = sorted(set((idx.get("weight_map") or {}).values()))
bad = [s for s in shards if not (d / s).is_file() or (d / s).stat().st_size == 0]
if bad:
    print("缺少权重分片或为空: " + ", ".join(bad))
    sys.exit(1)
total = (idx.get("metadata") or {}).get("total_size")
got = sum((d / s).stat().st_size for s in shards)
if total and got < int(total):
    print("权重未下完: %d / %d 字节" % (got, int(total)))
    sys.exit(1)
print("权重分片齐全: %d 个, %d 字节" % (len(shards), got))
PY
  else
    if ! ls "$d"/*.safetensors >/dev/null 2>&1; then
      echo "缺少权重文件 *.safetensors"
      return 1
    fi
  fi
  if [ ! -f "$d/tokenizer.json" ] && [ ! -f "$d/tokenizer_config.json" ]; then
    echo "缺少 tokenizer 文件（tokenizer.json / tokenizer_config.json）"
    return 1
  fi
  # 旧实现把任何 .incomplete 都判为不完整；中断重下后可能残留旧残片但目标文件已齐全，
  # 因此这里只告警（真正的完整性由上面对目标分片的存在性与大小判断保证）。
  inc="$(find "$d/.cache/huggingface" -name '*.incomplete' -print -quit 2>/dev/null || true)"
  if [ -n "$inc" ]; then
    echo "注意：存在残留 .incomplete（不据此判失败）: $inc"
  fi
  return 0
}

if [ "${1:-}" = "--check" ]; then
  if model_complete "$MODEL_DIR"; then
    echo "模型完整: $MODEL_DIR"
    exit 0
  fi
  echo "模型缺失或不完整: $MODEL_DIR（上面是缺失项；重跑本脚本可断点续传补齐）"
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
    if model_complete "$MODEL_DIR"; then
      echo "下载完成: $MODEL_DIR"
      exit 0
    fi
    echo "下载返回成功但完整性检查未通过（见上方缺失项），尝试下一个源补齐: $MODEL_DIR" >&2
  fi
  echo "该源失败，换下一个..."
done
echo "模型下载失败：可设代理或手动下载 $MODEL_ID 到 $MODEL_DIR" >&2
exit 1
