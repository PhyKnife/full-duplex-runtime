#!/usr/bin/env bash
# 下载基座模型（默认 Qwen3-4B-Instruct-2507）；先 huggingface.co，失败自动回退 hf-mirror
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"

model_complete() {  # 完整性判据：config + 分片存在 + safetensors 头/数据长度校验 + tokenizer；残留 .incomplete 只告警
  local d="$1"
  local inc=""
  [ -f "$d/config.json" ] || { echo "缺少 config.json"; return 1; }
  python3 - "$d" <<'PY' || return 1
import json, pathlib, struct, sys

def check_shard(p):
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                return False, "文件过短"
            n = struct.unpack("<Q", head)[0]
            if n <= 0 or n > 100_000_000:
                return False, "safetensors 头长度异常"
            raw = f.read(n)
        try:
            hdr = json.loads(raw.decode("utf-8"))
        except Exception:
            return False, "safetensors 头不是合法 JSON"
        end = 0
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            off = v.get("data_offsets") or [0, 0]
            end = max(end, int(off[1]))
    except Exception as exc:
        return False, "读取失败: %r" % (exc,)
    expected = 8 + n + end
    if size < expected:
        return False, "文件不完整: %d < %d 字节" % (size, expected)
    return True, size

d = pathlib.Path(sys.argv[1])
index_file = d / "model.safetensors.index.json"
if index_file.is_file():
    idx = json.loads(index_file.read_text(encoding="utf-8"))
    shards = sorted(set((idx.get("weight_map") or {}).values()))
    if not shards:
        print("index 未引用任何权重分片")
        sys.exit(1)
else:
    shards = sorted(p.name for p in d.glob("*.safetensors"))
    if not shards:
        print("缺少权重文件 *.safetensors")
        sys.exit(1)
bad = []
total = 0
for s in shards:
    p = d / s
    if not p.is_file():
        bad.append("%s（缺失）" % s)
        continue
    ok, info = check_shard(p)
    if ok:
        total += info
    else:
        bad.append("%s（%s）" % (s, info))
if bad:
    print("权重分片不完整: " + "; ".join(bad))
    sys.exit(1)
print("权重分片齐全: %d 个, %d 字节（safetensors 头/数据长度校验通过）" % (len(shards), total))
PY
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
