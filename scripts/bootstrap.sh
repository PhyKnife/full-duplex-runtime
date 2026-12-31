#!/usr/bin/env bash
# 新租用 Linux 主机上一键初始化 full-duplex-runtime demo 环境
# 依赖：python3 (>=3.8) + pip；下载优先 curl/wget，缺失时自动回退 python3 内置下载
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
DATA="$ROOT/.cache/interactspeech"

echo "[1/6] python: $(python3 --version 2>&1)"
python3 -c 'import sys; assert sys.version_info >= (3, 8)' || { echo "需要 Python 3.8+"; exit 1; }
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "pip 不可用，尝试 ensurepip..."
  python3 -m ensurepip --upgrade >/dev/null 2>&1 || true
fi

echo "[2/6] 安装依赖到 .cache/vendor（pyarrow numpy scikit-learn）"
mkdir -p "$ROOT/.cache"
if ! python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" pyarrow numpy scikit-learn; then
  echo "pip 安装失败：请检查网络或先安装 python3-pip（apt install python3-pip / yum install python3-pip）" >&2
  exit 1
fi
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"

download_url() {
  local url="$1" out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --connect-timeout 20 --retry 2 -o "$out" "$url" >/dev/null 2>&1 && return 0
  fi
  if command -v wget >/dev/null 2>&1; then
    wget -q --timeout=20 --tries=2 -O "$out" "$url" >/dev/null 2>&1 && return 0
  fi
  python3 - "$url" "$out" <<'PY' || return 1
import ssl, sys, urllib.request
url, out = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    r = urllib.request.urlopen(req, timeout=120)
except ssl.SSLError:
    print('SSL 证书校验失败，改用不校验证书下载（公开数据集）', file=sys.stderr)
    r = urllib.request.urlopen(req, timeout=120, context=ssl._create_unverified_context())
with r, open(out, 'wb') as f:
    while True:
        chunk = r.read(1 << 20)
        if not chunk:
            break
        f.write(chunk)
PY
}

echo "[3/6] 下载 InteractSpeech（约 95MB）"
mkdir -p "$DATA"
for i in 00000 00001 00002; do
  out="$DATA/train-$i.parquet"
  if [ -s "$out" ]; then continue; fi
  ok=0
  for base in "https://huggingface.co" "https://hf-mirror.com"; do
    url="$base/datasets/1f/interactspeech/resolve/main/data/train-$i.parquet"
    if download_url "$url" "$out.part"; then
      mv "$out.part" "$out"; ok=1; break
    fi
    rm -f "$out.part"
  done
  if [ "$ok" -ne 1 ]; then echo "下载失败: train-$i.parquet（可设代理或手动放入 $DATA）"; exit 1; fi
done

echo "[4/6] 转换为事件 IR"
python3 tools/convert_interactspeech.py --out-dir data/derived

echo "[5/6] 单元测试"
python3 -m unittest discover -s tests -t . -q

echo "[6/6] 规则基线回放 + 训练时机头 + 对比报告"
python3 -m replay.cli replay --ir data/derived/interactspeech_val.jsonl \
  --out-log reports/interactspeech_val_rule_log.jsonl \
  --report reports/interactspeech_val_rule_report.md
python3 tools/train_timing_head.py

echo "完成：报告在 reports/interactspeech_val_comparison.md"
