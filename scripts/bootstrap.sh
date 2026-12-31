#!/usr/bin/env bash
# 新租用 Linux 主机上一键初始化 full-duplex-runtime demo 环境
# 依赖：python3 (>=3.8) + pip、curl、git（Ubuntu 镜像通常自带）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"
DATA="$ROOT/.cache/interactspeech"

echo "[1/6] python: $(python3 --version 2>&1)"
python3 -c 'import sys; assert sys.version_info >= (3, 8)' || { echo "需要 Python 3.8+"; exit 1; }

echo "[2/6] 安装依赖到 .cache/vendor（pyarrow numpy scikit-learn）"
mkdir -p "$ROOT/.cache"
python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" pyarrow numpy scikit-learn
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"

echo "[3/6] 下载 InteractSpeech（约 95MB）"
mkdir -p "$DATA"
for i in 00000 00001 00002; do
  out="$DATA/train-$i.parquet"
  if [ -s "$out" ]; then continue; fi
  ok=0
  for base in "https://huggingface.co" "https://hf-mirror.com"; do
    url="$base/datasets/1f/interactspeech/resolve/main/data/train-$i.parquet"
    if curl -fL --connect-timeout 20 --retry 2 -o "$out.part" "$url"; then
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
