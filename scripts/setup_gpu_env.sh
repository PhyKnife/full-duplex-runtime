#!/usr/bin/env bash
# 检查 GPU，并按需安装 PyTorch/transformers/accelerate 到 .cache/vendor
# 环境变量：SKIP_TORCH=1 跳过安装；TORCH_SPEC="torch==..." 指定版本
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"

echo "== GPU 检查 =="
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
else
  echo "nvidia-smi 不可用（无 GPU 或驱动受限）"
fi
echo "python: $(python3 --version 2>&1)"

if python3 -c "import torch" >/dev/null 2>&1; then
  echo "系统已有 torch，跳过安装"
  python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
else
  if [ "${SKIP_TORCH:-0}" = "1" ]; then
    echo "SKIP_TORCH=1，跳过 torch 安装"
  else
    echo "安装 torch/transformers/accelerate 到 .cache/vendor（约 2-3GB，需要几分钟）"
    SPEC="${TORCH_SPEC:-torch}"
    python3 -m pip install --quiet --disable-pip-version-check --target "$VENDOR" "$SPEC" transformers accelerate
  fi
fi

PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
try:
    import torch
    print('torch', torch.__version__, 'cuda:', torch.cuda.is_available(),
          'device_count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)
except Exception as exc:
    print('torch 未安装或不可用:', exc)
PY
echo "GPU 环境检查完成"
