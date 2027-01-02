#!/usr/bin/env bash
# 检查 GPU 并安装与驱动匹配的 torch（按 nvidia-smi 的 CUDA Version 自动选 wheel）
# 环境变量：SKIP_TORCH=1 只检查；TORCH_SPEC / TORCH_INDEX_URL 覆盖；FORCE_REINSTALL=1 强制重装
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENDOR="$ROOT/.cache/vendor"

echo "== GPU 检查 =="
DRIVER_CUDA=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
  DRIVER_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)"
  echo "驱动支持的 CUDA: ${DRIVER_CUDA:-未知}"
else
  echo "nvidia-smi 不可用（无 GPU 或驱动受限）"
fi
echo "python: $(python3 --version 2>&1)"
if [ -z "$DRIVER_CUDA" ]; then
  echo "提示：未识别到驱动 CUDA 版本（本机可能没有 GPU）；下面会按默认 PyPI 安装 torch（体积较大）。仅 CPU 本机测试请设 SKIP_TORCH=1。"
fi

check_cuda_system() { python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; }
check_cuda_vendor() { PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; }

need_install=0
if check_cuda_system; then
  echo "系统 torch 可用:"; python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
elif [ "${SKIP_TORCH:-0}" = "1" ]; then
  echo "SKIP_TORCH=1，跳过 torch 安装"
elif check_cuda_vendor && [ "${FORCE_REINSTALL:-0}" != "1" ]; then
  echo "vendor torch 可用:"
  PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
else
  need_install=1
fi

if [ "$need_install" = "1" ]; then
  echo "清理 vendor 中旧的 torch（若存在）..."
  rm -rf "$VENDOR/torch" "$VENDOR/torchgen" "$VENDOR/functorch" "$VENDOR/triton" \
    "$VENDOR"/torch-*.dist-info "$VENDOR"/torch-*.egg-info \
    "$VENDOR"/nvidia "$VENDOR"/nvidia_*.dist-info "$VENDOR"/triton-*.dist-info 2>/dev/null || true
  if [ "${SKIP_TORCH:-0}" = "1" ]; then
    echo "SKIP_TORCH=1，跳过安装"
  else
    TORCH_SPEC="${TORCH_SPEC:-}"
    TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"
    DEFAULT_TORCH_INDEX_URL=""
    if [ -z "$TORCH_SPEC" ]; then
      case "$DRIVER_CUDA" in
        12.4|12.5) TORCH_SPEC="torch==2.6.0+cu124"; DEFAULT_TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124" ;;
        12.6|12.7) TORCH_SPEC="torch==2.10.0+cu126"; DEFAULT_TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126" ;;
        12.8|12.9|13.*) TORCH_SPEC="torch==2.10.0+cu128"; DEFAULT_TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128" ;;
        12.1|12.2|12.3) TORCH_SPEC="torch==2.5.1+cu121"; DEFAULT_TORCH_INDEX_URL="https://download.pytorch.org/whl/cu121" ;;
        11.*) TORCH_SPEC="torch==2.6.0+cu118"; DEFAULT_TORCH_INDEX_URL="https://download.pytorch.org/whl/cu118" ;;
        *) TORCH_SPEC="torch"; DEFAULT_TORCH_INDEX_URL="" ;;
      esac
    fi
    if [ -z "$TORCH_INDEX_URL" ]; then TORCH_INDEX_URL="$DEFAULT_TORCH_INDEX_URL"; fi
    echo "安装 $TORCH_SPEC（index: ${TORCH_INDEX_URL:-默认 PyPI}）..."
    echo "提示：CUDA 版 torch + nvidia-* 依赖通常需下载约 1–3GB、耗时数分钟；终端暂时没有输出不代表卡死。"
    echo "      可另开终端查看：ps aux | grep pip ; du -sh /tmp/pip-* ~/.cache/pip（下载中增长；装完后看 du -sh .cache/vendor）"
    echo "      网络慢/不可达：Python 依赖可设 PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/；"
    echo "      torch 轮子可设 TORCH_INDEX_URL（例：https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/，按驱动 CUDA 换 cu 路径）；"
    echo "      GPU 镜像已装好 CUDA torch 时可设 P7_GATE_SKIP_GPU_ENV=1 跳过本脚本。"
    PIP_COMMON=(--disable-pip-version-check --timeout 60 --retries 3 --target "$VENDOR")
    if [ -n "$TORCH_INDEX_URL" ]; then
      python3 -m pip install "${PIP_COMMON[@]}" --extra-index-url "$TORCH_INDEX_URL" "$TORCH_SPEC"
    else
      python3 -m pip install "${PIP_COMMON[@]}" "$TORCH_SPEC"
    fi
  fi
fi

# 系统自带的 CUDA torch 会被上面直接跳过安装，但 transformers/accelerate 仍是 4B 运行必需。
# transformers 按自身依赖约束正常安装（tokenizers 有严格版本区间，不能无约束装最新版）；
# accelerate 用 --no-deps，避免 pip 因依赖解析重复安装/覆盖 torch。
ENSURE_PIP_ARGS=(--disable-pip-version-check --timeout 60 --retries 3 --target "$VENDOR")
if ! PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}" python3 -c "import transformers, accelerate" >/dev/null 2>&1; then
  echo "确保 transformers/accelerate 可用（transformers 按其约束解析依赖；accelerate --no-deps 避免重复安装 torch）..."
  # 清掉不兼容的旧 tokenizers（常见：被无版本约束装成 1.x，与 transformers 要求冲突）
  rm -rf "$VENDOR/tokenizers" "$VENDOR"/tokenizers-*.dist-info "$VENDOR"/tokenizers-*.data 2>/dev/null || true
  python3 -m pip install "${ENSURE_PIP_ARGS[@]}" --upgrade transformers
  python3 -m pip install "${ENSURE_PIP_ARGS[@]}" --no-deps --upgrade accelerate
  python3 -m pip install "${ENSURE_PIP_ARGS[@]}" --upgrade psutil
fi

PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
try:
    import torch
    print('torch', torch.__version__, 'cuda:', torch.cuda.is_available(),
          'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
except Exception as exc:
    print('torch 未安装或不可用:', exc)
PY
echo "GPU 环境检查完成"
