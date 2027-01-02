#!/usr/bin/env bash
# 新 GPU 镜像一键准备 + 启动 P7.2 真机门禁服务（Qwen3-4B + 真实 VAD/ASR + Piper/浏览器 TTS）。
# 用法（在 GPU 主机仓库根目录 /root/full-duplex-runtime）：
#   bash scripts/run_p7_2_device_gate_gpu.sh check     # 只准备/检查环境与模型，不启动服务
#   bash scripts/run_p7_2_device_gate_gpu.sh ptt       # 阶段 A：真机 PTT（默认；可先看 docs/P7_2_DEVICE_GATE.md）
#   bash scripts/run_p7_2_device_gate_gpu.sh duplex    # 阶段 B：真机 duplex + AEC
#   P7_TTS=piper bash scripts/run_p7_2_device_gate_gpu.sh ptt   # 服务端 Piper PCM 播放（可选）
#
# 新镜像首次（还没有仓库）：
#   git clone https://github.com/PhyKnife/full-duplex-runtime.git /root/full-duplex-runtime
#   cd /root/full-duplex-runtime && bash scripts/run_p7_2_device_gate_gpu.sh check
#
# 环境变量：
#   P7_GATE_SKIP_SETUP=1   跳过 git pull / GPU+P7 依赖 / 模型下载（已准备好的镜像用）
#   P7_GATE_PULL=0         不 git pull
#   P7_GATE_SKIP_GPU_ENV=1 跳过 scripts/setup_gpu_env.sh（torch 已就绪时自动跳过安装）
#   P7_AUTO_DOWNLOAD=0     4B 模型缺失时不自动下载（默认 1 自动尝试下载）
#   P7_GATE_SETUP_TIMEOUT_S=7200  单步准备（torch/P7 依赖/模型下载）的超时秒数（0=不限时；模型约 8GB，慢链路可能数十分钟）
#   P7_TTS=browser|piper   默认 browser；piper 需 .cache 下声音模型（setup 会下载）
#   P7_ASR_MODEL=small     默认 small（4090 推荐）；安装/校验 faster-whisper 模型
#   P7_ASR_DEVICE=cuda|cpu faster-whisper 设备（默认 cuda；4090 上 GPU 显著降低 ASR 收尾与首音频延迟）
#   P7_ASR_COMPUTE_TYPE=int8_float16|int8   ASR 计算类型（默认：cuda→int8_float16，cpu→int8）
#   P7_PORT=8000           监听 127.0.0.1:PORT（默认仅本机，不暴露公网）
#   P7_GATE_BIND_HOST=127.0.0.1|0.0.0.0  监听地址；用云平台隧道/端口映射（代理从实例外部连）时设 0.0.0.0
#   P7_LLM_MODEL=/path/Qwen3-4B-Instruct-2507  P7_LLM_MAX_NEW_TOKENS=96  等
#
# 说明：不替代正式门禁；详细真机操作/回传见 docs/P7_2_DEVICE_GATE.md。服务日志在 .cache/p7/gate/。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PHASE="${1:-${P7_GATE_PHASE:-ptt}}"
case "$PHASE" in
  ptt|duplex|check) ;;
  *) echo "用法: bash scripts/run_p7_2_device_gate_gpu.sh [check|ptt|duplex]" >&2; exit 2 ;;
esac
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# ctranslate2 在 CUDA 上需要 cuBLAS/cuDNN 动态库（torch 的 nvidia-* 轮子在 vendor/nvidia/*/lib）
NV_LIB_PATH=""
for d in "$ROOT"/.cache/vendor/nvidia/*/lib; do
  if [ -d "$d" ]; then NV_LIB_PATH="${NV_LIB_PATH:+$NV_LIB_PATH:}$d"; fi
done
if [ -n "$NV_LIB_PATH" ]; then
  export LD_LIBRARY_PATH="$ROOT/.cache/vendor:$NV_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

MODEL="${P7_LLM_MODEL:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
ASR_MODEL="${P7_ASR_MODEL:-small}"
ASR_DEVICE="${P7_ASR_DEVICE:-cuda}"
ASR_COMPUTE="${P7_ASR_COMPUTE_TYPE:-}"
if [ -z "$ASR_COMPUTE" ]; then
  if [ "$ASR_DEVICE" = "cuda" ]; then ASR_COMPUTE="int8_float16"; else ASR_COMPUTE="int8"; fi
fi
case "$ASR_DEVICE" in
  cpu|cuda) ;;
  *) echo "错误：P7_ASR_DEVICE 仅支持 cpu 或 cuda（当前: $ASR_DEVICE）" >&2; exit 2 ;;
esac
TTS="${P7_TTS:-browser}"
PORT="${P7_PORT:-8000}"
BIND_HOST="${P7_GATE_BIND_HOST:-127.0.0.1}"
case "$BIND_HOST" in
  127.0.0.1|0.0.0.0) ;;
  *) echo "错误：P7_GATE_BIND_HOST 仅支持 127.0.0.1 或 0.0.0.0（当前: $BIND_HOST）" >&2; exit 2 ;;
esac
PIPER_MODEL="$ROOT/.cache/models/piper/en_US-ljspeech-high/en_US-ljspeech-high.onnx"
mkdir -p "$ROOT/.cache/p7/gate"

echo "================================================================"
echo "P7.2 真机门禁（4090 + 4B + 真实 VAD/ASR）  phase=${PHASE}  tts=${TTS}  asr=${ASR_MODEL}  port=${PORT}"
echo "文档：docs/P7_2_DEVICE_GATE.md（操作/回传/判定口径）；日志：.cache/p7/gate/"
echo "================================================================"

# ---------- 0. 先确认是 GPU 主机（避免在无 GPU 机器上误清理/安装 torch） ----------
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "错误：未检测到可用 GPU（nvidia-smi 不可用）；本脚本仅用于 GPU 主机/新 GPU 镜像。" >&2
  echo "      无 GPU 的本机请勿执行本脚本（setup_gpu_env.sh 会清理旧 torch 并尝试安装 CUDA 版 torch）。" >&2
  exit 1
fi

SETUP_TIMEOUT="${P7_GATE_SETUP_TIMEOUT_S:-7200}"
run_setup() {  # 带可选超时执行准备步骤（0=不限时）；失败/超时给出可操作提示
  local label="$1"; shift
  set +e
  if [ "$SETUP_TIMEOUT" -gt 0 ] 2>/dev/null; then
    timeout "$SETUP_TIMEOUT" "$@"
  else
    "$@"
  fi
  local rc=$?
  set -e
  if [ "$rc" -eq 124 ]; then
    echo "错误：${label} 超时（${SETUP_TIMEOUT}s；0=不限时）。可增大 P7_GATE_SETUP_TIMEOUT_S 重试；已下载的分片会保留，重跑会断点续传；环境已就绪可设 P7_GATE_SKIP_SETUP=1（或只跳过 torch：P7_GATE_SKIP_GPU_ENV=1）" >&2
    exit 1
  elif [ "$rc" -ne 0 ]; then
    echo "错误：${label} 失败（rc=${rc}），见上方输出" >&2
    exit 1
  fi
}

# ---------- 1. 新镜像准备（可跳过） ----------
if [ "${P7_GATE_SKIP_SETUP:-0}" != "1" ]; then
  echo "== 1/5 同步代码 / 安装 GPU+P7 依赖 / 模型 =="
  if [ "${P7_GATE_PULL:-1}" = "1" ]; then
    git pull --rebase --autostash origin main || {
      echo "git pull 失败：检查网络/SSH；已有代码可设 P7_GATE_PULL=0 跳过（新镜像请先 git clone）" >&2; exit 1; }
  fi
  if [ "${P7_GATE_SKIP_GPU_ENV:-0}" != "1" ]; then
    echo "== 安装 torch/CUDA（CUDA 版 torch + nvidia-* 依赖通常需下载约 1–3GB、耗时数分钟） =="
    echo "   终端暂时没有输出≠卡死；可另开终端看：ps aux | grep pip ; du -sh /tmp/pip-* ~/.cache/pip（下载中增长；装完后看 du -sh .cache/vendor）"
    echo "   已有系统/镜像 CUDA torch 可设 P7_GATE_SKIP_GPU_ENV=1 跳过；网络慢可设 PIP_INDEX_URL（PyPI 镜像）与 TORCH_INDEX_URL（例 https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/，按 CUDA 版本换路径）；单步超时 ${SETUP_TIMEOUT}s（P7_GATE_SETUP_TIMEOUT_S）"
    run_setup "setup_gpu_env.sh" bash scripts/setup_gpu_env.sh
  fi
  run_setup "setup_p7_env.sh" env P7_DEPS="${P7_DEPS:-full}" P7_ASR_MODEL="$ASR_MODEL" bash scripts/setup_p7_env.sh
  if ! MODEL_DIR="$MODEL" bash scripts/download_model.sh --check >/dev/null 2>&1; then
    if [ "${P7_AUTO_DOWNLOAD:-1}" = "1" ]; then
      echo "4B 模型缺失或不完整，下载/续传到 $MODEL ..."
      run_setup "download_model.sh" env MODEL_DIR="$MODEL" bash scripts/download_model.sh
    else
      echo "缺少 4B 模型: $MODEL（设 P7_AUTO_DOWNLOAD=1 或 MODEL_DIR=$MODEL bash scripts/download_model.sh）" >&2
      exit 1
    fi
  fi
else
  echo "== 1/5 跳过环境准备（P7_GATE_SKIP_SETUP=1） =="
fi

# ---------- 2. 检查 GPU / 模型 ----------
echo "== 2/5 检查 GPU/CUDA 与模型 =="
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "错误：nvidia-smi 不可用（需要 GPU 主机运行 4B+真实 VAD/ASR；本脚本用于 4090/GPU 镜像）" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python3 - <<'PY'
import sys
try:
    import torch
except Exception as exc:
    print("错误：torch 不可用：%r（先运行 bash scripts/setup_gpu_env.sh）" % (exc,), file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("错误：torch.cuda.is_available()=False（GPU 镜像/驱动/torch 不匹配；见 scripts/setup_gpu_env.sh）", file=sys.stderr)
    sys.exit(1)
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0),
      "| VRAM GB", round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1))
# 运行时依赖预检（新 GPU 镜像常见缺 numpy/transformers/silero_vad/faster_whisper）
for mod in ("numpy", "transformers", "silero_vad", "faster_whisper"):
    try:
        m = __import__(mod)
        print(mod, getattr(m, "__version__", "ok"))
    except Exception as exc:
        print("错误：%s 不可用：%r（运行 bash scripts/setup_p7_env.sh 补齐，或勿跳过准备步骤）" % (mod, exc), file=sys.stderr)
        sys.exit(1)
PY
# faster-whisper 设备预检：默认 cuda（4090 GPU）失败会明确报错，避免回退 CPU 跑出很慢的数字
if ! P7_ASR_DEVICE="$ASR_DEVICE" P7_ASR_COMPUTE_TYPE="$ASR_COMPUTE" P7_ASR_MODEL="$ASR_MODEL" python3 - <<'PY'
import os, pathlib, sys
from faster_whisper import WhisperModel
dev = os.environ.get("P7_ASR_DEVICE", "cuda")
ct = os.environ.get("P7_ASR_COMPUTE_TYPE", "int8_float16")
model = os.environ.get("P7_ASR_MODEL", "small")
try:
    WhisperModel(model, device=dev, compute_type=ct,
                 download_root=str(pathlib.Path(".cache") / "models" / "faster-whisper"))
except Exception as exc:
    print("错误：faster-whisper 预检失败（device=%s compute=%s）: %r" % (dev, ct, exc), file=sys.stderr)
    print("  若用 CUDA：确认驱动与 cuDNN/cuBLAS（.cache/vendor/nvidia/*/lib；缺可 pip install --target .cache/vendor nvidia-cublas-cu12 nvidia-cudnn-cu12）；也可显式 P7_ASR_DEVICE=cpu（会明显变慢）", file=sys.stderr)
    sys.exit(1)
print("faster-whisper 预检 OK: model=%s device=%s compute=%s" % (model, dev, ct))
PY
then
  echo "错误：ASR 预检失败（P7_ASR_DEVICE=$ASR_DEVICE P7_ASR_COMPUTE_TYPE=$ASR_COMPUTE）；可设 P7_ASR_DEVICE=cpu 回退但会明显变慢" >&2
  exit 1
fi
if ! MODEL_DIR="$MODEL" bash scripts/download_model.sh --check >/dev/null 2>&1; then
  echo "错误：缺少或不完整的 4B 模型：$MODEL（用 MODEL_DIR=\"$MODEL\" bash scripts/download_model.sh --check 可看到具体缺失项；P7_AUTO_DOWNLOAD=1 运行续传；模型不进 Git）" >&2
  exit 1
fi
if [ "$ASR_MODEL" != "stub" ] && ! ls -d "$ROOT/.cache/models/faster-whisper"/*"$ASR_MODEL"* >/dev/null 2>&1; then
  echo "错误：缺少 faster-whisper $ASR_MODEL 模型（运行 P7_ASR_MODEL=$ASR_MODEL bash scripts/setup_p7_env.sh 下载；.cache 不入库）" >&2
  exit 1
fi
if [ "$TTS" = "piper" ] && [ ! -f "$PIPER_MODEL" ]; then
  echo "错误：P7_TTS=piper 但缺少 Piper 声音模型：$PIPER_MODEL（运行 P7_ASR_MODEL=$ASR_MODEL bash scripts/setup_p7_env.sh 下载，或改用 P7_TTS=browser）" >&2
  exit 1
fi
if [ "$TTS" = "piper" ] && ! python3 -c "import piper" >/dev/null 2>&1; then
  echo "错误：P7_TTS=piper 但 piper 不可用（piper-phonemize 1.1.0 无当前 Python 版本 wheel，常见于 3.12+）；改用 P7_TTS=browser，或换 Python 3.10/3.11 环境" >&2
  exit 1
fi
echo "模型就绪：4B=$MODEL | ASR=$ASR_MODEL($ASR_DEVICE/$ASR_COMPUTE) | TTS=$TTS"
if [ "$PHASE" = "check" ]; then
  echo "环境/模型检查通过（未启动服务）。下一步：bash scripts/run_p7_2_device_gate_gpu.sh ptt 或 duplex"
  exit 0
fi

# ---------- 3. 启动服务（仅本机监听；用 SSH 隧道给本机 Chrome） ----------
echo "== 3/5 启动服务 =="
LOG="$ROOT/.cache/p7/gate/p7_2_gate_${PHASE}_$(date +%Y%m%d-%H%M%S).log"
MODE_ENV=("P7_MODE=ptt")
if [ "$PHASE" = "duplex" ]; then
  MODE_ENV=("P7_MODE=duplex" "P7_AEC_CHECK=1")
fi
env \
  P7_LLM=qwen3-4b \
  P7_LLM_MODEL="$MODEL" \
  P7_LLM_DEVICE="${P7_LLM_DEVICE:-cuda}" \
  P7_LLM_DTYPE="${P7_LLM_DTYPE:-bfloat16}" \
  P7_LLM_MAX_NEW_TOKENS="${P7_LLM_MAX_NEW_TOKENS:-96}" \
  P7_LLM_ADAPTER="${P7_LLM_ADAPTER:-}" \
  P7_VAD=silero \
  P7_ASR=faster-whisper P7_ASR_MODEL="$ASR_MODEL" P7_ASR_LANGUAGE="${P7_ASR_LANGUAGE:-zh}" \
  P7_ASR_DEVICE="$ASR_DEVICE" P7_ASR_COMPUTE_TYPE="$ASR_COMPUTE" \
  P7_ASR_PARTIAL_MS="${P7_ASR_PARTIAL_MS:-1500}" \
  P7_TTS="$TTS" \
  P7_HOST="$BIND_HOST" P7_PORT="$PORT" \
  P7_POLICY="${P7_POLICY:-sft}" \
  "${MODE_ENV[@]}" \
  bash scripts/run_p7_demo.sh > "$LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "正在停止服务（PID $SERVER_PID）..."
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
echo "服务 PID=$SERVER_PID，日志：$LOG"
echo "等待 /health 就绪（首次启动含模型加载/预热，最多 180s）..."

# ---------- 4. 等服务就绪（检查 CUDA/preload） ----------
HEALTH=""
for i in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "错误：服务提前退出，日志尾部：" >&2
    tail -80 "$LOG" >&2 || true
    exit 1
  fi
  if HEALTH="$(PORT="$PORT" python3 - <<'PY' 2>/dev/null
import json, os, sys, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:%s/health" % os.environ["PORT"], timeout=2) as resp:
        d = json.loads(resp.read().decode("utf-8"))
except Exception:
    sys.exit(1)
if not d.get("ok") or not d.get("llm_preloaded"):
    sys.exit(2)
print(json.dumps(d, ensure_ascii=False))
PY
)"; then
    if [ -n "$HEALTH" ]; then break; fi
  fi
  sleep 1
done
if [ -z "$HEALTH" ]; then
  echo "错误：等待 /health 超时；日志尾部：" >&2
  tail -80 "$LOG" >&2 || true
  exit 1
fi
HEALTH_JSON="$HEALTH" python3 - <<'PY'
import json, os
d = json.loads(os.environ.get("HEALTH_JSON") or "{}")
print("健康检查：mode=%s llm=%s preloaded=%s load_ms=%s warmup_ms=%s vad=%s asr=%s(%s/%s/%s) tts=%s aec_check=%s active_sessions=%s" % (
    d.get("mode"), d.get("llm"), d.get("llm_preloaded"), d.get("llm_load_ms"), d.get("llm_warmup_ms"),
    d.get("vad"), d.get("asr"), d.get("asr_model"), d.get("asr_device"), d.get("asr_compute_type"),
    d.get("tts"), d.get("aec_check"), d.get("active_sessions")))
PY

# ---------- 5. 操作提示 ----------
echo "== 4/5 服务已就绪 =="
if [ "$BIND_HOST" = "127.0.0.1" ]; then
  ACCESS_HINT="本机（Windows/桌面）建 SSH 隧道：
    ssh -N -L ${PORT}:127.0.0.1:${PORT} <user>@<主机 IP> [-p SSH端口]
  然后 Chrome 打开：http://127.0.0.1:${PORT}/"
else
  ACCESS_HINT="已绑定 ${BIND_HOST}（供云平台隧道/端口映射）：在平台隧道中把远端端口填 ${PORT}，用平台给出的地址访问。
  注意：页面与 /ws 无鉴权；测完立刻 Ctrl-C 并关闭隧道，不要长期对公网开放。"
fi
cat <<MSG
- 监听 ${BIND_HOST}:${PORT}（默认 127.0.0.1 仅本机，不公网暴露）。
- ${ACCESS_HINT}
- 按 docs/P7_2_DEVICE_GATE.md 执行阶段 ${PHASE} 的真机操作（PTT 3 轮 / duplex+AEC / 打断/附和/按钮）。
- 结束后按 Ctrl-C 停服务；收集证据（在 GPU 主机另开终端）：
    PYTHONPATH=.cache/vendor:. python3 tools/align_audio_timeline.py --session .cache/p7/sessions/<session_id> [--strict]
    PYTHONPATH=.cache/vendor:. python3 tools/p7_2_device_evidence.py \\
      --session .cache/p7/sessions/<sidA> --session .cache/p7/sessions/<sidB> \\
      --metrics reports/p7_2_device_gate_metrics.json --report reports/p7_2_device_gate_report.md \\
      --title "4090+真机 phase=${PHASE}"
- 把 session_id/log_hash、AEC 结果、align/证据报告、人工听感回传；费用/时长记 reports/demo_budget.md；停实例、关隧道。
- 若换了新 GPU 镜像：重新执行本脚本（或 P7_GATE_SKIP_SETUP=1 跳过已就绪准备）；模型/依赖/录音只在 .cache，不入库。
MSG
echo "== 5/5 等待服务运行（Ctrl-C 停止） =="
wait "$SERVER_PID"
