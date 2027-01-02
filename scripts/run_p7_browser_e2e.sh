#!/usr/bin/env bash
# P7 浏览器伪媒体自动端到端（headless Chromium + 合成 440Hz 伪麦克风；CPU/stub，约 30–60s）。
# 覆盖：真实浏览器采集/AudioWorklet/WS/心跳保活（idle 超时下仍连接）、duplex AEC 检查协议、断线降级不自动重试、
#       browser_pcm_playback（服务端 Piper PCM + WebAudio ServerPcmPlayer；需 .cache 下 Piper 模型，会话建立时预加载）。
# 产物：reports/p7_browser_e2e_report.md / .json；会话时间轴在 .cache/p7/sessions/（不入库）。
# 依赖在 .cache（不入库）：
#   PYTHONPATH=.cache/vendor python3 -m pip install --target .cache/vendor playwright
#   PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/ms-playwright" PYTHONPATH=.cache/vendor python3 -m playwright install chromium
# 注意：不是真实麦克风/扬声器/AEC 人工验收，不能替代 docs/P7_1_MANUAL_ACCEPTANCE.md 与 P7.2 正式门禁。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$ROOT/.cache/ms-playwright}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! PYTHONPATH="$ROOT/.cache/vendor:$ROOT" python3 -c "import fastapi, websockets" >/dev/null 2>&1; then
  echo "缺少 P7 依赖，先运行 bash scripts/setup_p7_env.sh" >&2
  exit 1
fi
if ! PYTHONPATH="$ROOT/.cache/vendor:$ROOT" python3 -c "import playwright" >/dev/null 2>&1; then
  echo "缺少 Playwright（不入库）：PYTHONPATH=.cache/vendor python3 -m pip install --target .cache/vendor playwright" >&2
  exit 1
fi
if [ ! -d "$PLAYWRIGHT_BROWSERS_PATH" ]; then
  echo "缺少 Chromium（不入库）：PLAYWRIGHT_BROWSERS_PATH=$PLAYWRIGHT_BROWSERS_PATH PYTHONPATH=.cache/vendor python3 -m playwright install chromium" >&2
  exit 1
fi

SCENARIO_ARGS=()
if [ -n "${P7_E2E_SCENARIOS:-}" ]; then
  for s in $P7_E2E_SCENARIOS; do SCENARIO_ARGS+=(--scenario "$s"); done
fi

python3 tools/p7_browser_e2e.py \
  "${SCENARIO_ARGS[@]}" \
  --metrics reports/p7_browser_e2e_metrics.json \
  --report reports/p7_browser_e2e_report.md
echo "完成：reports/p7_browser_e2e_report.md、reports/p7_browser_e2e_metrics.json"
echo "注意：这是伪媒体自动验证，不是真实设备人工验收；人工验收仍按 docs/P7_1_MANUAL_ACCEPTANCE.md 另行进行。"
echo "仍需人工/设备：真实麦克风/扬声器听感、真实房间 AEC、Android/iPhone；P7.2 正式门禁不得用本结果替代。"
