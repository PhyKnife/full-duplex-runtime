#!/usr/bin/env bash
# 浏览器服务端 Piper PCM 播放路径的本地网络注入探测（headless Chromium + tools/p8_jitter_proxy.py）。
# 注意：本地代理注入、假音频、headless Chromium，不是真实网络/真实扬声器听感，不替代 P7.1/P7.2 正式门禁。
# 依赖：.cache 下 Playwright/Chromium 与 Piper 模型（不入库）。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$ROOT/.cache/ms-playwright}"

echo "== 基线（无网络注入，browser_pcm_playback）=="
python3 tools/p7_browser_e2e.py --scenario browser_pcm_playback \
  --metrics reports/p7_browser_pcm_baseline_metrics.json \
  --report reports/p7_browser_pcm_baseline_report.md
echo "baseline exit=$?"
echo "== 注入（delay=${P7_PCM_NET_DELAY_MS:-50}ms jitter=${P7_PCM_NET_JITTER_MS:-30}ms burst=${P7_PCM_NET_BURST_PAUSE_MS:-250}ms/${P7_PCM_NET_BURST_EVERY_MS:-2000}ms）=="
python3 tools/p7_browser_e2e.py --scenario browser_pcm_playback \
  --net-delay-ms "${P7_PCM_NET_DELAY_MS:-50}" \
  --net-jitter-ms "${P7_PCM_NET_JITTER_MS:-30}" \
  --net-burst-every-ms "${P7_PCM_NET_BURST_EVERY_MS:-2000}" \
  --net-burst-pause-ms "${P7_PCM_NET_BURST_PAUSE_MS:-250}" \
  --metrics reports/p7_browser_pcm_jitter_metrics.json \
  --report reports/p7_browser_pcm_jitter_report.md
echo "jitter exit=$?"
echo "完成：reports/p7_browser_pcm_baseline_report.md、reports/p7_browser_pcm_jitter_report.md"
echo "注意：这是本地注入 + headless Chromium 的自动探测，非真实网络/真实扬声器听感，不能替代 P7.1/P7.2 正式门禁。"
