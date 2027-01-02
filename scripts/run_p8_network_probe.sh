#!/usr/bin/env bash
# P8 本地网络抖动注入探测（非真实网络样本/非正式门禁）。
# 通过 tools/p8_jitter_proxy.py 注入延迟/抖动/突发停顿，量化 WS PCM16 路径余量；
# 门禁阈值按原口径，注入下可能未通过（用于量化，不作正式门禁结论）。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "P8 网络注入探测：delay=${P8_NET_DELAY_MS:-50}ms jitter=${P8_NET_JITTER_MS:-30}ms burst=${P8_NET_BURST_PAUSE_MS:-250}ms/${P8_NET_BURST_EVERY_MS:-2000}ms runs=${P8_NET_RUNS:-2} turns=${P8_NET_TURNS:-2}"
python3 tools/p8_sim_user.py \
  --runs "${P8_NET_RUNS:-2}" --turns "${P8_NET_TURNS:-2}" \
  --net-delay-ms "${P8_NET_DELAY_MS:-50}" \
  --net-jitter-ms "${P8_NET_JITTER_MS:-30}" \
  --net-burst-every-ms "${P8_NET_BURST_EVERY_MS:-2000}" \
  --net-burst-pause-ms "${P8_NET_BURST_PAUSE_MS:-250}" \
  --metrics reports/p8_network_probe_metrics.json \
  --report reports/p8_network_probe_report.md
code=$?
echo "P8 网络注入探测退出码：$code（注入下门禁未通过属测量结果，不替代正式门禁）"
exit 0
