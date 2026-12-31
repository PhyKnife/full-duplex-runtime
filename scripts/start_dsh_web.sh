#!/usr/bin/env bash
# 启动 DSH Web 界面，并打印本机 SSH 隧道命令
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/node/bin:$PATH"
cd "$ROOT"
if ! command -v dsh >/dev/null 2>&1; then
  echo "未找到 dsh，请先运行 bash scripts/setup_dsh.sh" >&2
  exit 1
fi
PORT="${DSH_WEB_PORT:-3080}"
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
cat <<EOF
DSH Web 即将启动（工作目录：$ROOT）。
在本地电脑执行 SSH 隧道：
  ssh -N -L ${PORT}:127.0.0.1:${PORT} <user>@${IP}
然后本地浏览器打开： http://127.0.0.1:${PORT}
首次打开按引导登录 DeepSeek 账号，并把工作区选为 $ROOT。
EOF
exec dsh web
