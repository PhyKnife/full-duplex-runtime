#!/usr/bin/env bash
# 在租用主机安装 Node（如缺失/版本不够）与 DSH（DeepSeek Harness）
# 环境变量：NODE_VERSION 覆盖 Node 版本；SKIP_DSH_NODE=1 仅检查不装
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/node/bin:$PATH"

need_node=1
if command -v node >/dev/null 2>&1; then
  v="$(node -v | sed 's/^v//')"
  major="${v%%.*}"; rest="${v#*.}"; minor="${rest%%.*}"
  ok=0
  if [ "$major" -gt 26 ] 2>/dev/null; then ok=1; fi
  if [ "$major" -eq 26 ] && [ "$minor" -ge 13 ] 2>/dev/null; then ok=1; fi
  if [ "$major" -eq 24 ] && [ "$minor" -ge 22 ] 2>/dev/null; then ok=1; fi
  if [ "$ok" -eq 1 ]; then need_node=0; fi
fi

if [ "$need_node" -eq 1 ]; then
  version="${NODE_VERSION:-26.15.1}"
  arch="$(uname -m)"
  case "$arch" in x86_64) narch=x64;; aarch64|arm64) narch=arm64;; *) echo "不支持的架构: $arch"; exit 1;; esac
  tarball="node-v${version}-linux-${narch}.tar.gz"
  mkdir -p "$HOME/.local"
  echo "下载 Node v${version}..."
  python3 "$ROOT/scripts/fetch.py" "$HOME/.local/$tarball" \
    "https://nodejs.org/dist/v${version}/${tarball}" \
    "https://npmmirror.com/mirrors/node/v${version}/${tarball}"
  python3 - "$HOME/.local/$tarball" "$HOME/.local" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1], 'r:*') as tf:
    tf.extractall(sys.argv[2])
PY
  ln -sfn "$HOME/.local/node-v${version}-linux-${narch}" "$HOME/.local/node"
  line='export PATH="$HOME/.local/node/bin:$PATH"'
  for rc in "$HOME/.bashrc" "$HOME/.profile"; do
    touch "$rc"
    grep -qF "$line" "$rc" || echo "$line" >> "$rc"
  done
fi

export PATH="$HOME/.local/node/bin:$PATH"
echo "node: $(node -v 2>/dev/null || echo missing) | npm: $(npm -v 2>/dev/null || echo missing)"
if [ "${SKIP_DSH_NODE:-0}" = "1" ]; then exit 0; fi

if ! command -v dsh >/dev/null 2>&1; then
  echo "安装 @deepseek-ai/dsh ..."
  if ! npm install -g @deepseek-ai/dsh --silent; then
    echo "官方 npm 失败，改用 npmmirror 重试..."
    npm install -g @deepseek-ai/dsh --silent --registry https://registry.npmmirror.com
  fi
fi
dsh --version
echo "DSH 安装完成。在仓库目录执行：bash scripts/start_dsh_web.sh"
