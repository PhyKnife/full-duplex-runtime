#!/usr/bin/env bash
# 在租用主机上配置 GitHub SSH 推送（只需运行一次；之后 clone/push 走 SSH）
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
key="$HOME/.ssh/id_ed25519"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [ ! -f "$key" ]; then
  ssh-keygen -t ed25519 -C "dsh-gpu-host" -f "$key" -N ""
fi
mkdir -p "$HOME/.ssh"
touch "$HOME/.ssh/known_hosts" && chmod 600 "$HOME/.ssh/known_hosts"
ssh-keyscan -t rsa,ecdsa,ed25519 github.com >> "$HOME/.ssh/known_hosts" 2>/dev/null || true
git remote set-url origin git@github.com:PhyKnife/full-duplex-runtime.git
echo "请把下面这把公钥加到 GitHub → Settings → SSH and GPG keys（只需一次）："
cat "$key.pub"
echo
echo "添加后运行 ssh -T git@github.com，看到 Hi PhyKnife! 即可 git push。"
