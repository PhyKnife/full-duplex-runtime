# 在租用主机 / GPU 主机上工作（一键配置 + AI 接手）

目标：任何一台新租用的 Linux 主机，只需要 clone 仓库 + 运行一条脚本，就能复现 demo；需要 AI 协助时，在主机上装 DSH 后直接让它读仓库文档即可。

## 1. 最简初始化（人工 3 步）

```bash
git clone https://github.com/PhyKnife/full-duplex-runtime.git
cd full-duplex-runtime
bash scripts/bootstrap.sh
```

`scripts/bootstrap.sh` 会：装 Python 依赖到 `.cache/vendor`（不污染系统）→ 下载 InteractSpeech（ huggingface 失败自动回退 hf-mirror）→ 转事件 IR → 跑 26 个单元测试 → 规则基线回放 → 训练时机头 → 生成对比报告。

镜像选择：优先 **Ubuntu 22.04 + PyTorch 2.x + Python 3.10 + CUDA 12.x** 的平台预装镜像；不要 CentOS 7。实际当前 demo 只用 CPU，Python 3.8+ 即可。

## 2. 让云主机可以 push 到 GitHub（一次性）

```bash
bash scripts/setup_git_push.sh
```
脚本会生成/复用 `~/.ssh/id_ed25519`、写入 GitHub 主机指纹、把 origin 切到 SSH，并打印公钥；把公钥加到 GitHub Settings → SSH and GPG keys 后，`ssh -T git@github.com` 看到 `Hi PhyKnife!` 即可。

也可以继续用 HTTPS：`git config --global credential.helper store`，首次 push 时按提示输入 GitHub 用户名 + PAT（无需 SSH）。

别忘了设置提交身份：

```bash
git config user.name "Frank Li" && git config user.email "frankanepc@gmail.com"
```

## 3. 在云主机上装 DSH（让 AI 直接配置与继续开发）

DSH（DeepSeek Harness）要求 Node `^24.22.3 || >=26.13.1`（当前本机为 Node 26）。

```bash
# 安装 nvm 与 Node 26
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
source "$HOME/.nvm/nvm.sh"
nvm install 26
# 安装 DSH（npm 慢可先 npm config set registry https://registry.npmmirror.com）
npm install -g @deepseek-ai/dsh
dsh --version
```

启动 Web 界面（推荐）：

```bash
cd ~/full-duplex-runtime
dsh web
```

云主机通常没有浏览器：在本地电脑开一个 SSH 端口转发，再在本机浏览器访问：

```bash
ssh -N -L 3080:127.0.0.1:3080 <user>@<云主机>
# 浏览器打开 http://127.0.0.1:3080 ，首次按引导登录 DeepSeek 账号并选择工作区
```

如果希望无人值守跑一条任务（需已完成登录）：

```bash
dsh headless "先读 AGENTS.md、docs/PLAN.md、docs/DEMO.md、data/README.md，再运行 bash scripts/bootstrap.sh 并报告结果"
```

> 安全提示：只把 3080 端口通过 SSH 隧道暴露在本机，不要对公网开放；不要复制本地凭据文件到云主机。

## 4. 给云主机 AI 的开场指令（可直接粘贴）

```
你是运行在租用 GPU 主机上的开发 agent，工作目录是 full-duplex-runtime 仓库。
先读 AGENTS.md、docs/PLAN.md、docs/DEMO.md、docs/IR_v0.1.md、data/README.md。
然后运行 bash scripts/bootstrap.sh，确认 26 个测试通过、reports/interactspeech_val_comparison.md 已生成。
之后按 docs/PLAN.md 的 GPU 相关部分（P2/P3/P4/P7–P9）推进；先报告环境（python、GPU、显存、磁盘）再动手。
```

## 5. 后续 GPU 依赖（P2/P3 起再装）

```bash
python3 -m pip install --target .cache/vendor torch transformers accelerate  # 按平台镜像情况也可直接 pip install
nvidia-smi
```

## 6. 检查清单

- [ ] `python3 --version` ≥ 3.8（推荐 3.10/3.11）
- [ ] `bash scripts/bootstrap.sh` 最后输出“完成”，`reports/interactspeech_val_comparison.md` 存在
- [ ] `python3 -m unittest discover -s tests -t .` 全绿
- [ ] 需要 push 时 `ssh -T git@github.com` 正常（或配置了 HTTPS credential）
- [ ] 需要 AI 时 `dsh web` 可启动、SSH 隧道可访问
- [ ] 注意：`data/derived/`、`.cache/` 不入库，换主机后重新由 `bootstrap.sh` 生成
