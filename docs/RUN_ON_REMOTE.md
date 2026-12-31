# 在租用主机 / GPU 主机上工作（一键配置 + AI 接手）

目标：任何一台新租用的 Linux 主机，只需要 clone 仓库 + 运行一条脚本，就能复现 demo；需要 AI 协助时，在主机上装 DSH 后直接让它读仓库文档即可。

## 0. 一键全量（推荐）

```bash
git clone https://github.com/PhyKnife/full-duplex-runtime.git
cd full-duplex-runtime
bash scripts/all_in_one.sh
```

`all_in_one.sh` = `bootstrap.sh`（依赖/数据/测试/时机头/报告）+ `setup_gpu_env.sh`（GPU 检查 + torch/transformers）+ `setup_dsh.sh`（Node 26 + DSH）。可用环境变量跳过某段：`SKIP_BOOTSTRAP=1` / `SKIP_GPU_ENV=1` / `SKIP_DSH=1`；也可只跑单个脚本。

| 脚本 | 作用 |
|---|---|
| `scripts/bootstrap.sh` | 装依赖、下数据、转 IR、测试、规则回放、训练时机头、生成报告 |
| `scripts/setup_gpu_env.sh` | 检查 GPU；缺 torch 时装 torch/transformers/accelerate 到 `.cache/vendor`（`SKIP_TORCH=1` 跳过） |
| `scripts/setup_dsh.sh` | 安装 Node 26（如需要）与 `@deepseek-ai/dsh`（npm 官方失败自动改用 npmmirror） |
| `scripts/start_dsh_web.sh` | 启动 `dsh web` 并打印 SSH 隧道命令 |
| `scripts/setup_git_push.sh` | 生成 SSH key、写 known_hosts、切换 origin 到 SSH |
| `scripts/fetch.py` | 通用下载/解压（不依赖 curl/wget，SSL 失败自动降级） |

## 1. 最简初始化（人工 3 步）

```bash
git clone https://github.com/PhyKnife/full-duplex-runtime.git
cd full-duplex-runtime
bash scripts/bootstrap.sh
```

`scripts/bootstrap.sh` 会：装 Python 依赖到 `.cache/vendor`（不污染系统）→ 下载 InteractSpeech（huggingface 失败自动回退 hf-mirror）→ 转事件 IR → 跑 26 个单元测试 → 规则基线回放 → 训练时机头 → 生成对比报告。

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

DSH（DeepSeek Harness）要求 Node `^24.22.3 || >=26.13.1`。直接跑脚本即可（不依赖 curl）：

```bash
bash scripts/setup_dsh.sh
```

脚本会检测现有 Node 版本；不够就下载 Node 26.15.1 到 `~/.local/node` 并写进 `~/.bashrc`，然后安装 `@deepseek-ai/dsh`（npm 官方失败自动改用 npmmirror 重试）。

启动 Web 界面（推荐）：

```bash
bash scripts/start_dsh_web.sh
```

脚本会在云主机上启动 `dsh web`，并打印 SSH 隧道命令；在本地电脑执行：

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
bash scripts/setup_gpu_env.sh
# 可指定版本：TORCH_SPEC="torch==2.6.0" bash scripts/setup_gpu_env.sh
# 只检查不装：SKIP_TORCH=1 bash scripts/setup_gpu_env.sh
```

## 6. 检查清单

- [ ] `python3 --version` ≥ 3.8（推荐 3.10/3.11）
- [ ] `bash scripts/bootstrap.sh` 最后输出“完成”，`reports/interactspeech_val_comparison.md` 存在
- [ ] `python3 -m unittest discover -s tests -t .` 全绿
- [ ] 需要 push 时 `ssh -T git@github.com` 正常（或配置了 HTTPS credential）
- [ ] 需要 AI 时 `bash scripts/start_dsh_web.sh` 可启动、SSH 隧道可访问
- [ ] 注意：`data/derived/`、`.cache/` 不入库，换主机后重新由 `bootstrap.sh` 生成
