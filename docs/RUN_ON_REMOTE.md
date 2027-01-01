# 在租用主机 / GPU 主机上工作（一键配置 + AI 接手）

目标：任何一台新租用的 Linux 主机，只需要 clone 仓库 + 运行一条脚本，就能复现 demo；需要 AI 协助时，在主机上装 DSH 后直接让它读仓库文档即可。

## 0. 一键全量（推荐）

```bash
git clone https://github.com/PhyKnife/full-duplex-runtime.git
cd full-duplex-runtime
bash scripts/all_in_one.sh
```

`all_in_one.sh` = `bootstrap.sh`（依赖/数据/测试/时机头/报告）+ `setup_gpu_env.sh`（GPU 检查 + 按驱动匹配 torch/transformers）+ `setup_dsh.sh`（Node 26 + DSH）。可用环境变量跳过某段：`SKIP_BOOTSTRAP=1` / `SKIP_GPU_ENV=1` / `SKIP_DSH=1`；可选 4–6 段：`WITH_MODEL=1`（下载 Qwen3-4B，约 8GB）、`WITH_BACKBONE=1`（重跑共享表征时机头，需 GPU）、`WITH_P2=1`（重跑流式/KV 打断实验，需 GPU）。

| 脚本 | 作用 |
|---|---|
| `scripts/bootstrap.sh` | 装依赖、下数据、转 IR、测试、规则回放、训练时机头、生成报告 |
| `scripts/setup_gpu_env.sh` | 检查 GPU；缺 torch 时装 torch/transformers/accelerate 到 `.cache/vendor`（`SKIP_TORCH=1` 跳过） |
| `scripts/setup_dsh.sh` | 安装 Node 26（如需要）与 `@deepseek-ai/dsh`（npm 官方失败自动改用 npmmirror） |
| `scripts/start_dsh_web.sh` | 启动 `dsh web` 并打印 SSH 隧道命令 |
| `scripts/setup_git_push.sh` | 生成 SSH key、写 known_hosts、切换 origin 到 SSH |
| `scripts/fetch.py` | 通用下载/解压（不依赖 curl/wget，SSL 失败自动降级） |
| `scripts/download_model.sh` | 下载 `Qwen/Qwen3-4B-Instruct-2507` 到 `.cache/models/`（HF 失败回退 hf-mirror） |
| `scripts/run_backbone_head.sh` | 抽共享 backbone 表征 + 训练/对比时机头（需 GPU + 模型） |
| `scripts/run_streaming_demo.sh` | P2 流式解码 / 分块预填充 / KV 打断实验（需 GPU + 模型） |
| `scripts/check_env.sh` | 重建后只读自检：python、数据、测试、torch+cuda、模型、报告、dsh |
| `scripts/push_results.sh` | 提交并推送结果（reports / runtime/timing_head / runtime/kv） |
| `scripts/pull_results.sh` | 本地拉取并展示最新报告 |

### 0.1 重启实例 / 新实例重建清单

```bash
# ① 拉代码（公开仓库，HTTPS 不需要登录）
git clone https://github.com/PhyKnife/full-duplex-runtime.git
cd full-duplex-runtime

# ② 推送用的 SSH key（每个新实例一次：运行后把打印的公钥加到 GitHub）
bash scripts/setup_git_push.sh

# ③ 一键重建环境 + 数据 + 测试 + 报告（无 GPU 也可跑）
bash scripts/all_in_one.sh

# ④ 需要 GPU 实验时（模型 8GB 下载 + backbone 抽取/训练 15-30min + P2 约 5min）
WITH_MODEL=1 WITH_BACKBONE=1 WITH_P2=1 bash scripts/all_in_one.sh
#    或分步：bash scripts/download_model.sh && bash scripts/run_backbone_head.sh && bash scripts/run_streaming_demo.sh

# ⑤ 自检 + 推送结果
bash scripts/check_env.sh
bash scripts/push_results.sh
```

**需要人工、不能脚本化的步骤**：平台账号/实例创建；把新实例公钥加到 GitHub（② 后）；DSH 首次浏览器登录；DSH Web 的 SSH 隧道（本地执行 `ssh -N -L 3080:127.0.0.1:3080 <user>@<host>`）。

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

## 5.1 共享 backbone 时机头（Qwen3-4B-Instruct-2507）

基座选型（2026-12-31）：**Qwen3-4B-Instruct-2507**（Apache-2.0，标准 dense + GQA，方便 KV Cache 截断/回滚；4B bf16 约 8GB，RTX 4090 24GB 可推理+LoRA；2507 版默认非思考模式，低延迟）。不建议首个 KV 实验用 Qwen3.5（hybrid Gated DeltaNet + 视觉编码器）。

```bash
bash scripts/run_backbone_head.sh
# 调整样本量：TRAIN_EPS=5000 VAL_EPS=2000 bash scripts/run_backbone_head.sh
```

该脚本依次：

1. `scripts/download_model.sh`：下载到 `.cache/models/Qwen3-4B-Instruct-2507`，先 huggingface.co，失败回退 hf-mirror。
2. `tools/extract_backbone_features.py`：把决策点转成 prompt，用共享 backbone 取最后一层最后 token 的 hidden（2560 维），连同可观测时序特征存成 npz。只使用可观测信息（不含 requires_response/user_cue 等标注字段）。
3. `tools/train_backbone_head.py`：CPU 训练逻辑回归 + 温度校准，并在同一批 val 决策点上对比规则基线、特征时机头。输出 `reports/backbone_head_report.md`。

注意：抽取耗时与 `TRAIN_EPS/VAL_EPS` 线性相关，2000/1000 约 15–30 分钟（RTX 4090）；全量 4.7 万 episode 会非常久，demo 不必跑全量。

## 5.2 P2 流式解码与 KV Cache 打断实验

```bash
bash scripts/run_streaming_demo.sh
bash scripts/push_results.sh
```

脚本用 Qwen3-4B-Instruct-2507 对 InteractSpeech val 中 `ready_to_speak/speak` 的决策构造对话 prompt，测量：

1. 单条流式解码：prefill、TTFT（prefill+首 token）、decode 每 token 延迟与总吞吐；
2. 分块预填充（chunked prefill）与整段 prefill 的耗时对比和首 token 一致性；
3. 打断回滚：生成到 60% 后在最后一个完整句子处截断 KV Cache，丢弃未完成半句，拼接打断段继续生成；与全量重算基线逐 token 对比匹配率，并比较耗时。

产出 `reports/p2_streaming_report.md`、`p2_streaming_metrics.json`、`p2_streaming_samples.json`。可调：`N_PROMPTS=40 MAX_NEW_TOKENS=64 bash scripts/run_streaming_demo.sh`。

重复运行前请注意当前版本（v2）：每条 episode 取历史最长的 `ready_to_speak/speak` 决策，prompt 更长；chunk 自适应（默认 64，prompt 较短时自动缩小）；回滚新增首 token 一致率、首步 logits 最大差、打断响应 TTFT 对比，用于区分数值噪声与真实缓存错误。默认参数已改为 `MAX_NEW_TOKENS=64`、`ROLLBACK_NEW_TOKENS=32`、`CHUNK_SIZE=64`。
## 5.3 鲁棒性消融 + 随机子集公平复测（GPU）

```bash
cd /root/full-duplex-runtime && git pull
bash scripts/run_ablation.sh
bash scripts/push_results.sh
```

内容：按 episode_id 哈希取模随机抽 train/val 子集（默认 TRAIN_EPS=1000/TRAIN_MOD=24、VAL_EPS=500/VAL_MOD=12），`user_partial_text` 三档消融（none / no-partial / partial-1word），分别抽取 Qwen3-4B 共享表征并训练/对比时机头，最后汇总到 `reports/ablation_summary.md`。可调环境变量：`TRAIN_EPS VAL_EPS TRAIN_MOD VAL_MOD MAX_LENGTH BATCH_SIZE`。

## 5.4 P4 事件级 GRPO 微调时机头（CPU，无需 GPU）

```bash
bash scripts/bootstrap.sh     # 或确保 data/derived/interactspeech_{train,val}.jsonl 已存在
bash scripts/run_p4_grpo.sh   # 约 1 分钟；可 CONFIGS="4:3:0.001" 覆盖选参网格
bash scripts/push_results.sh
```

产出 `reports/p4_grpo_report.md`、`p4_grpo_metrics.json` 与 `runtime/timing_head/weights_grpo_v0.1.json`；SFT 头 `weights_v0.1.json` 不被覆盖。设计见 `docs/P4.md`。

## 5.5 P0 基座通用能力基线（GPU，约 15–40 分钟）

```bash
cd /root/full-duplex-runtime && git pull
bash scripts/run_p0_baseline.sh   # MMLU 全量 14042 题 + GSM8K 抽 200 题
bash scripts/push_results.sh
```

用途：微调前记录 `Qwen3-4B-Instruct-2507` 的通用能力基线，供 P5 蒸馏 / LoRA 后的灾难性遗忘对照（语义门禁 ≥0.98×）。输出 `reports/p0_base_baseline.md`、`reports/p0_base_baseline_metrics.json`；数据下载到 `.cache/p0_data/`（不入库）。可调：`MMLU_N=0`（0=全量）、`GSM8K_N=200`（0=全量 1319）、`BATCH_SIZE`、`GSM8K_MAX_NEW`。微调后对照：`COMPARE=reports/p0_base_baseline_metrics.json REPORT=reports/p5_semantic_compare.md METRICS=reports/p5_semantic_compare_metrics.json bash scripts/run_p0_baseline.sh`。设计见 `docs/P0.md`。

## 5.6 P5 多教师蒸馏 pilot（GPU + 标准 API 教师，约 30–60 分钟）

```bash
cd /root/full-duplex-runtime && git pull
# 新 key 只放环境变量（用 read -s 输入，不要发到对话/写入仓库）
read -rsp 'DEEPSEEK_API_KEY: ' DEEPSEEK_API_KEY; echo; export DEEPSEEK_API_KEY
read -rsp 'DASHSCOPE_API_KEY: ' DASHSCOPE_API_KEY; echo; export DASHSCOPE_API_KEY
# Qwen 若走 token-plan 平台（不是百炼 DashScope 默认端点）：
export P5_QWEN_BASE="https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1"
export P5_QWEN_MODEL="qwen3.8-max"
bash scripts/run_p5_pilot.sh
bash scripts/push_results.sh
```

Qwen 教师默认 `qwen3.8-max`（晚间 22:00 后限时 4 折；可选 `P5_QWEN_MODEL=qwen3.8-flash`；不用 `auto` 以保证复现）。若要替换第一教师（默认 DeepSeek 官方）为其他 OpenAI 兼容端点（如 SCNet）：设 `P5_DEEPSEEK_BASE`、`P5_DEEPSEEK_MODEL`，key 仍放 `DEEPSEEK_API_KEY`；报告表头会显示实际模型，缓存按内容哈希+模型+base_url 校验。

流程：构建 200 条 pilot prompt（对话 100 = InteractSpeech train；知识 50 = MMLU validation；数学 50 = GSM8K train；不用 test）→ DeepSeek + Qwen/DashScope 双教师调用 → 兼容性诊断 → 动态加权 → Qwen3-4B + 自定义 LoRA（加权 CE + KL 锚定基座）→ P0 MMLU/GSM8K 对照（≥0.98×）。产出 `reports/p5_compatibility_report.md`、`p5_pilot_summary.md`、`p5_semantic_compare.md`、`p5_training_metrics.json`、`p5_lora_config.json`；adapter 在 `.cache/p5/lora_adapter.pt`（不入库）。设计见 `docs/P5.md`。

## 5.7 P6 GPU 补测（打断 p95 / KV 显存 / 主机延迟复测，约 10–20 分钟）

```bash
cd /root/full-duplex-runtime && git pull
bash scripts/run_p6_gpu.sh      # 重跑 P2（记录打断 p95、KV/显存）+ 审计/门禁（主机 CPU 时机头延迟）
bash scripts/push_results.sh
```

产出更新：`reports/p2_streaming_report.md`、`p2_streaming_metrics.json`、`p6_gate_report.md`、`p6_gate_metrics.json`（门禁的打断 p95 与 KV 内存项应变为“通过”；语音端到端仍待 P7–P9）。

## 5.8 P5 正式结论（语义裁判 + held-out，GPU+API，约 30–45 分钟）

```bash
cd /root/full-duplex-runtime && git pull
# 同一 shell 保持 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / P5_DEEPSEEK_BASE/MODEL / P5_QWEN_BASE/MODEL
bash scripts/run_p5_eval.sh
bash scripts/push_results.sh
```

说明：复用 `.cache/p5/prompts.jsonl` 与 `teacher_responses.jsonl`（教师调用命中缓存，不再重复计费）；仅追加约 300 次裁判调用（`P5_JUDGE_MODEL` 默认 `qwen3.8-flash` @ `P5_QWEN_BASE`）+ LoRA 重训 + P0 对照 + held-out 50 条 base/LoRA 生成与裁判比较。产出更新见 `docs/P5.md`「正式结论评估」。

## 6. 检查清单

- [ ] `python3 --version` ≥ 3.8（推荐 3.10/3.11）
- [ ] `bash scripts/bootstrap.sh` 最后输出“完成”，`reports/interactspeech_val_comparison.md` 存在
- [ ] `python3 -m unittest discover -s tests -t .` 全绿
- [ ] 需要 push 时 `ssh -T git@github.com` 正常（或配置了 HTTPS credential）
- [ ] 需要 AI 时 `bash scripts/start_dsh_web.sh` 可启动、SSH 隧道可访问
- [ ] 注意：`data/derived/`、`.cache/` 不入库，换主机后重新由 `bootstrap.sh` 生成
