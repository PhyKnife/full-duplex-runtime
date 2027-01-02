# 云主机接手清单（给 4090 主机上的 AI agent）

> 用途：你人在本地，让租用主机上的 DSH/agent 接手跑脚本。当前状态（截至 2026-12-31）：
> Demo v0.2、P2 流式/KV 打断、消融复测、P4 前置校验、P4 事件级 GRPO（CPU，无增益，默认保留 SFT 头）均已完成。
> **P0 基座通用能力基线已完成**（MMLU 68.8% / GSM8K 92.0%）。
> **P5 多教师蒸馏已扩量跑通**（2027-01-01）：SCNet DeepSeek-V4.1-Flash-1017-Event + Qwen qwen3.8-max；900 prompt → 894 样本；语义门禁通过（MMLU 70.0% / GSM8K 95.5%），对话域冲突率 0.879 仍触发单教师回退；adapter sha256 42a1d084…（主机 `.cache`，不入库）。
> P6 本地门禁/审计已完成（审计 20 episode × 3 策略通过；门禁已用扩量 P5 数据重跑：8 通过/1 部分/1 待测；`bash scripts/run_p6_local.sh`；回滚 SOP `docs/ROLLBACK.md`）。
> P6 GPU 补测也已完成（2027-01-01）：P2 v3（TTFT p95 59.4 ms、打断响应 p95 45.1 ms、KV cache 40.0 MB、CUDA 峰值 8.3/8.6 GB）；P6 门禁 **10/10 通过**；审计 20 episode × 3 策略通过。
> P5 正式结论也已完成（2027-01-01）：对话域语义裁判一致率 0.706（代理 0.120）→ 恢复动态加权重训（adapter e09edc0a）；语义门禁通过（MMLU 68.7% / GSM8K 95.5%）；held-out 50 条偏好 LoRA 胜率 82.0%±10.6%；P5 退出条件方向性通过。
> **P7.0（无 GPU A 路径）已完成（2027-01-01）**：适配器/全双工状态机/取消路径/统一时间轴/浏览器客户端/对齐与回放；stub_ptt、duplex_cancel、real（Silero VAD + faster-whisper base，28 词）三项冒烟通过，107 单测全过；详见 `reports/p7_audio_report.md`。限制：未做真实桌面 Chrome 人工麦克风验收；real VAD/ASR 词尾偏差 296ms（>150ms 设计阈值，属 P7.1 对齐门禁）；SpeechSynthesis 无精确播放位置；AEC 回环与真实 4B/服务端 TTS 未做。
> **P7.1 自动部分已完成（2027-01-01）**：150ms 对齐门禁（Silero 能量护栏，real 词尾偏差 40ms）、3 轮连续对话、中文持续说话让出护栏、AEC 回环分析/协议/按钮（冒烟通过/回采失败仿真通过）、Piper 服务端流式 TTS（`piper-tts==1.2.0` MIT + LJSpeech public domain 声音；`tts_piper` 对齐全项通过、playback_position 0ms）；7 场景冒烟 + 全仓 120 单测通过；详见 `reports/p7_audio_report.md` §8。
> **P7.1 人工验收（2027-01-02 收尾）**：Case B–F 通过（桌面 Chrome 真实麦克风/扬声器与 AEC 回环、Piper 服务端 TTS、Android/HarmonyOS Chrome `adb reverse`）；iPhone Safari（Case G）由用户决定跳过（未测、不计通过）。真实设备证据汇总 `reports/p7_2_real_device_evidence.md`（LLM 为 stub；非正式门禁）。下一步：**P7.2 真实设备正式门禁**——需 4090 Qwen3-4B（含可选 P5 LoRA）+ 真实 VAD/ASR + 真实设备的组合与更多样本；真实设备墙钟口径：VAD 说完检测→首音频 p50 1844ms/p95 3074ms（duplex 另约 300ms 尾静默），仍高于 P7 暂定 1.5–2.0s；需优化/GPU 后复测；仍需真实网络抖动/WebRTC/Opus ；公网合规人工评审由用户 2027-01-02 决定按**实验用项目**推进并跳过（不宣称通过/不用于生产）。人工验收步骤见 `docs/P7_1_MANUAL_ACCEPTANCE.md`（记录 `reports/p7_1_manual_acceptance.md`）；服务端支持 `--ssl-keyfile/--ssl-certfile`（iPhone HTTPS，本次未测）。建议新会话继续（TIMELINE_RESUME.md 文末有开场指令）。
> **P7.2 自动测量已完成（2027-01-01）**：4090 Qwen3-4B 预加载 6.7s + warmup 0.43s（启动开销，不计 TTFT），首轮 TTFT p50 72ms / 热 60ms；3 会话×2 轮与语义离线对照（本地 4B vs 云端 Qwen 2/17/1；P5 LoRA vs base 15/1/4，20 合成 prompts、Qwen 裁判，仅方向性参考）已入报告。**仍待**：P7.2 真实设备正式门禁（4090 4B+真实 VAD/ASR+真机组合、更多样本）；P7.1 人工验收 B–F 已于 2027-01-02 通过、iPhone G 由用户决定跳过（未测、不计通过）；真实设备证据见 `reports/p7_2_real_device_evidence.md`；P5 LoRA 服务端真机未测。人工验收记录 `reports/p7_1_manual_acceptance.md` 保持用户本地未提交状态。

## 可直接粘贴给云主机 AI 的开场指令

```
你是运行在租用 4090 主机上的开发 agent，工作目录是 /root/full-duplex-runtime。
先读 AGENTS.md、docs/PLAN.md、docs/DEMO.md、docs/RUN_ON_REMOTE.md、docs/IR_v0.1.md、data/README.md。
当前状态：Demo v0.2、P2、P3、P4、P0 基座基线（MMLU 68.8% / GSM8K 92.0%）均已完成；下一步是 P5 多教师蒸馏 pilot。
现在只做这一件事：先确认 GPU 可用（nvidia-smi、python3 -c "import torch; print(torch.cuda.is_available())"），
并确认当前 shell 已有环境变量 DEEPSEEK_API_KEY、DASHSCOPE_API_KEY（没有就让用户在终端 read -s 输入；不要把 key 打印/写进任何文件）；Qwen 走 token-plan 平台时还需 export P5_QWEN_BASE=https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1 与 P5_QWEN_MODEL=qwen3.8-max；
然后 git pull 并运行 bash scripts/run_p5_pilot.sh；若因库 API 报错，先定位并最小修改修复，再重试。
跑通后运行 bash scripts/push_results.sh，把 reports/p5_pilot_summary.md 的摘要打印出来。
不要重跑已经完成的 backbone/P2/消融/P0 基线、不要重装环境、不要重训练已有模型；
遇到阻塞先报告错误与你的判断，不要空转。
```

## P7.2 云主机自动测量指令（4090，可直接粘贴给云主机 AI）

```
你是运行在租用 4090 主机上的开发 agent，工作目录是 /root/full-duplex-runtime。
先读 AGENTS.md、docs/P7_2_RUNBOOK.md、reports/p7_audio_report.md §9、docs/TIMELINE_RESUME.md。
当前状态：P0–P6、P7.0、P7.1 自动部分、P7.2 准备（无需 GPU）已完成；P7.1 人工验收由用户另行进行（不要改它的记录/步骤）。
现在只做 P7.2 自动测量（无需人工、无 API）：
  cd /root/full-duplex-runtime && git pull --rebase --autostash origin main
  bash scripts/run_p7_gpu.sh
脚本会：装 P7 依赖（默认 P7_SKIP_MODELS=1，不下载语音模型/声音）→ 检查 CUDA 与 .cache/models/Qwen3-4B-Instruct-2507 →
跑 3 次 llm_local 4B 冒烟 + 延迟拆账 → push_results.sh 推送 reports（p7_smoke_llm_4b_*.md、p7_latency_4b_report.md）。
若模型缺失：可 P7_AUTO_DOWNLOAD=1 bash scripts/run_p7_gpu.sh（先确认磁盘/网络/许可）；若依赖或库 API 报错，先定位并最小修复再重试。
不要把模型、录音、.cache 或任何 API key 写进仓库；不要重跑 P0/P5/P6 或重装已有环境。
跑完把 reports/p7_smoke_llm_4b_*.md 与 reports/p7_latency_4b_report.md 的摘要打印出来；遇到阻塞先报告错误与你的判断，不要空转。
```

## P7 可选补测指令（4090，扩样本 10 会话 + 4B+P5 LoRA smoke，可直接粘贴）

```
你是运行在租用 4090 主机上的开发 agent，工作目录是 /root/full-duplex-runtime。
先读 AGENTS.md、docs/P7_2_RUNBOOK.md §2.1、reports/p7_audio_report.md §13/§14、docs/TIMELINE_RESUME.md。
当前状态：P0–P6、P7.0、P7.1 自动部分、P7.2 自动测量/语义离线对照、P8.0、P9.0 均已完成；P7.1 人工验收由用户另行进行（不要改它的记录/步骤）。
现在只做 P7 可选补测（自动协议，不属于正式门禁；不要声明门禁通过）：
  cd /root/full-duplex-runtime && git pull --rebase --autostash origin main
  bash scripts/run_p7_gpu_extra.sh
脚本会：检查 CUDA/4B 模型（缺失时按提示处理，不要擅自下载）→ 10 次 llm_local 4B 会话 + 延迟拆账（reports/p7_extra_*）→ 若 .cache/p5/lora_adapter.pt 存在则做 1 个服务端 --llm-adapter 4B+P5 LoRA smoke → reports/p7_extra_summary.md → push_results.sh。
若依赖/库 API 报错，先定位并最小修复再重试；若 adapter 缺失，脚本会跳过 LoRA smoke 并如实记录（不要伪造）。
不要把模型、adapter、录音、.cache 或任何 API key 写进仓库；不要重跑 P0/P5/P6，不改既有 3 次基线报告（补测写 p7_extra_*）。
跑完打印 reports/p7_extra_summary.md；提醒用户把 4090 时长记入 reports/demo_budget.md 并停实例；遇到阻塞先报告错误与你的判断，不要空转。
```

## P8/P9 真实 4B 自动补测指令（4090，无需人工听感/设备，可直接粘贴）

```
你是运行在租用 4090 主机上的开发 agent，工作目录是 /root/full-duplex-runtime。
先读 AGENTS.md、docs/P7_2_RUNBOOK.md §2.2、docs/P8.md §4.1.1、docs/P9.md、reports/p7_audio_report.md §15、docs/TIMELINE_RESUME.md。
当前状态：P0–P9 本地自动部分、4090 自动测量/扩样本/语义对照/LoRA smoke 均已完成；P7.1 人工验收由用户另行进行（不要改它的记录/步骤）。
现在只做 P8/P9 真实 4B 自动补测（无需人工听感；仍不是真实设备正式门禁，不要声明语音 MVP 门禁通过）：
  cd /root/full-duplex-runtime && git pull --rebase --autostash origin main
  bash scripts/run_p8_p9_gpu_auto.sh
脚本会：检查 CUDA/4B 模型 → A 真实 4B P8 模拟用户门禁（reports/p8_gate_4b_*）→ B 真实 4B P9 并发/超限/监控门禁（reports/p9_gate_4b_*）→ push_results.sh。
若依赖/库 API 报错，先定位并最小修复再重试；不要把模型、adapter、录音、.cache 或任何 API key 写进仓库；不要重跑 P0/P5/P6。
跑完打印 reports/p8_gate_4b_report.md、reports/p9_gate_4b_report.md 摘要；提醒用户把 4090 时长记入 reports/demo_budget.md 并停实例；遇到阻塞先报告错误与你的判断，不要空转。
```

## 在云主机启动 DSH（若尚未装）

```bash
bash scripts/setup_dsh.sh     # Node 26 + @deepseek-ai/dsh
bash scripts/start_dsh_web.sh # 启动 dsh web，并打印 SSH 隧道命令
# 本地执行: ssh -N -L 3080:127.0.0.1:3080 <user>@<云主机IP>
# 浏览器打开 http://127.0.0.1:3080，首次登录 DeepSeek 账号，工作区选 /root/full-duplex-runtime
```

无人值守单任务（需先完成一次登录）：

```bash
cd /root/full-duplex-runtime
dsh headless "按 docs/HANDOFF.md 的指令，读取仓库文档并运行 bash scripts/run_streaming_demo.sh，出错则修复，最后运行 bash scripts/push_results.sh 并汇报结果"
```

## 耗费估算（2026-12-31）

- GPU：¥1.24/小时。P2 实验（20 条 prompt、48 token）本身约 5–20 分钟；一次“agent 读文档 + 跑脚本 + 修错 + push”通常 20–60 分钟 → 约 ¥0.5–1.3/次。
- LLM token：DSH 本身不收钱；消耗的是 DeepSeek 账号（本仓库默认模型 deepseek-flash）的调用额度/费用，以你的账号计费为准。
  一次任务约读 5–8 个文档/脚本、跑几个工具调用，token 量大致在几十万到 1M 级别。
- 省钱建议：只在需要 GPU 迭代时启动实例；不需要时停实例；不要让它无界循环重跑；
  优先本地（无 GPU）讨论与改代码，云端只做“运行 + 报错修复 + push”。

## 安全/边界

- 云端 agent 没有本会话的历史上下文，只信仓库文档与工具输出；不要让它改数据许可、不要上传数据/模型到非预期位置。
- 不要复制本地凭据文件；DSH 登录按页面引导完成。
- 只把 3080 走 SSH 隧道，不对公网开放。
