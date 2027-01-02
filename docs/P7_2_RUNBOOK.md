> **ASR 用 GPU**：门禁脚本默认 `P7_ASR_DEVICE=cuda`、`P7_ASR_COMPUTE_TYPE=int8_float16`（server 默认仍 cpu）；`check` 会做 faster-whisper 设备预检，失败可显式 `P7_ASR_DEVICE=cpu`（很慢）或补 `nvidia-cublas-cu12`/`nvidia-cudnn-cu12`；`run_p7_demo.sh` 会把 `.cache/vendor/nvidia/*/lib` 加入 `LD_LIBRARY_PATH`；`/health` 含 `asr_device`/`asr_compute_type`。此前 4090 会话是 CPU ASR，延迟数字需 GPU 重跑更新。
# P7.2 准备与 4090 复测 Runbook（不改变 P7.1 人工验收计划）

> 适用：P7.1 自动部分已完成、P7.1 人工验收待续（见 `docs/P7_1_MANUAL_ACCEPTANCE.md`）。
> 本 runbook 只做 **P7.2 的准备与 4090 正式数字采集**；不改动 P7.1 的验收步骤/口径。
> 现状：本机已加 **本地 Transformers 流式 LLM 适配器**（可用 tiny 模型验证接口；4B 需 GPU）、
> **CPU/stub 延迟拆账基线**（`reports/p7_latency_cpu_report.md`）与 **llm_local 冒烟场景**。
> 真正 P7.2 门禁数字仍需在租用的 4090 上跑 Qwen3-4B + 真实设备后填写，不能用 CPU/stub 数字冒充。

> **真机+4090 执行清单**：见 `docs/P7_2_DEVICE_GATE.md`（2027-01-02：用户已租到 4090；含启动/SSH 隧道/真机操作/证据回收命令/结果回传清单）。
> **新 GPU 镜像一键准备/启动**：`bash scripts/run_p7_2_device_gate_gpu.sh [check|ptt|duplex]`（拉代码 → `setup_gpu_env.sh` → `P7_DEPS=full P7_ASR_MODEL=small setup_p7_env.sh` → 缺失时 `download_model.sh` 下载 4B → 检查 CUDA/4B/ASR/Piper → 启动 4B+Silero+faster-whisper 服务并等 `/health` 的 `llm_preloaded=true`，打印健康摘要/SSH 隧道/证据命令；可 `P7_GATE_SKIP_SETUP=1`、`P7_GATE_PULL=0`、`P7_AUTO_DOWNLOAD=0`、`P7_TTS=piper`、`P7_ASR_MODEL=small`、`P7_PORT=8000`；日志 `.cache/p7/gate/`；见 `docs/P7_2_DEVICE_GATE.md` §0）。
> **torch 安装慢/像卡住**：`setup_gpu_env.sh` 默认装 CUDA torch + nvidia 依赖（约 1–3GB、数分钟），现已显示 pip 进度、单步默认 7200s 超时（`P7_GATE_SETUP_TIMEOUT_S`，0=不限时）；可用 `ps aux | grep pip`、`du -sh .cache/vendor` 观察；镜像已有 CUDA torch 时用 `P7_GATE_SKIP_GPU_ENV=1` 跳过；网络慢可设 `TORCH_INDEX_URL`。无 GPU 机器会在脚本开头直接退出，不会清理本地 torch。
> **新镜像缺依赖（numpy/tokenizers 等）**：`setup_p7_env.sh` 会显式补齐 `numpy/pyyaml/tqdm/huggingface_hub/safetensors/packaging/requests`（语音依赖仍 `--no-deps`）；`tokenizers` 不无约束安装（无约束会装 1.x 与 transformers 冲突），由 `transformers` 依赖解析并在重装前清理旧 tokenizers；`setup_gpu_env.sh` 在系统 torch 可用时也会补 `transformers`（按依赖解析）与 `accelerate`（`--no-deps` 避免重装 torch）；`check` 预检 `numpy/transformers/silero_vad/faster_whisper`。

## 1. 4090 主机准备

```bash
cd /root/full-duplex-runtime
git pull
bash scripts/setup_p7_env.sh
# 需要 ASR small（推荐 4090 用 small）时：
P7_ASR_MODEL=small bash scripts/setup_p7_env.sh
```

确认模型/依赖：

- Qwen3-4B：`/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507`（P2 已用路径；不存在则按 P2/README 下载，不进 Git）。
- Qwen3-4B 为 non-thinking 模型；适配器用 `--llm-dtype bfloat16 --llm-device cuda`（显存允许时）。
- P5 LoRA 适配器 `.cache/p5/lora_adapter.pt`：服务端已支持 `--llm-adapter`（tiny LoRA 单测通过；4090 语义离线对照已验证 adapter 推理；**服务端 4B+P5 LoRA smoke 需用可选补测脚本 `scripts/run_p7_gpu_extra.sh` 验证**，见 §2.1）。默认先跑基座 4B。
- 语音依赖已在 `.cache/vendor`；模型/音频时间轴都在 `.cache`，不入库。
- 无需外部 API key（本地模型、本地 Piper TTS）。

## 2. 自动冒烟：先 tiny 接口，再 4B

### 2.0 4090 一键自动测量（推荐）

```bash
cd /root/full-duplex-runtime
bash scripts/run_p7_gpu.sh
```

该脚本会：`git pull` → `P7_DEPS=minimal P7_SKIP_MODELS=1 bash scripts/setup_p7_env.sh`（只装 FastAPI/WebSocket 核心，不装 Piper/语音依赖、不下载模型）→ 检查 CUDA 与
`/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507` → `P7_RUNS=3 bash scripts/run_p7_4b_measure.sh`
（3 次 `llm_local` 4B 冒烟 + 延迟拆账）→ `bash scripts/push_results.sh` 推送报告。
模型缺失时可 `P7_AUTO_DOWNLOAD=1 bash scripts/run_p7_gpu.sh`（或先 `MODEL_DIR=... bash scripts/download_model.sh`）；
脚本**未在 GPU 上验证过**（本机写就，命令均复用已测组件），若报错按 `docs/HANDOFF.md` 的“先定位最小修复”处理。

> 说明：`P7.2` 的 `llm_local` 自动测量只用 `--llm transformers + stub ASR/VAD + 浏览器 TTS 协议`，
> **不需要 Piper/piper-phonemize、Silero 或 faster-whisper 模型**。若某些 pip 镜像没有 `piper-phonemize==1.1.0`
> （如清华镜像），full 模式会警告并跳过 Piper，不影响自动测量与浏览器 SpeechSynthesis 演示；
> 需要 `P7_TTS=piper` 时再运行 `P7_DEPS=full bash scripts/setup_p7_env.sh`（脚本会尝试 pypi.org 回退）。

本机（CPU）先确认接口链路（tiny 模型只验适配器/协议，不代表语义质量）：

```bash
python3 tools/p7_smoke.py --scenario llm_local \
  --llm-model .cache/tiny_qwen3 --llm-device cpu --llm-dtype float32 --llm-max-new-tokens 16 \
  --metrics reports/p7_smoke_llm_tiny.json --report reports/p7_smoke_llm_tiny.md
```

4090 上跑真实 4B smoke（同一场景，换模型/设备；每次生成一条会话）：

```bash
export PYTHONPATH="$PWD/.cache/vendor:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 tools/p7_smoke.py --scenario llm_local \
  --llm-model /root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 \
  --llm-device cuda --llm-dtype bfloat16 --llm-max-new-tokens 64 \
  --llm-turns 2 \
  --metrics reports/p7_smoke_llm_4b.json --report reports/p7_smoke_llm_4b.md
```

> **模型预加载 + warmup（2027-01-01 追加，已复跑验证）**：服务端启动时预加载本地 Transformers LLM（`--llm qwen3-4b` 等），
> `/health` 返回 `llm_preloaded` 与 `llm_load_ms`；模型加载不再计入首轮 TTFT。用新版重跑 `bash scripts/run_p7_gpu.sh`
> 后，`reports/p7_smoke_llm_4b_*.json` 的 `server_health.llm_load_ms`/`llm_warmup_ms` 是启动加载/warmup 耗时，`ttft_ms_first_turn_ms` 应为热态。4090 实测（2027-01-01 复跑）：load p50 6706ms + warmup p50 431ms，首轮 TTFT p50 72ms / 热 TTFT p50 60ms；`--llm-warmup` 默认开（`--no-llm-warmup` 关闭）。`P5 LoRA` 可用 `--llm-adapter .cache/p5/lora_adapter.pt`（或 `P7_LLM_ADAPTER`；4090 已通过语义对照验证 P5 adapter 推理，server 路径仍仅 tiny 验证）。
>
> 4B 延迟测量用 `--llm-turns 2`（`run_p7_4b_measure.sh` 默认 `P7_LLM_TURNS=2`）：
> 同会话第 1 轮包含 4B 模型首次加载，第 2 轮是模型已加载后的热 TTFT。
> 延迟报告的 `ttft_ms_after_first_turn_ms` 是热 TTFT；冷启动加载时间 ≈ 第 1 轮 TTFT − 同会话热 TTFT，P7.2 报告必须分开写。

或在 4090 上跑 `N=3` 次并自动汇总（脚本只在主机执行；本机未在 GPU 上验证，命令都复用已测组件）：

```bash
P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 \
P7_RUNS=3 bash scripts/run_p7_4b_measure.sh
```

> `P7_RUNS` 指会话次数，用于 p50/p95；3 次只作链路/初值，不算统计门禁（样本量更大后再下结论，<20 条不做架构决策的约定仍适用）。

### 2.1 可选补测：扩样本（默认 10 会话）+ 4B+P5 LoRA smoke

```bash
cd /root/full-duplex-runtime
bash scripts/run_p7_gpu_extra.sh
```

- 作用：先确保在 `main` 分支（非 main 会自动 `git checkout main`，失败则提示处理本地改动）并 `git pull --rebase --autostash origin main`、安装 P7 核心依赖（`P7_DEPS=minimal`）、检查 CUDA 与 4B 模型；然后
  **A** 跑 `P7_EXTRA_RUNS`（默认 10）次 `llm_local` Qwen3-4B 会话（`P7_EXTRA_TURNS=2`）+ 延迟拆账，
  产出**独立文件** `reports/p7_extra_smoke_llm_4b_*.md/.json`、`reports/p7_extra_latency_4b_report.md/.json`
  （不覆盖既有 3 次基线报告）；
  **B** 若 `.cache/p5/lora_adapter.pt` 存在（或 `P7_LLM_ADAPTER=...`），跑 1 个会话 2 轮的
  `--llm-adapter` 4B+P5 LoRA smoke → `reports/p7_extra_smoke_llm_4b_lora.md/.json`；
  **C** 生成 `reports/p7_extra_summary.md` 并 `push_results.sh` 推送 reports。
- 可选环境变量：`P7_EXTRA_RUNS=10`、`P7_EXTRA_TURNS=2`、`P7_EXTRA_SKIP_EXPAND=1`、`P7_EXTRA_SKIP_LORA=1`、
  `P7_EXTRA_PUSH=0`、`P7_LLM_MODEL=...`、`P7_LLM_ADAPTER=...`、`P7_EXTRA_DEVICE=cuda`、
  `P7_EXTRA_DTYPE=bfloat16`、`P7_EXTRA_MAX_NEW_TOKENS=64`、`P7_EXTRA_TIMEOUT=300`、`P7_AUTO_DOWNLOAD=1`。
- 边界：这是**可选自动补测**（stub VAD/ASR + 浏览器 TTS 协议），只用于扩样本 p95 与 LoRA server 路径验证；
  **不替代** P7.1 人工/设备验收与 P7.2 真实设备正式门禁，不作门禁通过结论；模型/adapter/`.cache` 不入库；
  跑完把 4090 时长记入 `reports/demo_budget.md` 并停实例。本脚本在本机（无 GPU）只做了语法检查，**未在 4090 上验证**。
- **2027-01-01 实测（4090，批次 20270101-234843）**：A 扩样本 10 会话 × 2 轮全部通过（TTFT p50 70.5 / p95 75.0ms，n=20；首轮 72/75.5，热 62/70；首音频 p50 652.5 / p95 660.3ms；启动 load p50 6766ms + warmup p50 449ms 不计 TTFT）；B 服务端 `--llm-adapter` 4B+P5 LoRA smoke 通过（adapter `e09edc0a…`，2 轮 14 token，8/8 检查，load 7099.3ms + warmup 509.6ms）。结果见 `reports/p7_extra_summary.md`、`reports/p7_audio_report.md` §15；仍**不替代**真实设备门禁。

### 2.2 非人工验收自动补测：真实 4B 下的 P8 模拟用户门禁 + P9 并发/超限/监控

```bash
cd /root/full-duplex-runtime
bash scripts/run_p8_p9_gpu_auto.sh
```

- 作用：确保在 `main` 分支并拉取、安装 P7 核心依赖（`P7_DEPS=minimal`）、检查 CUDA 与 4B 模型；然后
  **A** 用真实 4B 跑 P8 模拟用户门禁（`tools/p8_sim_user.py --llm transformers ...`：sim_latency/sim_bargein/sim_backchannel，
  VAD/ASR 仍 stub、浏览器 TTS 协议、模拟客户端瞬时停播）→ `reports/p8_gate_4b_report.md` / `.json`；
  **B** 用真实 4B 跑 P9 并发/超限/监控门禁（`tools/p9_product_gate.py --llm transformers ...`：4 会话并发 × 2 轮、
  `--max-active-sessions 1` 拒绝、`/metrics`、GPU 显存采样）→ `reports/p9_gate_4b_report.md` / `.json`；
  **C** `push_results.sh` 推送 reports。
- 可选环境变量：`P8_GPU_RUNS=3`、`P8_GPU_TURNS=2`、`P9_GPU_CLIENTS=4`、`P9_GPU_TURNS=2`、
  `P8_P9_LLM_MAX_NEW_TOKENS=160`、`P8_P9_TIMEOUT=240`、`P8_P9_SKIP_P8=1`、`P8_P9_SKIP_P9=1`、`P8_P9_PUSH=0`、
  `P7_LLM_MODEL=...`、`P7_LLM_ADAPTER=...`（可选 P5 LoRA；默认基座 4B）。
- 边界：**无需人工听感/设备**，但仍是自动协议（stub VAD/ASR + 浏览器 TTS 协议），**不替代** P7.1 人工/设备验收与
  P7.2 真实设备正式门禁；脚本未在本机（无 GPU）运行，本机只做了 stub 回归与语法检查。跑完记 `reports/demo_budget.md` 并停实例。
- **2027-01-02 实测（4090，commit 5e9c87f）**：P8 模拟用户门禁 3/3 场景通过（TTFT p95 69.8ms、接话 p95 505.5ms、打断响应 p95 6.0ms、让出判定 p95 555.9ms、抢话 0/3、误打断 0/18）；P9 并发 4×2 轮通过（并发下 TTFT p50 241.5 / p95 277.1ms、首音频 p95 1081.8ms、`nvidia-smi` 显存 8338/24564MiB、超限保护通过）。报告 `reports/p8_gate_4b_report.md` / `reports/p9_gate_4b_report.md`、`reports/p7_audio_report.md` §17；仍**不替代**真实设备门禁。

## 3. 延迟拆账（P7.2）

基线（本机已生成，CPU/stub）：

```bash
RUN_REAL=1 bash scripts/run_p7_smoke.sh          # 生成 smoke-* 会话（含 real / tts_piper / llm_local tiny）
P7_SKIP_SMOKE=1 bash scripts/run_p7_latency.sh   # → reports/p7_latency_cpu_report.md / metrics.json
```

4090 上（会话为 `smoke-llm_local-*`，使用 4B）：

```bash
python3 tools/p7_latency_report.py \
  --root .cache/p7/sessions --include 'smoke-llm_local-*' \
  --metrics reports/p7_latency_4b_metrics.json \
  --report reports/p7_latency_4b_report.md
```

口径说明（详见报告表头）：

- `ttft_ms` = `agent_turn_start → 首 llm_token`（4B 才是有意义的数字；stub 只验协议）。
- `ttft_ms_after_first_turn_ms` = 同会话第 2 轮起的热 TTFT；4B 冷启动另计（首轮 TTFT 含模型加载）。
- `first_tts_chunk_ms` / `tts_total_ms` = 服务端 Piper 合成（本机 CPU 可先看；4090 上复测）。
- `first_audio_after_speech_end_event_ms` = 真实声学说完 → 客户端 playback started（服务端观测）；真机首音频延迟需结合客户端实际播放时间与人工记录。
- `bargein_after_speech_start_*` / `playback_stop_after_speech_start_detect_ms` 仅在 `bargein.user_speaking=true` 时统计（按钮停止不计入打断响应）。
- 对齐门禁：`python3 tools/align_audio_timeline.py --session <dir> --strict`（服务端 TTS 场景应全过）。

### 3.5 Qwen API + 4090 语义离线对照（需 DASHSCOPE_API_KEY；仅离线评估）

```bash
# key 只在本 shell 用 read -s 输入（不要写入仓库/对话/日志）；Qwen 走 token-plan 平台时先 export P5_QWEN_BASE / P5_QWEN_MODEL
read -rsp 'DASHSCOPE_API_KEY: ' DASHSCOPE_API_KEY; echo; export DASHSCOPE_API_KEY
cd /root/full-duplex-runtime
bash scripts/run_p7_semantic_eval.sh
```

- 内容：用仓库内 20 条合成 prompts（`data/seed/p7_semantic_prompts.jsonl`，不上传真实录音/会话）：
  1) `local_vs_cloud`：4090 本地 4B 生成 vs 云端 Qwen API 参考回复，Qwen API 裁判两两比较；
  2) 若 `.cache/p5/lora_adapter.pt` 存在：`local_vs_lora`：本地 4B base vs 4B+P5 LoRA，Qwen API 只做裁判。
- 产物：`reports/p7_semantic_cloud_{report.md,metrics.json}`、`reports/p7_semantic_lora_*`（若跑）；输出/裁判缓存在 `.cache/p7/`（不入库）。
- 边界：离线语义方向性对照，不进入 P7 在线关键路径；**不替代 P7.1 人工验收，也不作为 P7.2 本地 4B 门禁数字**；
  裁判与 Qwen 同厂有偏差风险、n=20 样本小、单次 greedy，结论只作方向性证据。若云端模型与本地 4B 能力/延迟/隐私不同，不能把云端结果当本地达标证明。

## 4. 4090 手动演示（与 P7.1 同一套界面）

在 4090 主机启动服务（本地/受信网络/SSH 隧道；不要公网暴露）：

```bash
P7_LLM=qwen3-4b \
P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 \
P7_LLM_DEVICE=cuda P7_LLM_DTYPE=bfloat16 P7_LLM_MAX_NEW_TOKENS=96 \
P7_VAD=silero P7_ASR=faster-whisper P7_ASR_MODEL=small P7_ASR_LANGUAGE=zh \
P7_TTS=piper P7_MODE=duplex P7_AEC_CHECK=1 \
bash scripts/run_p7_demo.sh
```

- 本机浏览器经 SSH 隧道访问：`ssh -N -L 8000:127.0.0.1:8000 <user>@<4090主机IP>`，浏览器打开 `http://127.0.0.1:8000/`。
- 首次生成需加载 4B（数秒~数十秒）；health 可达不代表模型已加载，先等第一轮。
- 顺序：连接 → 若 duplex 先点“AEC 回环检查”→ 3+ 轮对话 → 持续非附和说话打断/附和不打断/按钮停止 → 时间轴与对齐复核。
- 真实 4B 的语义质量/延迟/打断/对齐数字与 P7.1 人工验收记录分开记；P7.1 验收记录模板不因 P7.2 改动（继续用 `reports/p7_1_manual_acceptance.md`）。

## 5. 门禁与记录（P7.2）

- 把 P7.2 实测数字填入 `docs/PLAN.md` §4 语音交互行与 `reports/p7_audio_report.md` 的 P7.2 段落；**没有足够样本/真机数据时保留“待测”，不要提前判通过**。
- 现有设计目标（`docs/P7.md` §5）：首音频延迟合计 ≤1.5–2.0s、打断响应（停播）≤100–200ms（P8 才设最终门禁）；P7.2 先报 p50/p95 与拆账。
- 4090 费用/时长记入 `reports/demo_budget.md`；停止实例后清理 SSH 隧道。
- 结果提交：`report`/`metrics` 与 docs 更新；模型、`.cache` 会话、录音不提交；不贴凭据。
- P5 LoRA 接入 Qwen3-4B 作为单独任务；当前 P7.2 LLM 为基座 4B（`TransformersLLM` 不加载 adapter）。

## 6. 真实设备证据（P7.1 人工验收会话；**非正式门禁**）

- 汇总报告：`reports/p7_2_real_device_evidence.md`（原始数据 `_metrics.json` / `_sessions.json`）。覆盖 5 个真实设备会话 17 回合：
  桌面 Windows Chrome 159（真实麦克风/扬声器）Case C/D、桌面 Chrome + Piper 服务端 TTS Case E、HUAWEI MatePad HarmonyOS/Android 12 Chrome 109 Case F。
- 已覆盖：真实设备采集/播放/PTT；duplex + 安静房间 AEC 回环 2 次通过；持续非附和打断（有声 640ms）与附和“嗯嗯/好的”不打断不回复；Piper `playback_position` 0ms；5 会话 align 全部通过。
- **不能当正式门禁**：以上会话 LLM 均为 stub（仅 C/D 为真实 Silero VAD + faster-whisper base CPU）；样本少（5 会话/17 回合）；iPhone Case G 由用户决定跳过（未测、不计通过）。
- **重要未达标（如实保留；墙钟口径）**：VAD 说完检测→首音频 n=17 p50 1844ms/p95 3074ms（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默），高于 P7 暂定 1.5–2.0s（尤其 p95/duplex）；来源为 ASR 收尾（partial 队列/committed 转写）与首句 LLM/TTS 启动，不能只归因 CPU ASR。event_t 口径 2588/4254ms 受采样时钟漂移影响不作墙钟结论；需 GPU/4B/真机或链路优化后复测，不得改口径掩盖。
- P7.2 正式门禁仍缺：**4090 Qwen3-4B（可选 P5 LoRA）+ 真实 VAD/ASR + 真实设备**组合、更多样本（≥20 或按门禁定义）、真实网络抖动/SSH 隧道/WebRTC/Opus、公网合规评审。


## 7. 移动/远程链路流量估算（2027-01-02；实测+计算）

> 适用于手机/移动网络或远程 SSH 隧道访问当前 WebSocket PCM16 实现；`adb reverse`（USB）链路不消耗蜂窝流量。Opus/WebRTC 尚未实现，本估算基于现行 PCM16。

- 音频上行（浏览器→服务端，16kHz mono PCM16，40ms/1280B）：**32 KB/s ≈ 256 kbit/s**（约 1.92 MB/min；加 WS/TCP 头约 33–35 KB/s，估算时再留 10–15% 余量）。仅在**发送帧时**产生：PTT 按住期间 / duplex 连续采集（未静音）。
- 服务端 TTS 下行（Piper PCM16 二进制帧）：播放期间 **~32 KB/s**；浏览器 SpeechSynthesis 模式无下行音频（只有 JSON 控制/文本）。
- 控制 JSON 下行（**常驻成本**）：来自决策 tick 消息（约 310B/条、~10 条/秒 → **~3.1 KB/s ≈ 11 MB/小时**）；连接空闲（PTT 不按）也在发。心跳/转写/文本/播放事件等其余 JSON 量小（KB～几十 KB/轮）。
- 每轮 PTT（按住 3s、约 8s 生命周期、回复 3.6s）：浏览器 TTS ≈ 上行 96 KB + 控制 ~25 KB ≈ **0.12 MB/轮**；Piper 服务端 TTS ≈ 0.12 MB + PCM 下行 115 KB ≈ **0.24 MB/轮**（两端合计）。
- 连续全双工（10 分钟）：上行 **19.2 MB** + 控制下行 ~1.9 MB；Piper 播放占 50% 时再加 ~9.6 MB → 约 **30.7 MB/10min**（浏览器 TTS 约 21 MB/10min）。
- 最坏连续 1 小时全双工+Piper 持续播放：上行 115 MB + 控制下行 11 MB + PCM 下行 115 MB ≈ **241 MB/小时**；仅麦克风连续采集（浏览器 TTS）≈ **126 MB/小时**；仅连接空闲 ≈ **11 MB/小时**（决策 JSON）。
- 远程 4090 测试（Windows SSH 隧道 → 4090）：隧道承载浏览器↔服务端同样流量；手机热点/4G 使用时按上表计（一次 3 轮 PTT 真机测试通常 < 1–2 MB；10 分钟 duplex 约 20–31 MB）。若要省流量：优先浏览器 TTS；PTT 替代 duplex；缩短空闲连接/减少决策消息下发（后者尚未改，属于后续可选优化）。
