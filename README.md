# full-duplex-runtime

全双工对话/交互系统的解码运行时。定位是 **流式语义解码 + 事件级时机决策 + 双流调度**，不是纯音视频生成系统。

当前处于**验证型 Demo 阶段**（详见 [docs/DEMO.md](docs/DEMO.md)、[docs/PLAN.md](docs/PLAN.md)）。

## 核心思路

- 在线路径：双流解码（语义流 + 轻量时机流）+ 事件状态机 + 流式 KV Cache 管理 + 延迟预算与回退。
- 离线供能：事件级 GRPO（单教师、KL 锚定到 SFT）与多教师蒸馏（路由→兼容性诊断→动态加权），**不进入在线解码关键路径**。
- 价值中心：可观测、可回滚、可统计验证。

## 阶段

| 阶段 | 内容 |
|---|---|
| P0 | 口径与门禁冻结：事件 IR、指标门禁、基座能力基线、标注可行性 |
| P1 | 规则版状态机与回放器 |
| P2 | 流式语义解码与 KV Cache |
| P3 | 轻量时机头与校准 |
| P4 | 事件级 GRPO（前置门禁） |
| P5 | 离线多教师蒸馏 |
| P6 | 端到端门禁与审计闭环 |
| P7 | 语音 I/O 最小闭环（VAD/ASR → 运行时 → TTS） |
| P8 | 实时与打断工程（AEC、可取消 TTS、音频流） |
| P9 | 产品化门禁（延迟拆账、并发、监控、隐私） |

## 目录

`schema/events/`（IR schema）、`runtime/events/`（IR 加载/校验）、`runtime/fsm/`（规则版状态机）、`runtime/timing_head/`（轻量时机头）、`runtime/audio/`（P7 语音链路：时间轴/适配器/在线 IR/全双工会话/服务端）、`web/p7/`（浏览器语音客户端）、`replay/`（回放器 CLI、时间线渲染与音频时间线回放）、`eval/`（指标）、`audit/`（P6 审计抽检与门禁辅助）、`tools/`（数据转换、训练与 P7 对齐/冒烟脚本）、`train/grpo/`（事件级 GRPO 离线训练）、`tests/`、`data/`（冒烟数据与数据说明）、`reports/`、`docs/`。

## 快速开始

```bash
python3 -m unittest discover -s tests -t .
python3 -m replay.cli validate --ir data/seed/episodes.jsonl
python3 -m replay.cli replay --ir data/seed/episodes.jsonl --out-log reports/replay_log.jsonl --report reports/demo_report.md
python3 -m replay.cli show --ir data/seed/episodes.jsonl --episode seed-zh-bargein-002 --policy rule
```

公开数据集（1f/interactspeech）的下载、转换、训练时机头与对比报告步骤见 [data/README.md](data/README.md) 与 [docs/DEMO.md](docs/DEMO.md)。

## Demo 结果摘要（InteractSpeech val）

- 全量 val（95,858 决策点）：规则基线 accuracy 96.7% / macro-F1 0.657；特征时机头 accuracy 99.2% / macro-F1 0.980（hold F1 0.955）。
- 共享表征子集（val 1000 episode；训练 2000 episode）：规则 82.8% / 0.613；特征头 96.4% / 0.965；**共享 Qwen3-4B 表征时机头 99.9% / 0.999（hold F1 0.997，ECE 0.0006）**。子集非随机，见 [docs/DEMO.md](docs/DEMO.md) 限制说明。

详见 [reports/interactspeech_val_comparison.md](reports/interactspeech_val_comparison.md)、[reports/backbone_head_report.md](reports/backbone_head_report.md)。

## P4 事件级 GRPO（CPU）

`bash scripts/run_p4_grpo.sh` 在特征时机头上做事件级 GRPO（G=8、采样温度 scale=4、FCDR 显式时间边沿奖励、KL 锚定 SFT）。实测 val macro-F1 0.9949 / hold F1 0.9857，略低于 SFT 0.9959 / 0.9883，未达显著提升，默认仍用 SFT 头。详见 [reports/p4_grpo_report.md](reports/p4_grpo_report.md)、[docs/P4.md](docs/P4.md)。

## P0 基座通用能力基线（GPU）

`bash scripts/run_p0_baseline.sh` 测 `Qwen3-4B-Instruct-2507` 的 MMLU（全量 14042）与 GSM8K（抽样 200）基线，用于微调后的灾难性遗忘对照（语义门禁 ≥0.98×）。实测基座 **MMLU 68.8%**（±0.77pp，按学科 macro 70.8%）、**GSM8K 92.0%**（±3.76pp，n=200，max_new=768，截断 6/200）。设计见 [docs/P0.md](docs/P0.md)，结果见 [reports/p0_base_baseline.md](reports/p0_base_baseline.md)。

租用成本记录见 [reports/demo_budget.md](reports/demo_budget.md)（金额待填）。

版本 tag：`demo-v0.1`、`demo-v0.2`。

## P5 多教师蒸馏（pilot 已完成，待扩量）

离线多教师蒸馏：SCNet DeepSeek-V4.1-Flash-1017-Event（对话域）+ Qwen `qwen3.8-max`（知识/数学域）→ 兼容性诊断（对话域 LLM 语义裁判一致率 0.706，3-gram 代理仅 0.120）→ 动态加权 → 语义 decoder LoRA（加权 CE + KL 锚定基座）→ P0 语义对照 → held-out 偏好评估。最终 895 样本：语义门禁通过（MMLU 68.7% vs 68.8%、GSM8K 95.5% vs 92.0%）；held-out 50 条 LoRA 胜率 **82.0%±10.6%**；**P5 退出条件（方向性）通过**。设计见 [docs/P5.md](docs/P5.md)，结果见 [reports/p5_pilot_summary.md](reports/p5_pilot_summary.md)、[reports/p5_heldout_eval.md](reports/p5_heldout_eval.md)。

## P5 正式结论（已完成）

`bash scripts/run_p5_eval.sh`：对话域 LLM 语义裁判兼容性 → 重新加权/重训 LoRA → P0 对照 → held-out 50 条 base vs LoRA 偏好评估。2027-01-01 已跑完：对话域一致率 0.706（代理 0.120）恢复加权；MMLU 68.7% / GSM8K 95.5% 门禁通过；held-out LoRA 胜率 82.0%±10.6%。详见 [docs/P5.md](docs/P5.md)。

## P6 门禁与审计（本地部分已完成）

`bash scripts/run_p6_local.sh` 运行审计链抽检与门禁报告（CPU，约数秒；GPU 补测用 `bash scripts/run_p6_gpu.sh`）。审计抽检 20 episode × 3 策略全部通过；**门禁 10/10 通过**（含打断响应 p95 45.1 ms、KV cache 40 MB、主机时机头延迟 0.06 ms）；语音端到端（让步延迟/端到端抢话）待 P7–P9。回滚 SOP 见 [docs/ROLLBACK.md](docs/ROLLBACK.md)，说明见 [docs/P6.md](docs/P6.md)，结果见 [reports/p6_gate_report.md](reports/p6_gate_report.md)。

## P7 语音 I/O 最小闭环（P7.0 已完成，无 GPU A 路径）

级联方案：手机/电脑浏览器 Web App 采集音频（内置 AEC/NS/AGC）→ WebSocket → 服务端 VAD/流式 ASR → 事件 IR/运行时（规则/SFT 头）→ 浏览器 SpeechSynthesis（P7.1 换服务端流式 TTS）；统一会话时间轴 `timeline.jsonl` + 对齐核对 + 音频时间线回放。**P7.0 已落地可切换 VAD/ASR/LLM/TTS 适配器、全双工状态机与打断取消路径（ptt/duplex、AEC 门控）、浏览器客户端 `web/p7/`**；stub_ptt / duplex_cancel / real（Silero VAD + faster-whisper base CPU）三项冒烟通过。

```bash
bash scripts/setup_p7_env.sh              # 依赖装到 .cache/vendor；模型/样本放 .cache（不入库）
RUN_REAL=1 bash scripts/run_p7_smoke.sh   # stub PTT + duplex 取消 + Silero/faster-whisper 真实冒烟
bash scripts/run_p7_demo.sh               # 打开 http://127.0.0.1:8000/ （桌面 Chrome）
```

P7.1 的**自动部分**也已完成（2027-01-01）：150ms 对齐门禁（Silero 结束边界能量护栏，real 词尾偏差 40ms）、连续 3 轮对话、中文持续说话让出护栏、AEC 回环检查（`runtime/audio/aec.py` + 协议 + “AEC 回环检查”按钮，静音/回采仿真冒烟通过）、**服务端 Piper 流式 TTS**（`piper-tts==1.2.0` MIT + LJSpeech public domain 声音；`tts_piper` 对齐全项通过、播放位置偏差 0ms）。当时 7 个冒烟场景 + 120 项单测通过（P7.2 准备后为 8 场景 + 129 项）。

```bash
bash scripts/setup_p7_env.sh                          # 依赖 + faster-whisper base + Piper 声音（在 .cache）
RUN_REAL=1 bash scripts/run_p7_smoke.sh               # 7 个场景自动验收
P7_MODE=duplex P7_AEC_CHECK=1 bash scripts/run_p7_demo.sh   # 浏览器手动 AEC 回环检查
P7_TTS=piper bash scripts/run_p7_demo.sh                    # 服务端 Piper TTS + WebAudio 播放
```

结果见 [reports/p7_audio_report.md](reports/p7_audio_report.md)；设计见 [docs/P7.md](docs/P7.md)。**P7.1 人工验收（2027-01-02）**：Case B–F 通过（桌面 Chrome 真实麦克风/扬声器、安静房间 AEC 回环、Piper 服务端 TTS、Android/HarmonyOS Chrome PTT）；iPhone Safari（Case G）由用户决定跳过（未测、不计通过）。**仍待 GPU/真机组合**：4090 真实 4B（含 P5 LoRA）+ 真实 VAD/ASR + 真实设备的 P7.2 正式延迟/门禁数字与更多样本。中文 Piper 声音许可 Unknown，未下载（需用户确认后再选）。人工验收步骤见 [docs/P7_1_MANUAL_ACCEPTANCE.md](docs/P7_1_MANUAL_ACCEPTANCE.md)（记录填 [reports/p7_1_manual_acceptance.md](reports/p7_1_manual_acceptance.md)）；iPhone HTTPS 可用 `P7_SSL_KEYFILE/P7_SSL_CERTFILE`。

**P7.2 准备（无需 GPU，2027-01-01）**：新增本地 Transformers 流式 LLM 适配器（`--llm qwen3-4b|qwen3-0.6b|transformers`；tiny 模型验证接口，4090 上换 Qwen3-4B + cuda/bfloat16）；CPU/stub **延迟拆账**工具与基线 [reports/p7_latency_cpu_report.md](reports/p7_latency_cpu_report.md)（`bash scripts/run_p7_latency.sh`）；4090 自动/手动复测步骤见 [docs/P7_2_RUNBOOK.md](docs/P7_2_RUNBOOK.md)。这些不改变 P7.1 人工验收计划；正式延迟/对齐门禁数字仍待 4090 与真实设备。真实设备 P7.1 会话证据汇总见 [reports/p7_2_real_device_evidence.md](reports/p7_2_real_device_evidence.md)（真实设备 + C/D 真实 VAD/ASR + Piper；LLM 均为 stub；**非正式门禁**）：5 会话 align 全部通过、AEC 2 次通过、Piper `playback_position` 0ms；真实设备墙钟口径：VAD 说完检测→首音频 n=17 p50 1844ms/p95 3074ms（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默），仍高于 P7 暂定 1.5–2.0s；来源为 ASR 收尾与首句/TTS 启动，待优化/GPU 后复测（event_t 口径 2588/4254ms 受采样时钟漂移影响，不作墙钟结论）。 4090 实测（2027-01-01）：启动预加载 `llm_load_ms`≈6.7s + 启动 warmup≈0.43s（均移出 TTFT），首轮 TTFT≈72ms、热 TTFT≈60ms（warmup 复跑通过）；语义离线对照本地 4B vs 云端 Qwen 2/17/1、4B+P5 LoRA vs base 15/1/4（20 条合成 prompts、Qwen 同厂裁判，仅方向性参考）。**P7 会话审计**：`bash scripts/run_p7_audit.sh`（默认 `smoke-*` 自动会话，不读人工验收记录）→ `reports/p7_session_audit.md`；**4090 一键自动测量**：`bash scripts/run_p7_gpu.sh`（云主机指令见 `docs/HANDOFF.md`）。 服务端支持启动预加载 4B（`/health.llm_load_ms`）与 P5 LoRA（`--llm-adapter`）；Qwen API+4090 离线语义对照见 `scripts/run_p7_semantic_eval.sh`（仅离线、需 key、不作门禁）。
**4090 可选补测**：`bash scripts/run_p7_gpu_extra.sh`（在 4090 主机执行；默认 10 会话扩样本 + 服务端 `--llm-adapter` 4B+P5 LoRA smoke，产出独立 `reports/p7_extra_*` 与摘要；**可选自动补测，不替代真实设备门禁**；见 `docs/P7_2_RUNBOOK.md` §2.1 与 `docs/HANDOFF.md`）。2027-01-01 已在 4090 实测：10 会话 × 2 轮全过（TTFT p50 70.5 / p95 75.0ms，热 62/70；首音频 p50 652.5 / p95 660.3ms；启动 load p50 6766ms + warmup p50 449ms 不计 TTFT），服务端 `--llm-adapter` 4B+P5 LoRA smoke 通过（adapter `e09edc0a…`，8/8 检查）→ 见 [reports/p7_extra_summary.md](reports/p7_extra_summary.md)；仍不替代真实设备门禁。
**P8/P9 真实 4B 自动补测**：`bash scripts/run_p8_p9_gpu_auto.sh`（在 4090 主机执行；跑 P8 模拟用户门禁 + P9 并发/超限/监控，产出 `reports/p8_gate_4b_report.md` / `reports/p9_gate_4b_report.md`；无需人工听感，但仍是 stub VAD/ASR + 浏览器 TTS 协议，**不替代真实设备人工验收与 P7.2 正式门禁**；见 `docs/P7_2_RUNBOOK.md` §2.2 与 `docs/HANDOFF.md`）。2027-01-02 已在 4090 实测通过（commit `5e9c87f`）：P8 3/3 场景（TTFT p95 69.8ms、接话 p95 505.5ms、打断响应 p95 6.0ms、抢话 0/3、误打断 0/18）；P9 并发 4×2 轮（并发下 TTFT p95 277.1ms、首音频 p95 1081.8ms、显存 8338/24564MiB、超限保护通过）→ 见 [reports/p8_gate_4b_report.md](reports/p8_gate_4b_report.md) / [reports/p9_gate_4b_report.md](reports/p9_gate_4b_report.md)；仍不替代真实设备门禁。
**新 GPU 镜像一键准备/启动（P7.2 真机门禁，2027-01-02）**：`bash scripts/run_p7_2_device_gate_gpu.sh [check|ptt|duplex]`（新镜像先 `git clone https://github.com/PhyKnife/full-duplex-runtime.git /root/full-duplex-runtime`；脚本依次拉代码 → `setup_gpu_env.sh` → `P7_DEPS=full P7_ASR_MODEL=small setup_p7_env.sh` → 缺失时 `download_model.sh` 下载 Qwen3-4B → 检查 `nvidia-smi`/torch CUDA/4B/faster-whisper small/Piper → 以 Qwen3-4B cuda/bfloat16 + Silero VAD + faster-whisper + `P7_POLICY=sft` 启动服务 → 等 `/health` 的 `llm_preloaded=true`，打印健康摘要、SSH 隧道与证据回收命令；`P7_GATE_SKIP_SETUP=1`/`P7_GATE_PULL=0`/`P7_AUTO_DOWNLOAD=0`/`P7_TTS=piper`/`P7_ASR_MODEL=small`/`P7_PORT` 可调；torch 安装显示 pip 进度并有默认 7200s 超时（`P7_GATE_SETUP_TIMEOUT_S`，0=不限时），镜像已有 CUDA torch 可 `P7_GATE_SKIP_GPU_ENV=1` 跳过；ASR 门禁默认 `P7_ASR_DEVICE=cuda` + `int8_float16`（server 默认仍 cpu；此前 4090 会话是 CPU ASR，识别慢、首音频超目标）；日志 `.cache/p7/gate/`；详见 [docs/P7_2_DEVICE_GATE.md](docs/P7_2_DEVICE_GATE.md) §0）。**不替代正式门禁**，真机操作与回传按该清单执行。
**浏览器伪媒体自动端到端**（2027-01-02，本地，非人工验收）：`bash scripts/run_p7_browser_e2e.sh`（headless Chromium + 合成 440Hz 伪麦克风；依赖在 `.cache` 的 Playwright/Chromium，不入库）→ 5 场景通过（PTT 采集+心跳保活、duplex AEC 检查协议、断线降级不自动重试、服务端 PCM 播放、断网降级+手动重连新会话），报告 [reports/p7_browser_e2e_report.md](reports/p7_browser_e2e_report.md)（另：注入下 5/5 `reports/p7_browser_e2e_jitter_report.md`、断网重连 `reports/p7_browser_network_drop_report.md`）；**仍是伪媒体自动验证，不替代 P7.1 人工/设备验收与 P7.2 正式门禁**。
**调试录音**（默认关闭，仅本地 `.cache`，不入库）：`P7_SAVE_AUDIO=1 P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=zh bash scripts/run_p7_demo.sh` 会在 `.cache/p7/sessions/<id>/audio.wav` 保存麦克风 PCM；`PYTHONPATH=.cache/vendor:. python3 tools/diagnose_vad_asr.py --session .cache/p7/sessions/<id>` 可离线查看 VAD 尾部 chunk 概率/能量与不同 energy_floor 下的 VAD/ASR 结束偏差（用于真实设备对齐排查）。

## P8 实时与打断工程（P8.0 本地自动部分已完成）

无需真实设备/GPU 的部分已落地（设计见 [docs/P8.md](docs/P8.md)，结果见 [reports/p8_gate_report.md](reports/p8_gate_report.md)）：

- **断线降级/心跳**：服务端断开/发送失败/空闲超时 → 取消生成、停 TTS、`transport_lost` + `session_close.reason`、`log_hash` 可复算（不记 `bargein`）；客户端 5s 心跳、15s 超时、断线停播清队列、重置为继续听、**手动重连（不自动重试）**。
- **模拟用户门禁**：`bash scripts/run_p8_gate.sh`（CPU/stub，约 30–60s）→ 接话延迟 p95 508.4ms（≤2000）、TTFT p95 123.0ms（≤300）、打断响应（hold→停播上报）p95 6.7ms（≤200）、让出判定延迟 p95 471.7ms（≤900）、抢话率 0/3、误打断率 0/18；会话审计/时间轴/对齐通过。
- 新增服务端参数 `--idle-timeout-s`（默认 0）与 `--stub-asr-phrases`；单测 `tests/test_p8_reconnect.py`、`tests/test_p8_gate.py`，全仓 **156 项**通过。
- **浏览器服务端 PCM 抖动探测**（2027-01-02，headless Chromium + 本地注入、非真实网络）：`bash scripts/run_p7_browser_pcm_probe.sh` → `reports/p7_browser_pcm_baseline_report.md` / `p7_browser_pcm_jitter_report.md`；n=3：基线 gap 469–539ms、注入 gap 425–451ms，均通过且无 `transport_lost`；不替代真实网络/试听/正式门禁。
- **本地网络抖动注入探测**（2027-01-02，本地模拟、非真实网络）：`bash scripts/run_p8_network_probe.sh`（`tools/p8_jitter_proxy.py` 注入延迟/抖动/突发停顿）→ `reports/p8_network_probe_report.md`；基线 2×2 全过（接话 p95 496ms、打断 2.9ms、让出 454ms），50ms 单向+0–30ms 抖动+250ms/2s 停顿全过（671/151/523ms），120ms+0–80ms+600ms/3s 仅打断响应 332ms>200ms；WS/TCP 不丢消息、模拟用户/stub，**不替代真实网络/正式门禁**。
- **限制**：以上是 stub VAD/ASR/LLM + 模拟客户端瞬时停播的自动结果，**不是真实设备或 4090 真实 4B 的门禁数字**；真实设备 P7.1 人工验收 B–F 已通过（G 由用户决定跳过）；真实设备/真实 VAD/ASR 的真机证据见 `reports/p7_2_real_device_evidence.md`；P7.2 正式门禁仍待 4090 4B+真机组合与更多样本；WebRTC/Opus 延后（`docs/P8.md` §2）。P9 产品化门禁本地自动部分已完成（语音 MVP 退出仍阻塞）。

## P9 产品化门禁（P9.0 本地自动部分已完成；语音 MVP 退出仍阻塞）

设计见 [docs/P9.md](docs/P9.md)，结果见 [reports/p9_gate_report.md](reports/p9_gate_report.md) 与 [reports/p9_privacy_security_audit.md](reports/p9_privacy_security_audit.md)：

- **并发与超限**：`--max-active-sessions`（默认 0=不限；超限返回 `server_busy` 并关闭 1013）；并发 4 会话 × 2 轮全部完成、会话隔离、时间轴/审计/对齐通过、`active_sessions` 归零。
- **监控埋点**：`GET /metrics`（会话计数/close_reasons/uptime/LLM 预加载耗时，**不含转写或音频**）；`GET /health` 兼容扩展。
- **隐私/安全自动审核**：`bash scripts/run_p9_gate.sh`（CPU/stub，约 5s）跑并发/超限/监控 + `audit/privacy_check.py`（无音频/模型二进制入库、无 `.cache`/时间轴入库、无凭据值、默认仅本机、在线语音路径无外部云 API）。
- **灰度/回滚**：`docs/ROLLBACK.md` 增 P9 项与触发信号；6 级灰度顺序见 `docs/P9.md` §4。
- 单测新增 `tests/test_p9_gate.py`（8 项），全仓 **164 项**通过。
- **语音 MVP 退出判定：阻塞，不宣称通过**——P7.1 人工验收 B–F 通过（2027-01-02；iPhone G 由用户决定跳过，未测不计通过）；P7.2 正式门禁仍待 4090 真实 4B+真实 VAD/ASR+真机组合与更多样本；真实网络抖动/WebRTC/Opus 未测；公网部署/隐私合规人工评审由用户 2027-01-02 决定按**实验用项目**推进并跳过（不宣称通过/不用于生产；自评清单保留 `docs/P9_COMPLIANCE_CHECKLIST.md`）；会话清理工具 `tools/p7_cleanup_sessions.py` 已落地（默认 dry-run）；P5 LoRA 服务端 smoke（2027-01-01）与 4090 真实 4B 并发/超限/监控自动门禁（2027-01-02，commit `5e9c87f`）已通过，但均不替代真机门禁。

## 说明

- 工作区指引见 [AGENTS.md](AGENTS.md)。
- 事件 IR 定义见 [docs/IR_v0.1.md](docs/IR_v0.1.md)。
- `data/seed/` 是合成冒烟数据，仅用于验证管线，不能用于任何结论；公开数据集派生数据不入库（许可证未声明）。
