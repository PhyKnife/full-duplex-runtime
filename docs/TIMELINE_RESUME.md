# 新会话任务树重建说明（旧 Timeline 树不能跨会话复用）

> 旧会话的 Timeline 树 `tree-6fe507f6849556af` 绑定在旧会话/goal 上；新会话选择它会报 `Unknown task tree`。
> 这是正常的——状态不靠 Timeline 保存，而是保存在本仓库文档与 reports/ 里。新会话直接新建一棵树即可。

## 给新会话的开场指令（可直接粘贴）

```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/DEMO.md、docs/P2.md、docs/TIMELINE_RESUME.md、data/README.md 和 reports/ 下的报告。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 的清单填入任务与状态。
然后开始下一步：P4 事件级 GRPO 微调轻量时机头（CPU 可跑）。
```

## 新树建议任务清单（状态截至 2026-12-31）

已完成（可建为 done 或只作为背景不建）：
- 验证型 Demo v0.2（事件 IR、规则状态机、回放器、InteractSpeech 接入、特征时机头、共享 Qwen3-4B 表征时机头）
- P2 流式解码 / 分块预填充 / KV Cache 打断（4090 报告 reports/p2_streaming_report.md）
- P4 前置校验（reports/p4_precheck_report.md）
- 随机子集 + partial text 消融复测（reports/ablation_summary.md）
- 门禁表冻结（docs/PLAN.md §4）、预算记录（reports/demo_budget.md，金额待填）

待做（按优先级）：
1. **P4 事件级 GRPO（时机头，CPU）**：G=8、采样温度约 scale 2–4 保证组内方差、FCDR 显式时间边沿奖励、KL 锚定 SFT 头；在 val 对比 SFT/规则，并检查 partial-1word / no-partial 两档稳定性。
2. **P0 基座通用能力基线**（需 GPU，4090 已关机，等用户租用后跑；用于后续 LoRA/蒸馏的灾难性遗忘监控）。
3. **P5 多教师蒸馏**（先路由→兼容性诊断→动态加权；GPU）。
4. **P6 端到端门禁与审计闭环**（回放抽检、门禁报告）。
5. **P7–P9 语音产品层**（VAD/ASR/TTS 级联、AEC/实时打断、产品化门禁；需设备与音频数据）。

## 当前环境事实

- 本地工作区 `.cache/vendor` 已有 numpy / scikit-learn / pyarrow / torch 2.14.1 CPU / transformers 5.20.2；`data/derived/` 有 InteractSpeech 派生 IR（不入库）。
- 特征时机头权重 `runtime/timing_head/weights_v0.1.json`；共享表征权重 `runtime/timing_head/weights_backbone_v0.1.npz` 及消融权重在 `runtime/timing_head/weights_backbone_*.npz`。
- 云主机 GPU：RTX 4090（¥1.24/h），目前关机；需要 GPU 任务时由用户租用并在主机运行 `scripts/*.sh` 后 `bash scripts/push_results.sh` 推送结果（`docs/HANDOFF.md` 有云主机 AI 接手指令）。
- 本地拉结果：`bash scripts/pull_results.sh`。

## 2026-12-31 更新：P4 GRPO 已完成（CPU）

- 实现：`train/grpo/grpo.py`、`tools/train_grpo_head.py`、`scripts/run_p4_grpo.sh`，测试 `tests/test_grpo.py`。
- 结果：`reports/p4_grpo_report.md` / `reports/p4_grpo_metrics.json`；GRPO 头 `runtime/timing_head/weights_grpo_v0.1.json`（SFT 头未被覆盖）。
- 结论：通过非零方差 ≥20% 门禁（末 epoch 25.3%），但 val macro-F1 0.9949 / hold F1 0.9857 略低于 SFT 0.9959 / 0.9883，未达“相对 P3 显著提升”；**默认仍用 SFT 头**。`partial-1word`/`no-partial` 下 SFT 与 GRPO 都退化为规则水平（hold F1 0）。
- P0 基座通用能力基线（2026-12-31，4090）**已完成**：MMLU 68.8%（±0.77pp，macro 70.8%）、GSM8K 92.0%（±3.76pp，max_new=768）；语义门禁 ≥0.98× 已就绪。
- P5 多教师蒸馏（2027-01-01，4090）**已扩量跑通**：900 prompt → 894 样本（对话 300 / 知识 295 / 数学 299）；语义门禁通过（MMLU 70.0% vs 68.8%、GSM8K 95.5% vs 92.0%）；dialogue 冲突率 0.879 → 仍单教师回退；结果见 `reports/p5_pilot_summary.md`、`docs/P5.md`。
- P6 门禁与审计（2027-01-01）**已完成**：本地审计 20 episode × 3 策略通过；GPU 补测后门禁 **10/10 通过**（打断响应 p95 45.1 ms、KV cache 40.0 MB、CUDA 峰值 8.3/8.6 GB、主机时机头延迟 0.062 ms）；`bash scripts/run_p6_local.sh` / `run_p6_gpu.sh` 复现；回滚 SOP `docs/ROLLBACK.md`。
- P5 正式结论（2027-01-01，4090）**已完成**：对话域语义裁判一致率 0.706（3-gram 代理 0.120）→ 恢复动态加权重训；语义门禁 MMLU 68.7%（ratio 0.9981）/ GSM8K 95.5%（ratio 1.0380）；held-out 50 条偏好 LoRA 胜率 82.0%±10.6%；P5 退出条件（方向性）通过。见 `reports/p5_heldout_eval.md`、`docs/P5.md`。
- P7 设计（2027-01-01）已完成：`docs/P7.md`（浏览器 Web App 客户端 + 服务端级联；统一音频时间轴；AEC 前置与回退；无 GPU 分级 demo 路径：A 本机 stub → 4090 真实 4B；P7.0 即落可切换适配器接口 + 全双工状态机/取消路径，push-to-talk 仅输入模式）。
- 待做：P7.0（A：本机无 GPU stub 版）→ P7.1/P7.2（4090 真实 4B + 连续/打断/AEC/对齐/门禁）→ P8/P9。


## 新会话开场指令（P7.0 实现，可直接粘贴）

```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/P7.md、docs/TIMELINE_RESUME.md、docs/DEMO.md、data/README.md 以及 reports/ 下 p6_gate_report.md、p5_pilot_summary.md。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 填入任务状态。
P0–P6 已完成、P5 正式结论通过；现在只做 P7.0（无 GPU 的 A 路径）：
用 stub LLM + 浏览器 SpeechSynthesis + Silero VAD + faster-whisper base(CPU) + 桌面 Chrome，在 runtime/audio 落时间轴/VAD/ASR/LLM/TTS 可切换适配器接口与全双工状态机/取消路径（push-to-talk 仅输入模式），web/p7 客户端，timeline.jsonl + 对齐脚本 + 回放入口 + 单测/mock 冒烟；先不租 4090。
严格遵循 AGENTS.md（先计划后实现、每里程碑 commit+push、不贴凭据、不改数据许可）；测试用 `.cache/vendor`，依赖装到 `.cache/vendor` 不要系统级 pip。
```

## 2027-01-01 更新：P7.0（无 GPU A 路径）已完成

- 实现：`runtime/audio/{timeline,adapters,online_ir,session,server}.py`、`web/p7/*`、`tools/{align_audio_timeline,p7_smoke}.py`、`replay/audio_render.py`、`scripts/{setup_p7_env,run_p7_demo,run_p7_smoke}.sh`、`tests/test_audio_{adapters,timeline,session}.py`。
- 结果：`reports/p7_audio_report.md`；冒烟 `reports/p7_smoke_stub_ptt.{md,json}`（通过）、`reports/p7_smoke_duplex_cancel.{md,json}`（通过）、`reports/p7_smoke_real.{md,json}`（通过，Silero VAD + faster-whisper base CPU，28 词）。
- 本机（`.cache`，不入库）：依赖已装 `.cache/vendor`（fastapi 0.115.6 / starlette 0.41.3 / uvicorn / websockets / onnxruntime / ctranslate2 / av / faster-whisper / silero-vad）；faster-whisper base 模型在 `.cache/models/faster-whisper`；样本 `.cache/p7/samples/asr_dummy.flac`；会话时间轴 `.cache/p7/sessions/<id>/timeline.jsonl`。
- 结论：P7.0 验收通过；**限制如实记录**：未做真实桌面 Chrome 人工麦克风/扬声器确认；real 场景 VAD 与 ASR 词尾偏差 296ms > 150ms 设计阈值（严格对齐门禁属 P7.1）；浏览器 SpeechSynthesis 无精确播放位置；AEC 回环检查未自动化；SFT 头对中文打断短语仍判 speak；服务端流式 TTS 与 0.6B/4B LLM 未实现。
- 下一步：**P7.1**（本机无 GPU 优先）：桌面 Chrome 真实麦克风/连续 VAD 人工验收 → AEC 回环检查（失败→仅 ptt）→ 服务端流式 TTS（可取消 + position_ms）→ 真实 SFT 头打断验证/必要重训 → 150ms 对齐门禁 → Android Chrome `adb reverse`；4090 真实 4B 与 P7.2 门禁等用户租用后再做。

## 新会话开场指令（P7.1 实现，可直接粘贴）

```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/P7.md、docs/TIMELINE_RESUME.md、data/README.md 以及 reports/p7_audio_report.md、reports/p7_smoke_*.md。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 填入任务状态。
P0–P6 已完成、P7.0（无 GPU A 路径）已完成并冒烟通过；现在只做 P7.1（本机无 GPU 优先）：
桌面 Chrome 真实麦克风/连续 VAD 验收 → AEC 回环检查（失败降级为仅 push-to-talk）→ 服务端流式 TTS（可取消 + position_ms）→ 真实 SFT 头打断验证/必要重训 → 150ms 对齐门禁达标 → Android Chrome（adb reverse）；先不租 4090。
严格遵循 AGENTS.md（先计划后实现、每里程碑 commit+push、不贴凭据、不改数据许可）；测试用 `.cache/vendor`，依赖装到 `.cache/vendor` 不要系统级 pip。
```

## 2027-01-01 更新：P7.1 无需人工/设备/GPU 的部分已完成

- 对齐门禁：`SileroVAD` 结束边界加能量护栏（`energy_floor=0.015`），三样本 VAD/ASR 词尾偏差由 276ms 降到 20/-40/-44ms；real 冒烟 `vad_asr_end` 40ms、`decision_audio_lag` 29ms；`tts_piper` 场景**对齐核对全项通过**（`playback_position` 0ms）。
- 连续多轮：`multi_turn` 冒烟 3 轮对话通过（161 条时间轴记录、无重复抢话、`log_hash` 可复算）。
- 中文打断护栏：`--bargein-min-user-ms`（默认 600ms），duplex+AEC 通过且用户持续非附和说话 → `hold` 让出，记录 `fallback_reason=sustained_user_speech`；附和（“嗯嗯”）不打断；单测覆盖。
- AEC 回环：`runtime/audio/aec.py`（相关+回采比分析）、协议 `aec_check_start/end` ↔ `aec_probe/aec_result`、`--aec-check`、浏览器“AEC 回环检查”按钮；冒烟 `aec_check` 通过（corr 0/ratio 0、启用 bargein）、`aec_echo` 失败（corr 1/ratio 1、保持禁用）。
- 服务端流式 TTS：`PiperTTS`（`piper-tts==1.2.0` MIT + `piper-phonemize` MIT + `en_US-ljspeech-high` LJSpeech public domain，模型在 `.cache/models/piper/` 不入库）；浏览器 `ServerPcmPlayer`（WebAudio 队列/停播/`position_ms`）；`tts_piper` 冒烟 94 分块/119,632 bytes/3,738ms 音频通过；**新版 piper-tts 1.9.x 是 GPL，刻意 pin 1.2.0**；中文 Piper 声音许可 Unknown 未下载。
- 自动验收：`RUN_REAL=1 bash scripts/run_p7_smoke.sh` 7 场景（stub_ptt/duplex_cancel/multi_turn/aec_check/aec_echo/tts_piper/real）全通过；全仓 **120 项单测**通过。结果见 `reports/p7_audio_report.md` §8 与 `reports/p7_smoke_*.md`。
- 本机 `.cache` 新增：`.cache/models/piper/en_US-ljspeech-high/`（约 114MB）；`.cache/p7/wheels/`；`piper-tts 1.2.0` + `piper-phonemize 1.1.0` 已安装 `.cache/vendor`。

### 仍待人工/设备（阻塞项）
> 人工验收手册：`docs/P7_1_MANUAL_ACCEPTANCE.md`；记录模板：`reports/p7_1_manual_acceptance.md`。服务端已支持 `--ssl-keyfile/--ssl-certfile`（`run_p7_demo.sh` 用 `P7_SSL_KEYFILE/P7_SSL_CERTFILE`）供 iPhone HTTPS 验收。


- 桌面 Chrome 真实麦克风/扬声器人工验收（能听、3+ 轮对话、打断停播）；
- 真实 AEC 回环（安静房间，浏览器 AEC 实际效果；代码与按钮已就绪）；
- Android Chrome `adb reverse`、iPhone Safari（HTTPS/手势）；
- 真实 4B（含 P5 LoRA）与 P7.2 延迟/对齐门禁数字（需租用 4090，用户决定）；
- 可选 Qwen3-0.6B CPU LLM 适配（非必须，未实施）；中文 Piper 声音许可待用户确认。

## 新会话开场指令（P7.1 人工/设备验收 + P7.2 准备，可直接粘贴）

```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/P7.md、docs/TIMELINE_RESUME.md、reports/p7_audio_report.md §8 与 reports/p7_smoke_*.md。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 填入状态。
P0–P6、P7.0、P7.1 自动部分均已完成；下一步是 P7.1 人工/设备验收与 P7.2 准备：
在桌面 Chrome 打开本机服务（bash scripts/run_p7_demo.sh；按需 P7_MODE=duplex P7_AEC_CHECK=1 / P7_TTS=piper）确认麦克风/扬声器/连续对话/打断/AEC 回环；修真实设备问题；用户租用 4090 后再跑真实 4B 与 P7.2 延迟/门禁数字。
严格遵循 AGENTS.md（不贴凭据、不改数据许可、模型/声音许可先核对）；依赖装 `.cache/vendor`，不入库 `.cache` 与模型。
```

## 2027-01-01 更新：P7.2 准备（无需 GPU）已完成，不改变 P7.1 人工验收计划

- 对齐/延迟：新增 `tools/p7_latency_report.py` + `scripts/run_p7_latency.sh`；CPU/stub 基线 `reports/p7_latency_cpu_report.md` / `metrics.json`（含 8 个 smoke 场景；明确标注不是 4090 正式门禁数字）。
- 本地 LLM：`runtime/audio/llm_transformers.py`（Qwen3-4B/0.6B/任意本地 Transformers 模型；后台线程流式、`turn_id` 取消、non-thinking chat template 回退）；`--llm qwen3-4b|qwen3-0.6b|transformers` + `--llm-model/--llm-device/--llm-dtype/--llm-max-new-tokens`；tiny 模型端到端冒烟 `reports/p7_smoke_llm_tiny.md`（只验接口，不代表语义质量）；4B 需 4090。
- 冒烟：`tools/p7_smoke.py` 新增 `llm_local` 场景（含用户回合/TTS/agent_turn_end 校验）；`RUN_REAL=1 bash scripts/run_p7_smoke.sh` 现为 8 场景；全仓 129 项单测通过。
- 4090 准备：`docs/P7_2_RUNBOOK.md`（模型/依赖、4B smoke、延迟拆账、部署/隧道、门禁记录规则）与 `scripts/run_p7_4b_measure.sh`（N 次 `llm_local` + 延迟汇总；**未在 GPU 上验证**，复用已测组件）；P5 LoRA 尚未接入 P7.2 LLM（先基座 4B，LoRA 另立任务）。
- 未改动：`docs/P7_1_MANUAL_ACCEPTANCE.md`、`reports/p7_1_manual_acceptance.md`、p71-manual 阻塞状态与验收步骤；人工验收仍按原计划在方便时进行。
- P7.2 正式数字（4090 Qwen3-4B 延迟/对齐/打断、真实设备首音频）待租用后填写；不得用 CPU/stub/tiny 数字代替门禁结论。

## 2027-01-01 追加：P7 会话审计 + 4090 一键自动测量

- P7 会话审计：`audit/audio_session.py` + `scripts/run_p7_audit.sh`（默认 `smoke-*`，`--latest-per-scenario`；不读人工验收记录/不输出转写）；报告 `reports/p7_session_audit.md` / `metrics.json`；8 个自动会话通过；`tests/test_p7_audit.py` 8 项；全仓 137 单测。
- 4090 一键：`scripts/run_p7_gpu.sh`（git pull → P7 依赖/P7_SKIP_MODELS=1 → CUDA/4B 检查 → 3 次 llm_local 4B 冒烟 + 延迟拆账 → push_results.sh）；`docs/HANDOFF.md` 新增云主机 P7.2 测量开场指令；`docs/P7_2_RUNBOOK.md` 已补充。脚本未在 GPU 上验证，按 HANDOFF 流程先检查再跑。
- 未改动 P7.1 人工验收计划/记录（`reports/p7_1_manual_acceptance.md` 保持用户本地填写状态）。

## 2027-01-01 追加：4090 Qwen3-4B 自动测量完成初值

- 3 会话 × 2 轮 `llm_local`（4090, bfloat16）全部通过，回复 “The capital of France is Paris.”（7 token）；时间轴/对齐通过（浏览器 TTS 协议）。
- 热 TTFT p50/p95 **61ms**（n=3）；热态首 tts_text p50 342ms、首音频 p50 634ms；冷启动加载约 **7.1s**（首轮 TTFT p50 7203ms，需服务启动预加载/单列）。
- 边界：stub VAD/ASR + 脚本 playback；真实设备播放/打断/AEC、更多样本、P5 LoRA 与 P7.2 正式门禁仍待；报告 `reports/p7_latency_4b_report.md`、`reports/p7_audio_report.md` §11。

## 2027-01-01 追加：4B 预加载/LoRA 支持 + Qwen API+4090 语义离线评测脚本

- 服务端启动时预加载本地 Transformers LLM（`llm_preloaded`/`llm_load_ms` 在 `/health`）；新增 `--llm-adapter` 加载 P5 LoRA（`P7_LLM_ADAPTER`），tiny LoRA 单测通过；模型加载不再计入首轮 TTFT（需 4090 用新版复跑 `bash scripts/run_p7_gpu.sh` 验证）。
- 新增 `tools/run_p7_semantic_eval.py`（`local_vs_cloud` / `local_vs_lora`，20 条合成 prompts，Qwen API 裁判/云端参考）与 `scripts/run_p7_semantic_eval.sh`（**需 4090 + DASHSCOPE_API_KEY，仅离线评估，不进入在线路径，不作本地门禁**）；全仓 144 单测。
- 人工验收计划/记录仍未改动。

## 2027-01-01 追加：4090 预加载与 Qwen API+4090 语义对照结果

- 启动预加载 `llm_load_ms` p50 6722ms / p95 6769ms；预加载后首轮 TTFT p50 444ms（残余 ~0.4s 一次性开销）、热 TTFT p50 62ms；首轮首音频 p50 1026ms、热态首音频 p50 650ms；已加 `--llm-warmup`（默认开，tiny 验证），待 4090 复跑确认首轮收敛到热态。
- 语义离线对照（20 条合成 prompts，Qwen 裁判 qwen3.8-flash）：`local_vs_cloud` 本地 4B 2 胜 / 云端 qwen3.8-max 17 胜 / 平 1（本地胜率 0.105±0.138，n=19）；`local_vs_lora` 4B+P5 LoRA 15 胜 / base 1 胜 / 平 4（LoRA 胜率 0.938±0.119，n=16；adapter sha e09edc0a…，4090 真实推理通过）。
- 限制：仅离线方向性对照，裁判同厂偏差、n=20 合成 prompts、不可当 P7.2 本地门禁/不进在线路径；人工验收计划与记录未动。

## 2027-01-01 追加：4090 预加载 + warmup 复跑通过

- 3 会话 × 2 轮全部通过；启动预加载 llm_load_ms p50 6706ms / p95 6748ms；启动 warmup p50 431ms / p95 435ms（均不在会话 TTFT 内，启动合计约 7.1s）。
- 首轮 TTFT p50 **72ms** / p95 73ms；第 2 轮热 TTFT p50 **60ms** / p95 62ms；首轮/热首 `tts_text` 370/349ms；首轮/热首音频 662/640ms；回合时长 375/355ms。
- 边界：stub VAD/ASR + 浏览器 TTS 自动协议；真实设备播放/打断/AEC、更多样本与 P7.2 正式门禁仍待；不作完整门禁结论。

## 2027-01-01 夜间收尾快照（当前状态速览）

### 已完成并入库
- P0–P6；P7.0（无 GPU 语音闭环）；P7.1 自动部分（对齐 150ms、连续 3 轮、中文护栏、AEC 回环代码/仿真、Piper 服务端流式 TTS、会话审计）；P7.2 准备（本地 Transformers LLM 适配器、CPU/stub 延迟拆账、4090 runbook）。
- 4090 P7.2 自动测量：预加载 `llm_load_ms` p50 6706ms + warmup p50 431ms（启动合计约 7.1s，不计入 TTFT）；**首轮 TTFT p50 72ms / 热 60ms**；3 会话 × 2 轮全过、对齐通过（stub VAD/ASR + 浏览器 TTS 协议）。
- Qwen API + 4090 语义离线对照（20 合成 prompts）：`local_vs_cloud` 本地 4B 2/17/1（0.105±0.138，n=19）；`local_vs_lora` 4B+P5 LoRA 15/1/4（0.938±0.119，n=16）；仅离线方向性参考，不作门禁/不进在线路径。
- 全仓 144 单测通过；报告：`reports/p7_audio_report.md`、`reports/p7_latency_4b_report.md`、`reports/p7_semantic_cloud_report.md`、`reports/p7_semantic_lora_report.md`、`reports/p7_session_audit.md`。

### 阻塞/待做（不要伪造）
- **P7.1 人工/设备验收**（p71-manual，阻塞）：真实桌面 Chrome 麦克风/扬声器 3+ 轮/打断、安静房间 AEC 回环、Android `adb reverse`、iPhone Safari。步骤见 `docs/P7_1_MANUAL_ACCEPTANCE.md`；用户本地填写中的 `reports/p7_1_manual_acceptance.md` **仍有未提交改动，勿覆盖**。
- **P7.2 正式门禁**（p72-gpu-gates，阻塞）：真实设备播放/打断/AEC、更多样本、真实设备对齐复核；自动/stub 数字不能替代。可选：4090 上 `P7_RUNS=10` 扩 p95 样本、服务端 `--llm-adapter` 4B+P5 LoRA smoke（未做）。
- P8（实时/打断工程）与 P9（产品化门禁）未开始。
- 4090 若仍开机请及时停止省费用；GPU 时长/费用未填写 `reports/demo_budget.md`。

### 下一次新会话开场指令（可直接粘贴）
```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/P7.md、docs/TIMELINE_RESUME.md、reports/p7_audio_report.md §13/§14、docs/P7_1_MANUAL_ACCEPTANCE.md。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 填入状态。
P0–P6、P7.0、P7.1 自动部分、P7.2 4090 自动测量（预加载+warmup、热 TTFT 60ms）与语义离线对照均已完成。
下一步：P7.1 人工/设备验收（用户方便时；不要改验收计划/覆盖用户本地记录）→ P7.2 真实设备门禁与更多样本（需人工/设备；4090 可选补测）；或做 P8 预研（并发/重连监控等无需设备部分）。
严格遵循 AGENTS.md（先计划后实现、每里程碑 commit+push、不贴凭据、不改数据许可、不把模型/录音/ .cache 入库）；依赖装 .cache/vendor；人工验收记录保持用户本地填写状态。
```

## 2027-01-01 追加：P8.0（无需真实设备/GPU 的自动部分）完成

- 断线降级：`runtime/audio/session.py` 新增 `on_transport_lost`（发送失败/断开/空闲超时 → `transport_lost`、取消生成、`agent_turn_end cancelled`、`state→listening`、`session_close.reason`、`session_end.reason`、`log_hash` 可复算、不记 `bargein`、幂等）；`runtime/audio/server.py` 断开走降级并新增可选 `--idle-timeout-s`（默认 0）与 `--stub-asr-phrases`；`web/p7/app.js` 新增 5s 心跳/15s 超时、断线停播清队列、重置为继续听、**手动重连（不自动重试）**、主动结束提示区分。
- 模拟用户门禁：`tools/p8_sim_user.py` + `scripts/run_p8_gate.sh`；场景 `sim_latency`（ptt 3 轮接话/TTFT）、`sim_bargein`（duplex+AEC 静音检查通过、持续非附和 >600ms 让出）、`sim_backchannel`（附和“嗯嗯”不打断）；金标口径见 `docs/P8.md` §4.2（在线不写 gold_action）。
- 结果（默认 r=3、turns=3，9 会话，32.7s，**全部通过**）：接话延迟 p95 508.4ms（≤2000，n=9）；TTFT p95 123.0ms（≤300，n=9）；打断响应（hold→停播上报）p95 6.7ms（≤200，n=3）；让出判定延迟（用户开口检测→hold，含 600ms 护栏）p95 471.7ms（≤900，n=3）；抢话率 0/3、误打断率 0/18；会话审计/时间轴/对齐通过（stub 时序有小幅 run-to-run 波动）。报告 `reports/p8_gate_report.md` / `reports/p8_gate_metrics.json`。
- 单测：新增 `tests/test_p8_reconnect.py`（4）、`tests/test_p8_gate.py`（8）；全仓 **156 项**通过。
- **限制/不伪造**：以上为 stub VAD/ASR/LLM + 模拟客户端瞬时停播的自动结果，**不是真实设备或 4090 真实 4B 的门禁数字**；P7.1 人工/设备验收与 P7.2 真实设备正式门禁仍阻塞；WebRTC/Opus 延后（`docs/P8.md` §2 前置条件）。
- 未改动：`docs/P7_1_MANUAL_ACCEPTANCE.md`、`reports/p7_1_manual_acceptance.md`（用户本地填写中）。

### 下一次新会话开场指令（P9 或 P7/P8 真实设备门禁，可直接粘贴）
```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/P7.md、docs/P8.md、docs/TIMELINE_RESUME.md、reports/p8_gate_report.md、reports/p7_audio_report.md §13/§14、docs/P7_1_MANUAL_ACCEPTANCE.md。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 填入状态。
P0–P6、P7.0、P7.1 自动部分、P7.2 自动测量与语义离线对照、P8.0（断线降级/心跳 + 模拟用户门禁）均已完成。
下一步：P9 产品化门禁（可本地实现部分：并发会话、监控埋点、隐私/安全审核、灰度回滚；延迟拆账已具备）；或按用户方便时进行 P7.1/P8 真实设备人工验收与 P7.2 真实设备正式门禁（不要伪造，需人工/设备；4090 补测需用户租卡）。
严格遵循 AGENTS.md（先计划后实现、每里程碑 commit+push、不贴凭据、不改数据许可、不把模型/录音/.cache 入库）；依赖装 .cache/vendor；人工验收记录保持用户本地填写状态（不覆盖/不提交）。
```

## 2027-01-01 追加：P9.0（产品化门禁本地自动部分）完成；语音 MVP 退出仍阻塞

- 并发与超限：`runtime/audio/server.py` 新增 `--max-active-sessions`（默认 0=不限；超限返回 `error code=server_busy` 并关闭 1013，计 `sessions_rejected`，不建会话/不写时间轴）；`ServerState` 计数 `sessions_started/closed/rejected/degraded/transport_lost` 与 `close_reasons`；`/metrics` 监控埋点（不含转写/音频），`/health` 兼容扩展。
- 隐私/安全：`audit/privacy_check.py`（只读、不输出凭据值）6 项检查全部通过（无音频/模型二进制入库、无 `.cache`/时间轴入库、无凭据值、默认仅本机、在线语音路径无外部云 API、人工验收记录为信息项）；灰度/回滚见 `docs/P9.md` §4 与 `docs/ROLLBACK.md` P9 行。
- 结果（`bash scripts/run_p9_gate.sh`，并发 4×2 轮，约 5s）：**自动部分通过**——并发会话/超限保护/监控/隐私全过（4 会话全部完成且隔离、审计/对齐通过、`active_sessions=0`、`sessions_started=closed=4`；`--max-active-sessions 1` 时第 2 会话被拒、第 1 个正常完成）；延迟拆账 stub 基线 TTFT p95 ≈123ms（122–125ms）、接话延迟 p95 ≈430ms（428–438ms）（stub 时序小幅波动，非真实设备/4B 门禁）。报告 `reports/p9_gate_report.md` / `.json`、`reports/p9_privacy_security_audit.md` / `.json`。
- 单测：新增 `tests/test_p9_gate.py`（8）；全仓 **164 项**通过。
- **语音 MVP 退出判定：阻塞，不宣称通过**。阻塞：P7.1 人工/设备验收、P7.2 真实设备正式门禁与更多样本、真实网络抖动/WebRTC/Opus、4090 真实 4B 并发/性能自动门禁（脚本已备待运行）、公网部署/隐私合规人工评审。**P5 LoRA 服务端 smoke 已于 2027-01-01 在 4090 通过。**
- 未改动：`docs/P7_1_MANUAL_ACCEPTANCE.md`、`reports/p7_1_manual_acceptance.md`（用户本地填写中）。

### 下一次新会话开场指令（真实设备验收 / 4090 补测 / 下一步推进，可直接粘贴）
```
继续 full-duplex-runtime 项目（工作区 /home/frankli/dsh-workspace，GitHub: PhyKnife/full-duplex-runtime）。
先读 AGENTS.md、docs/PLAN.md、docs/P7.md、docs/P8.md、docs/P9.md、docs/TIMELINE_RESUME.md、reports/p8_gate_report.md、reports/p9_gate_report.md、reports/p9_privacy_security_audit.md、reports/p7_audio_report.md §13/§14、docs/P7_1_MANUAL_ACCEPTANCE.md。
旧 Timeline 树不能跨会话复用（Unknown task tree），请用 timeline_tree 新建一棵任务树，并按 docs/TIMELINE_RESUME.md 填入状态。
P0–P6、P7.0、P7.1 自动部分、P7.2 自动测量与语义离线对照、P8.0、P9.0（本地自动部分）均已完成；全仓 164 项单测通过。
下一步按用户方便程度选择：① P7.1/P8 真实设备人工验收（桌面 Chrome 麦克风/扬声器、安静房间 AEC 回环、Android/iPhone）→ P7.2 真实设备正式门禁（需人工/设备，不得用自动/stub 数字替代）；② 用户租用 4090 后跑 `bash scripts/run_p8_p9_gpu_auto.sh`（真实 4B 的 P8 模拟用户门禁 + P9 并发/超限/监控自动补测）；③ 继续打磨可本地自动化的产品化/文档项。
严格遵循 AGENTS.md（先计划后实现、每里程碑 commit+push、不贴凭据、不改数据许可、不把模型/录音/.cache 入库）；依赖装 .cache/vendor；人工验收记录保持用户本地填写状态（不覆盖/不提交）。
```

## 2027-01-01 追加：4090 可选补测脚本入库（未在 GPU 上验证）

- 新增 `scripts/run_p7_gpu_extra.sh`：4090 可选补测（不属于正式门禁）——A 扩样本 `llm_local` Qwen3-4B（`P7_EXTRA_RUNS` 默认 10、`P7_EXTRA_TURNS=2`）+ 延迟拆账，产出独立 `reports/p7_extra_smoke_llm_4b_*.md/.json`、`reports/p7_extra_latency_4b_report.md/.json`（不覆盖既有 3 次基线报告）；B 若 `.cache/p5/lora_adapter.pt`（或 `P7_LLM_ADAPTER`）存在，跑 1 会话 2 轮的服务端 `--llm-adapter` 4B+P5 LoRA smoke → `reports/p7_extra_smoke_llm_4b_lora.*`（缺失则如实跳过）；C 生成 `reports/p7_extra_summary.md` 并 `push_results.sh`（`P7_EXTRA_PUSH=0` 可跳过）。
- 文档：`docs/P7_2_RUNBOOK.md` §1 更新 LoRA 现状、新增 §2.1 补测说明；`docs/HANDOFF.md` 新增云主机补测指令；`README.md`、`docs/PLAN.md` §9 记录。
- 验证状态：本机仅做 `bash -n` 与内嵌 Python 编译检查，**未在 4090 上运行**；需用户租卡后执行（模型/adapter/`.cache` 不入库；跑完记 `reports/demo_budget.md` 并停实例）。
- 边界不变：补测只作可选自动结果，**不替代** P7.1 人工/设备验收与 P7.2 真实设备正式门禁，不作门禁通过结论；未改动 `docs/P7_1_MANUAL_ACCEPTANCE.md`、`reports/p7_1_manual_acceptance.md`。

## 2027-01-01 追加：4090 可选补测结果已回填（扩样本 10 会话 + 4B+P5 LoRA smoke 通过）

- 用户租用 4090 运行 `scripts/run_p7_gpu_extra.sh` 并推送（commit `13e6896`，批次 `20270101-234843`，Qwen3-4B-Instruct-2507 cuda/bfloat16）；已 `git pull` 入档。
- **A 扩样本**：10 会话 × 2 轮全部通过（10/10）。启动预加载 `llm_load_ms` p50 6766ms / p95 6892ms + warmup `llm_warmup_ms` p50 449ms / p95 527ms（均不计 TTFT）；**TTFT p50 70.5 / p95 75.0ms（n=20；首轮 72/75.5，热 62/70）**；首音频 p50 652.5 / p95 660.3ms；回合时长 p50 367 / p95 375.3ms。
- **B 服务端 `--llm-adapter` 4B+P5 LoRA smoke 通过**：adapter sha256 前缀 `e09edc0a48b5`、2 轮、14 token、8/8 检查、`llm_preloaded=true`、load 7099.3ms + warmup 509.6ms → 补上“server `--llm-adapter` 路径仅 tiny 验证”的缺口（仅证明 LoRA 加载/流式/回合协议；语义质量另评）。
- 修复摘要模板 `%d` 未渲染 bug（`scripts/run_p7_gpu_extra.sh`）并回填 `reports/p7_extra_summary.md` 为“10 份 smoke 报告（10/10 通过）”。
- 报告：`reports/p7_extra_summary.md`、`p7_extra_smoke_llm_4b_1..10.*`、`p7_extra_latency_4b_report.md/.json`、`p7_extra_smoke_llm_4b_lora.*`、`reports/p7_audio_report.md` §15；docs/PLAN.md §4/§9、docs/P7.md、docs/P7_2_RUNBOOK.md §2.1、README 已同步。
- 边界不变：仅可选自动补测（stub VAD/ASR + 浏览器 TTS 协议）；**仍不替代 P7.1 人工/设备验收与 P7.2 真实设备正式门禁**；10 会话仅扩样本初值，语义质量与真实设备行为未测；4090 时长/费用待用户记入 `reports/demo_budget.md`；`reports/p7_1_manual_acceptance.md` 仍为用户本地未提交状态。

## 2027-01-02 追加：非人工验收自动补测准备（真实 4B P8/P9 参数化 + 4090 一键脚本）

- 人工验收继续阻塞（不改 `docs/P7_1_MANUAL_ACCEPTANCE.md` 与用户本地 `reports/p7_1_manual_acceptance.md`）；本会话只准备**非人工验收**部分。
- `tools/p8_sim_user.py`：新增 `--llm transformers` 及 `--llm-model/--llm-device/--llm-dtype/--llm-adapter/--llm-max-new-tokens`；4B 模式下 sim_bargein/sim_backchannel 用长提示（“请详细介绍一下杭州，至少说十句话。”）保证生成长度覆盖打断/附和窗口；报告/指标记录 `llm_config` 并自动标注“真实本地 LLM + stub VAD/ASR，自动非正式门禁”；缺模型目录时启动前报错退出。
- `tools/p9_product_gate.py`：同样支持 `--llm transformers` 真实 4B 并发/超限/监控门禁；监控配置回显按所选 LLM 校验；新增 `nvidia-smi` 显存采样 `gpu_memory`（不可用则为 null）；报告与指标含 `llm_config`/动态限制；阻塞项更新（P5 LoRA 服务端 smoke 已通过）。
- 新增 `scripts/run_p8_p9_gpu_auto.sh`（4090 一键，无需人工听感）：main 分支保护 + 拉取 + 核心依赖 + CUDA/模型检查 → A 真实 4B P8 模拟用户门禁（`reports/p8_gate_4b_report.md/.json`）→ B 真实 4B P9 并发/超限/监控门禁（`reports/p9_gate_4b_report.md/.json`）→ `push_results.sh`；支持 `P8_GPU_RUNS/P8_GPU_TURNS/P9_GPU_CLIENTS/P9_GPU_TURNS/P8_P9_LLM_MAX_NEW_TOKENS/P8_P9_SKIP_*/P8_P9_PUSH/P7_LLM_MODEL/P7_LLM_ADAPTER`。
- 文档：`docs/P8.md` §4.1.1、`docs/P9.md`（§5/§6/§7/§8 与阻塞项）、`docs/P7_2_RUNBOOK.md` §2.2、`docs/HANDOFF.md` 云主机指令、README、`docs/PLAN.md` §9 已更新。
- 验证：本机 stub 回归通过（临时输出，不覆盖已入库 stub 报告）、新增参数化单测、`bash -n`/内嵌 Python 编译检查通过、全仓单测通过；**4090 上尚未运行**，需用户租卡后执行 `bash scripts/run_p8_p9_gpu_auto.sh`。
- 边界：即使真实 4B 自动门禁通过，也只是真实 LLM 下的自动协议结果（stub VAD/ASR + 浏览器 TTS 协议），**不替代**真实设备人工验收与 P7.2 正式门禁。

## 2027-01-02 追加：浏览器伪媒体自动端到端（headless Chromium + fake audio，非人工验收）

- 人工验收继续阻塞（未改 `docs/P7_1_MANUAL_ACCEPTANCE.md` 与用户本地 `reports/p7_1_manual_acceptance.md`）。
- 新增 `tools/p7_browser_e2e.py` + `scripts/run_p7_browser_e2e.sh` + `tests/test_p7_browser_e2e.py`；Playwright 1.66.1 + Chromium 161.0.8219.4 装在 `.cache/vendor` 与 `.cache/ms-playwright`（**不入库**，Playwright 走清华镜像安装；Chromium 约 132MiB）。
- 场景（**3/3 通过，约 24s**）：`browser_ptt`（真实浏览器 getUserMedia(fake) → AudioWorklet 16k → WS → stub VAD/ASR/LLM → 转写/回复/回合完成；服务端 `--idle-timeout-s 7` 下静默 9s 仍保持连接，验证心跳保活）、`browser_aec_duplex`（duplex 点击“AEC 回环检查” → `aec_probe_start`/`aec_result` 与 UI 更新；伪音频通过与否不代表真实声学 AEC）、`browser_disconnect`（终止服务端 → 提示“连接已断开…不会自动重试”、清播放队列、保持未连接 2.5s 无自动重连）；每场景时间轴/审计/对齐通过。
- 报告 `reports/p7_browser_e2e_report.md` / `reports/p7_browser_e2e_metrics.json`；`reports/p7_audio_report.md` §16；README、`docs/P7.md`、`docs/PLAN.md` §4/§9 已同步。
- 单测：新增 `tests/test_p7_browser_e2e.py`（4 项；完整 E2E 默认 skipped，`RUN_BROWSER_E2E=1` 可触发）；全仓 **173 项（1 skipped）**通过。
- 边界不变：headless Chromium + 合成 440Hz 伪麦克风 + stub VAD/ASR/LLM；**不是**真实麦克风/扬声器/AEC/Android/iPhone 人工验收，不能替代 P7.1 人工验收与 P7.2 真实设备正式门禁；仍待人工验收推进。

## 2027-01-02 追加：真实 4B 下 P8/P9 自动门禁结果（4090）已回填

- 用户租 4090 运行 `scripts/run_p8_p9_gpu_auto.sh` 并推送（commit `5e9c87f`）；已 `git pull` 入档。配置：Qwen3-4B-Instruct-2507，cuda/bfloat16 + stub VAD/ASR + 浏览器 TTS 协议、模拟客户端瞬时停播（仍**非真实设备**）。
- **P8 模拟用户门禁（3 场景 × 3 会话，r=3、sim_latency 2 轮）：3/3 通过**——接话延迟 p95 505.5ms（≤2000，n=6）；TTFT p95 69.8ms（≤300，n=6；回合内 p50 60.5/p95 72.0，热态 p50 58.0/p95 60.7）；打断响应（hold→停播上报）p95 6.0ms（≤200，n=3）；让出判定延迟 p95 555.9ms（≤900，n=3）；抢话率 0/3、误打断率 0/18；时间轴/审计/对齐通过。报告 `reports/p8_gate_4b_report.md` / `.json`。
- **P9 并发/超限/监控门禁（4 并发会话 × 2 轮）：自动部分通过**——4 会话全部完成且隔离、审计/对齐通过、`active_sessions=0`、`started=closed=4`、`transport_lost=0`；`--max-active-sessions 1` 超限保护通过；监控/隐私通过；并发下 TTFT p50 241.5 / p95 277.1ms（n=8）、首音频 p50 993.5 / p95 1081.8ms、回合时长 p50 4847.5ms；`nvidia-smi` 显存 `with_llm` 8338/24564MiB（无模型 2MiB，停服后回 2MiB）。报告 `reports/p9_gate_4b_report.md` / `.json`。
- 文档/报告：`reports/p7_audio_report.md` §17、README、`docs/P8.md` §8、`docs/P9.md` §5/§6/§8、`docs/P7_2_RUNBOOK.md` §2.2、`docs/PLAN.md` §4/§9 已同步；生成报告里残留的“stub LLM”措辞与 P9 阻塞项（4090 4B 并发自动门禁已完成）已修正；本地 P9 stub 门禁已刷新。
- **边界不变**：仅自动协议（stub VAD/ASR + 浏览器 TTS 协议 + 模拟客户端瞬时停播），**不代替** P7.1 人工/设备验收与 P7.2 真实设备正式门禁；语音 MVP 退出仍阻塞；并发为本地回环 4 会话，非真实网络/多用户压测；4090 时长/费用待用户记入 `reports/demo_budget.md`；`reports/p7_1_manual_acceptance.md` 仍为用户本地未提交状态。
- 全仓 173 项单测（1 skipped）通过；隐私审核通过。

## 2027-01-02 追加：修复 SileroVAD 在 PTT 多段会话的时间基准（手动 Case C 发现）

- 现象：手动 Case C 会话 `p7-20270102-142647-051bd0` `vad_asr_end` 未通过（n=5，最大偏差 11963ms）；PTT 松开约 12.2s 后重新按下时，VAD `event_t_ms` 仍停留在累计音频流时间（≈11.5s），ASR 词时间戳按会话时钟（≈23.5s）。
- 根因：`SileroVAD` 用累计已处理采样流时间推进 `event_t_ms`，PTT 松开期间无音频上传的静默间隔未计入；ASR `base_ms` 以段首帧会话时间为基准。
- 修复：`runtime/audio/adapters.py` 中 `SileroVAD.flush()`（会话 `on_audio_end`/`ptt_up` 会调用）重置采样流时钟与尾帧缓冲，下一次按下按新的会话时间重新锚定；连续流内仍用采样时钟（与 ASR 同基准、抗调度抖动）。未改 150ms 阈值/对齐口径。
- 回归：新增 `tests/test_audio_adapters.py::TestSileroVADClock`（2 项）；`tools/p7_smoke.py --scenario real` `vad_asr_end` 40ms（通过）；全仓 175 项（1 skipped）通过。
- 提醒：修复前的旧会话时间轴不会被改写，重放仍显示旧偏差；需**重启服务端**后用新会话复测。若清晰单句仍 >150ms，保留 `session_id` 继续排查 VAD 尾部能量/ASR 词尾估计。
- **追加（新会话 `p7-20270102-143341-4198df`，n=2 最大 968ms）**：定位为首帧懒加载 `SileroVAD`（`import torch` 约 1.06s）阻塞事件循环 → ~1s 音频时间戳被压缩（首帧 989ms、后续 2077–2089ms 突发），ASR preroll 与 VAD 流首帧锚点差约 1s。修复：`warmup_silero_vad()` 服务端启动预热 + `make_session` 建会话时预加载每会话 Silero 模型（`session_ready` 之前）；真实冒烟首帧间隔恢复 40ms、`vad_asr_end` 40ms 通过。仍未改阈值/对齐口径，旧会话不追溯，需重启服务端复测。
- **复测结果（用户确认）**：新会话 `p7-20270102-143733-f19efe` 对齐通过——`vad_asr_end` n=2 最大偏差 100ms（≤150ms）、`decision_audio_lag` 最大 0ms、`playback_order` 通过；用户确认 P7.1 手动 Case C 通过。人工验收记录仍以用户本地 `reports/p7_1_manual_acceptance.md` 为准（本仓库不代填/不计入自动结论）。
- **残余偏差待真实音频定位（2027-01-02 追加）**：用户另两次清晰单句会话 `p7-20270102-143952-90ffad`（221/152ms）与 `p7-20270102-144120-2dba24`（201/208ms）仍略超 150ms；方向一致为 VAD 结束边界晚于 ASR 词尾 150–220ms。新增调试能力：`P7_SAVE_AUDIO=1`（服务端 `--save-audio`）把 PCM 存到 `.cache/p7/sessions/<id>/audio.wav`（不入库，默认关；已有 2 项单测），`tools/diagnose_vad_asr.py --session <dir>` 离线重算 Silero chunk prob/energy 并评估不同 energy_floor 下的偏差。需用 `P7_SAVE_AUDIO=1` 复测一次；**不改 150ms 阈值**。全仓 177 项（1 skipped）通过。
- **带录音复测（`p7-20270102-145104-c2952e`）**：对齐**通过**——`vad_asr_end` 135ms（≤150，余量 15ms）、`decision_audio_lag` 41ms、`playback_order` 通过；log_hash `506eb116c27665854b2beae77454c0d48de9112be53cc71345ae8ac28e2160b6`，322 条记录。音频诊断：帧漂移 -83ms；VAD end 前尾部能量仍高（0.06–0.11），Whisper base 最后词尾偏早（3460ms vs VAD 3584ms）；small 模型更早（3440ms），beam/condition 参数无变化；全局提高 energy_floor 不安全（`2.flac` 0.025→392ms）。结论：残余 ~150–220ms 主要为 Whisper 词尾估计偏早，非时钟 bug；继续用 `P7_SAVE_AUDIO=1` 复测，若有失败会话按真实音频再决定尾部边界细化，**不改 150ms 阈值**。
- **再两次失败会话与 ASR 末词能量校正修复（2027-01-02 追加）**：`p7-20270102-150436-299e08`（164/156ms）与 `p7-20270102-150644-8be5c5`（156/142ms）录音显示末词后仍有明显语音能量（0.04–0.45），Whisper base 末词 end 偏早 140–165ms。新增 `refine_last_word_end()`（`runtime/audio/adapters.py`）：ASR 末词 end 以 20ms 帧 RMS 延伸至连续语音能量尾（只延伸不缩短，最多 300ms，门槛 `max(0.015, 2.5*P10)` 自适应）；`asr_committed` 记录 `raw_last_word_end_ms`/`energy_refined` 审计字段。离线回放偏差：164/156→16/4ms、156/142→4/0ms、135→4ms；`--scenario real` 0ms。**阈值/对齐口径未改**；独立性下降已如实记录。新增 3 项单元测试（全仓 180 项，1 skipped）。需重启服务端后新会话复测。
- **用户复测确认（`p7-20270102-151802-2ed4f2`）**：对齐通过——`vad_asr_end` n=2 最大偏差 **12ms**、`decision_audio_lag` 0ms、`playback_order` 通过；log_hash `02fac3a7e731ce6cc5f9e11e8d718ddf082a220eb359857f237e040f05acd6dd`（512 条记录）；`raw_last_word_end_ms` 2404→2604（VAD 2604）、21679→21859（VAD 21847）。P7.1 手动 Case C 确认通过（以用户本地记录为准）。可继续 Case D。
- **Case D 真实组件问题修复（2027-01-02 追加）**：会话 `p7-20270102-153459-f7ef62`（duplex+silero+faster-whisper）出现大量非用户话语识别/自说自话；AEC 检查有效（corr 0.0341/ratio 0.0036/passed）。诊断：① 13 次 `speech_start` 能量仅 0.0005–0.0036（几乎静音）但 Silero 概率 0.5–0.75 → `SileroVAD` 起点未要求能量门槛 → 静音被送 ASR 幻听；② 双工连续流帧到达/采样时钟漂移最大 -2901ms，`user_speech_start_ms` 用采样时钟与墙钟 tick 混用 → 代理开口后 ~90ms 即误触 bargein；③ ASR 帧时间与 VAD 不同源。修复：`SileroVAD` 起点/持续都要求 `prob≥threshold 且 energy≥energy_floor`；会话维护与 VAD 同源的音频采样时钟并把 `user_speech_start_ms` 漂移补偿到墙钟；送 ASR 的帧时间改同一音频采样时钟；CPU 演示默认 ASR partial 间隔 600→1500ms。验证：新增低能量不触发 speech_start 单测；全仓 181 项（1 skipped）通过；真实冒烟全项通过。需重启服务端后 Case D 新会话复测；D2 的 AEC 结果仍有效，D3/D4 重做。
- **Case D 第二次会话（`p7-20270102-154754-612c8b`）修复（2027-01-02 追加）**：用户记录 D3“不一定/备注否/缺 llm_cancel”、D4“停下等下一句”、D5 align 失败（`decision_audio_lag` n=11 最大 381ms）。核对：`vad_asr_end` 通过（52ms），4 次 policy bargein 决策均有 `fallback_reason=sustained_user_speech`（8353/18204/53770/62653；后两次是“嗯嗯嗯”512ms/“好的”448ms 因墙钟漂移被误断），`llm_cancel` 仅 t1 有（其余 LLM 已 `llm_done`、仅 TTS 被取消），`agent_turn_end` completed 4/cancelled 4/stopped 3。修复：① 双工收包循环每帧 `await asyncio.sleep(0)` + 默认 tick 120→100ms（避免突发帧饿死 ticker，修 decision_audio_lag）；② VAD 适配器增加 `audio_t_ms`，Stub/Silero 统一用音频采样时钟产生 event_t，`user_speech_ms` 改用音频采样时长（短附和不误触发，持续非附和 ≥600ms 音频才让出）；③ `_cancel_agent` 写 `tts_cancel` 时间轴记录并记 `llm_in_progress`，明确 `llm_cancel` 条件。新增墙钟漂移护栏单测与 `tts_cancel` 断言；全仓 **182 项（1 skipped）**通过；真实冒烟/P8/P9 stub/浏览器 E2E 回归通过。需重启服务端重测 D3/D4/D5。

## 2027-01-02 追加：Case D 第三次会话（`p7-20270102-160817-f45073`）修复（回复错位 / partial 归因 / 末词能量跨短低能量帧）

- 会话配置：duplex + silero-vad-onnx + faster-whisper-base + timing-head-v0.1 + 浏览器 TTS；AEC 回环 `passed=true`（corr_max 0.017、lag_ms 207.2、echo_ratio 0.0025、bargein_allowed=true）；log_hash `97d7c2f95148da095925bf748ba9f54b5d454e8f8c5a84e8994e18a0184f9917`，3058 条记录；审计通过（5 回合、1 bargein、1 次护栏让出、0 error）；`playback_order` 通过（15/15）。
- 对齐未通过（均已定位并修复，待重启后新会话复测）：
  - `vad_asr_end` n=8 最大 160ms：唯一超标对“你的功能是什麼?”（ASR raw 末词 end 32663 vs VAD end 32823）；末词后 20ms 帧 RMS 0.0141 略低于 0.015 门槛，挡住能量延伸。修复 `refine_last_word_end(..., max_gap_ms=40)` 允许跨过 ≤40ms 低能量帧；按录音离线模拟 8 对偏差 36/12/48/32/36/24/4/24ms（该对→32799，偏差 24ms）。
  - `decision_audio_lag` n=5 最大 632ms：决策 t=34734 实际在等 ASR partial 文本，但 `_last_audio_event` 只在 VAD/committed 更新，仍归因到 speech_end 34102。修复：partial 到达时更新 `_last_audio_event`（带 detect_t_ms）；配合 pending-commit 门控，speak 落在 committed（35318）后的 tick 35345，lag 27ms。
- D4 回复错位（新发现）：3 轮均 completed，但回复慢一拍——t3 实际回的是上一句“好的”（`我听到你说“好的”。`），t4 才回答“你的功能是什么?”；因 ASR 未 committed 时 partial 触发 speak，取到旧 `last_user_text`。修复：新增 `_utterance_pending_commit`（speech_start 置 True、asr_committed 清 False、on_audio_end 无 committed 清 False），tick 中 pending 时 `requires_response=false`，等 committed 后再由策略决定。新增 `TestUtteranceCommitGate`。
- D3：持续非附和说话在 t=13726 触发 bargein（decision `speaking→interrupted`、`hold`、`fallback_reason=sustained_user_speech`、`yield_guard=true`、`speech_ms=672`），时间轴含 `bargein`、`tts_cancel`、`agent_turn_end=cancelled`；该次 `llm_in_progress=false`（LLM 已 `llm_done`，仅 TTS 被取消），无 `llm_cancel` 属预期。短附和“嗯”“好的”未触发 bargein。
- 验证：全仓 **184 项单测（1 skipped）**通过；`--scenario real` 冒烟通过；P8/P9 stub 门禁通过；浏览器伪媒体 E2E（3 场景）通过。需重启服务端后用新会话重测 D3/D4/D5。

## 2027-01-02 追加：Case D 第四次会话（`p7-20270102-161649-697313`）验证与附和修复

- 会话配置：duplex + silero-vad-onnx + faster-whisper-base + timing-head-v0.1 + 浏览器 TTS；AEC 回环 `passed=true`（corr_max 0.0176、lag_ms 83.6、echo_ratio 0.0038、bargein_allowed=true）；log_hash `48352922453da3260cd388b5919d8e05519e85af43ed6ebf5b0f7b45c8ff5ec2`，4167 条记录；审计通过（7 回合、2 bargein、2 次护栏让出、0 error）。采样时钟漂移 -785ms（正常帧 106.72s vs 墙钟 105.89s；45 帧 AEC 探测不参与）。**对齐通过**：`vad_asr_end` n=8 最大 28ms、`decision_audio_lag` n=7 最大 101ms、`playback_order` 18/18、`playback_position` 不适用。**D4 修复生效**：7 个回合的用户文本都等于当前 committed 文本（上一轮“慢一拍”未再出现）。
- D3 持续非附和打断正常：t=13171 `speech_ms=640` 触发 `sustained_user_speech`，含 `bargein`/`tts_cancel`/`agent_turn_end=cancelled`；两次 bargein 的 `llm_in_progress=false`（LLM 已 llm_done、仅 TTS 被取消），无 `llm_cancel` 属预期。
- **本会话新发现（D3 附和未通过，已修待测）**：“好的”未打断未回复；但“嗯嗯嗯”（有声 448ms）在 t=19381 触发 bargein（`speech_ms=600`），committed “嗯嗯嗯” 还触发回复（t=20304）。原因：① `is_backchannel_text("嗯嗯嗯")` 因中文按字符切分 token=3 >2 判为非附和；② 护栏回退上一句 `last_user_text`（非附和）当附和判断；③ 持续说话时长按经过时间算，448ms 有声 + 152ms 尾静默凑到 600ms。修复：`is_backchannel_text` 支持重复/拼接附和（token ≤4 全为附和词，或去标点后由附和词完整拼成且 ≤8 字，如“嗯嗯嗯/好的好的/嗯嗯好的/okok”）；护栏只用当前话语 partial；VAD 适配器增 `last_voiced_audio_ms()`，会话 `user_speech_ms` 用有声时长（尾静默不计入）。新增 3 项单测；全仓 **187 项单测（1 skipped）**通过；真实冒烟/P8/P9 stub/浏览器 E2E 回归通过。
- 说明：若连续“嗯”到有声 ≥600ms 且 partial 未到仍可能先让出（committed 为附和时不回复）；真实打断短句仍按有声 ≥600ms 让出；识别错误（如“这里是麦冬牢”）属 ASR 质量问题。旧会话不追溯；需重启服务端后用新会话复测 D3 附和项（align/D4/D5 本次已通过）。

## 2027-01-02 追加：Case D 附和复测通过（`p7-20270102-162513-e4b76b`）——D3/D4/D5 全通过

- 会话配置：duplex + silero-vad-onnx + faster-whisper-base + timing-head-v0.1 + 浏览器 TTS；AEC `passed=true`（corr_max 0.0113、lag_ms 69.6、echo_ratio 0.0102、bargein_allowed=true）；log_hash `db85278998779c372a5f50d79204c043f50491a76f0975a8c9083f7763386f52`，1845 条记录；审计通过（2 回合、1 bargein、1 次护栏让出、0 error）。
- **对齐通过**：`vad_asr_end` n=5 最大 20ms、`decision_audio_lag` n=2 最大 69ms、`playback_order` 6/6、`playback_position` 不适用。
- **D3**：持续非附和 t=18096（`speech_ms=640`、`sustained_user_speech`）正确让出；时间轴含 `bargein`/`tts_cancel`/`agent_turn_end=cancelled`，`llm_in_progress=false` 故无 `llm_cancel` 属预期。附和“嗯嗯”（26560）与两次“好的”（36727/37892）**未打断、未触发新回复**（`speak_without_requires_response`）——上一轮修复生效。
- **D4**：2 个回合回复均对应当前 committed 文本。与 `161649-697313`（7 回合、对齐 28ms/101ms、AEC 通过）合计覆盖 Case D 各项；人工听感与最终勾选以用户本地记录为准。下一步 Case E（Piper 服务端 TTS）。

## 2027-01-02 追加：Case E 服务端 Piper TTS（`p7-20270102-162831-4d079a`）——playback_position 口径与播放断续修复

- 会话：ptt + stub VAD/ASR + `tts_mode=piper`；log_hash `638df0dd08b8e5db85f4f6440445134066223a1b2ab15822c8a5e4841e088e16`，702 条记录。用户 align：`playback_position` 未通过（n=2 最大 2095ms），其余项通过。
- 定位：t1 完整播放位置 3820ms vs chunk 累计 3819.8ms（0.2ms，正常）；t2 为客户端“停止播放/打断”回合（stopped pos 1574ms、`agent_turn_end=stopped`、`client_event client_stop`），旧对齐只跳过 bargein/tts_cancel 回合，误把停止回合按整段 3668.8ms 比对 → 2095ms。另 `ServerPcmPlayer` 逐 40ms 块等 `onended` 再 `now+20ms` 排下一块 → 每块 ~20ms 空隙（96 块≈1.9s），语音断续；且 `_emit_sentence` 在 LLM 循环里等待 Piper 整句合成，阻塞后续 token → 句间 ~2.3s 停顿。
- 修复：① 对齐跳过 `agent_turn_end` 为 stopped/cancelled 的回合（阈值 100ms 未改；全部被打断时记“不适用”）；② `web/p7/playback.js` ServerPcmPlayer 改无缝排程（nextStartTime 累加、一次排完、ended/stopped 语义不变）；③ 服务端 TTS 句子队列 + `_tts_worker`（LLM 不阻塞，chunks 保持顺序，`llm_done` 仍最后发出）。
- 验证：全仓 **191 项单测（1 skipped）**通过（新增对齐 2 项、Node 播放器测试、TTS 解耦测试）；`--scenario tts_piper` 冒烟通过（`smoke-tts_piper-20270102-163441`：playback_position 0ms、align --strict 通过）、真实冒烟、P8/P9 stub、浏览器 E2E 通过。旧会话重跑 align 已通过；音质需重启服务端后人工复听，复测可加 `P7_LLM_CHUNK_DELAY_MS=0 P7_LLM_CHUNK_CHARS=64` 排除 stub LLM 节奏；首句冷加载 Piper 约 1.5s。

## 2027-01-02 追加：Case E 复测通过（`p7-20270102-163910-e7e385`）

- 会话：ptt + stub VAD/ASR + `tts_mode=piper`（含 `P7_LLM_CHUNK_DELAY_MS=0 P7_LLM_CHUNK_CHARS=64`）；log_hash `cfd0534840c6cb2bd3eee1b86ea3b2f38b84322606ace1348f92d36ce318c82c`，595 条记录；3 回合、0 bargein、0 error。
- **align `--strict` 通过**：`vad_asr_end` n=3 最大 0ms、`decision_audio_lag` n=3 最大 0ms、`playback_order` 6/6、`playback_position` n=2 最大 0ms（t2 客户端停止回合同口径跳过）。
- **修复验证**：t1 音频 3645.6ms、播放 started→ended 3876ms（修复前 3819.8ms 音频历时 8146ms）；t3 3668.8ms 音频历时 3993ms → 无缝排程生效。t1 两句 `tts_text` 在 1870/1871ms 连续发出，`llm_done` 在最后 chunk 后（4086ms）→ LLM/TTS 解耦生效。t2 点击“停止播放/打断”在 position 1652ms 立即 stopped。
- 用户确认 Case E 通过；前一会话 `162831-4d079a` 保留为修复前证据。下一项 Case F（Android Chrome + `adb reverse`）。

## 2027-01-02 追加：Case F Android/HarmonyOS Chrome（`p7-20270102-165633-3ac309`）通过

- 设备：HUAWEI MatePad 11.5''S，HarmonyOS 4.2.0.166 / Android 12，Chrome 109.0.5414.118（UA `X11; Linux x86_64 … Chrome/109.0.0.0`）；用户确认 `adb` 正常、PTT 正常。服务端：ptt + stub VAD/ASR + 浏览器 TTS（默认 `run_p7_demo.sh`，手机访问 `http://localhost:8000/` + `adb reverse tcp:8000 tcp:8000`）。
- **对齐通过（含不适用项）**：`vad_asr_end` n=3 最大 0ms、`decision_audio_lag` n=3 最大 7ms、`playback_order` 12/12、`playback_position` 不适用（浏览器 TTS）；审计 3 回合、0 bargein、0 error；log_hash `407ce2070f41ec1093e77939807c3a97680419f9cbb05e5d2c55785e46f318f1`（1058 条记录）。
- 3 轮 PTT 全链路均完成（VAD→committed→agent_turn_start→TTS 播放→agent_turn_end=completed 3/3），无串话/重复；duplex/AEC 可选未做；清理 `adb reverse --remove tcp:8000` 待用户确认。下一项 Case G（iPhone HTTPS + mkcert）。

## 2027-01-02 追加：P7.1 人工验收收尾（B–F 通过、G 跳过）与 P7.2 真实设备证据汇总

- **P7.1 人工验收**：Case B、C、D、E、F 通过（见 `reports/p7_audio_report.md` §18–§25：C `151802-2ed4f2`、D `161649-697313`/`162513-e4b76b`、E `163910-e7e385`、F `165633-3ac309`）；**iPhone Case G 由用户决定跳过（未测、不计通过）**，记录写在用户本地 `reports/p7_1_manual_acceptance.md`（未提交）。Case G 跳过不阻塞桌面/Android（手册口径）。
- **P7.2 真实设备证据**：新增 `reports/p7_2_real_device_evidence.md`（+ `_metrics.json`/`_sessions.json`）：5 个真机会话、17 回合（LLM 均为 stub；C/D 为真实 VAD/ASR；E 为 Piper；F 为 Android/HarmonyOS Chrome）。align 全通过；AEC 2 次通过（corr 0.0176/0.0113）；Piper `playback_position` 0ms；duplex 打断：VAD 检测→hold p50 401ms/p95 412.7ms（n=3）、hold→客户端 stopped 5–6ms；**真实设备墙钟：VAD 说完检测→首音频 p50 1844ms/p95 3074ms（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默）高于 P7 暂定 1.5–2.0s**；event_t 口径 2588/4254ms 受采样时钟漂移影响不作墙钟结论（墙钟数据 `reports/p7_2_real_device_evidence_wall_metrics.json`；LLM stub TTFT ~122ms）。**非正式门禁**：仍需 4090 Qwen3-4B+真实 VAD/ASR+真机组合、更多样本、真实网络抖动/WebRTC/Opus、公网合规评审；P9/P7.2 阻塞项已同步更新。
- **工具修复**：`tools/diagnose_vad_asr.py` 新增 `_map_streams`，AEC 回环探测帧只推进 `audio.wav` 字节偏移、不计入 VAD/ASR 语音流（原实现导致 chunk/末尾位置整体偏移、出现上万 ms 假偏差）；新增 `tests/test_diagnose_vad_asr.py` 2 项；全仓 193 项（1 skipped）通过。
- 下一步：P7.2 正式门禁（需 4090 租用 + 真实设备组合；见 `docs/P7_2_RUNBOOK.md` §4/§6）、或真实网络/WebRTC/Opus、公网合规评审；iPhone 由用户决定跳过。

### 2027-01-02 追加：PTT ASR 收尾抑制 partial（性能优化）与真实设备首音频时钟口径修正

- 问题：PTT 释放（`on_audio_end`）时 ASR worker 队列中仍有排队 push 帧，会先跑 partial 转写（`faster-whisper base` CPU 约 0.7–1.3s/次）再跑 flush committed；真实录音 `150644-8be5c5` 释放后仍产出两次 partial（2901/3729ms），4388ms 才 committed。
- 修复：`runtime/audio/session.py` 增加 `_asr_pending_flushes`（VAD speech_end/on_audio_end 入队 flush 时 +1、worker 处理 flush 后 -1）；>0 时对排队 push 传 `suppress_partial=True`（只缓冲、不 partial）；`StubASR`/`FasterWhisperASR.push` 新增 `suppress_partial`（默认 False，正常行为不变）。新增 2 项单测，全仓 **195 项（1 skipped）**通过；离线实时回放（真实录音，`partial=600`）收尾 3578→661ms（跳过 30 次排队 partial）；stream1 866→850ms、`145104` 918→937ms（无积压无可压缩）；默认 `partial=1500` 下约 0–100ms（尾部延迟优化），partial 显示与 committed 内容不变。
- 证据口径修正：`p7_latency_report.py` 的 `event_t` 音频时钟与墙钟相减在双工漂移下会高估（工具已加警告）；真实设备结论改用墙钟：**VAD 说完检测→首音频 n=17 p50 1844ms/p95 3074ms**（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默），原始数据 `reports/p7_2_real_device_evidence_wall_metrics.json`；仍高于 P7 暂定 1.5–2.0s，需继续优化/GPU 后复测，不改阈值/口径。报告 `reports/p7_audio_report.md` §27。


### 2027-01-02 追加：服务端 Piper TTS 会话预加载（首轮首块 2401→720ms）

- 修复：`runtime/audio/server.py` 新增 `preload_tts_adapter()`，`make_session` 在 `session_ready` 之前加载 Piper 声音模型（失败不阻断），把约 1.2–1.5s 冷加载移出首轮回复；新增单测 1 项，全仓 **196 项（1 skipped）**通过。
- 验证：`--scenario tts_piper` 冒烟 PASS（`smoke-tts_piper-20270102-174342`）：`first_tts_chunk_ms` 720ms（改动前同场景 2401ms/2057ms）、`tts_total_ms` 1625ms（前 3341ms）；对齐/播放全部通过；Case E 首轮冷加载延迟预期同幅降低（真实设备复测待做）。报告 `reports/p7_audio_report.md` §28。


## 2027-01-02 追加：墙钟首音频指标入工具、P9 会话清理/合规自评清单、P8/P9 状态同步

- **延迟工具墙钟指标**：`tools/p7_latency_report.py` 新增 `speech_end_detect_to_first_audio_ms`（VAD detect_t→首 playback started）与 `ptt_release_to_first_audio_ms`（PTT audio_end→首音频），并在报告与指标说明中标注 `event_t` 音频采样时钟≠墙钟的警告；`reports/p7_2_real_device_evidence_metrics.json` 重生成，墙钟结果与 `reports/p7_2_real_device_evidence_wall_metrics.json` 一致（VAD 说完检测→首音频 n=17 p50 1844/p95 3074ms；PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms）。以后 4090+真机门禁直接出正确口径。
- **P9 本地运维/合规准备**：新增 `tools/p7_cleanup_sessions.py`（默认 dry-run，只处理 `.cache/p7/sessions` 直接子目录，拒绝遍历/符号链接，`--apply` 需显式过滤条件）+ `tests/test_p7_cleanup.py`（4 项）；本地现状 221 个会话/46.8MB（`--older-than-days 14` 匹配 0 个，未删除任何文件）。新增 `docs/P9_COMPLIANCE_CHECKLIST.md`（公网部署/隐私合规自评：数据清单/采集同意/传输与鉴权/存储保留与清理/`/metrics` 与审计/第三方许可/待人工评审问题），明确**待人工评审、不宣称通过**；P9.md 增 P9.0.6 范围与阻塞说明。
- **P8 状态同步**：P7.1 人工验收 B–F 已通过、G 跳过；WebRTC/Opus 仍暂延后，新前置条件为取得真实网络抖动/丢包样本（真实设备 AEC 已通过）。
- 全仓 **200 项单测（1 skipped）**通过（新增清理工具 4 项）；`audit/privacy_check.py` 六项仍通过（含信息项）。


### 2027-01-02 追加：P8 本地网络抖动注入探测（非真实网络）

- 新增 `tools/p8_jitter_proxy.py`（独立 reader/sender 按“到达时间+延迟”发送，保序；延迟/抖动/周期突发停顿；关闭前先排空）+ `p8_sim_user.py --net-*` + `scripts/run_p8_network_probe.sh` + 4 项单测。报告：`reports/p8_baseline_2x2_report.md`、`reports/p8_network_probe_report.md`、`reports/p8_network_probe_harsh_report.md`。
- 结果：基线 2×2 全过（接话 496ms/打断 2.9ms/让出 454ms，p95）；50ms 单向+0–30ms 抖动+250ms/2s 停顿全过（671/151/523ms，6 会话 27s）；120ms+0–80ms+600ms/3s 仅打断响应 332ms>200ms 未通过；抢话/误打断均 0%。结论：LAN 量级注入下 WS PCM16 仍有余量；打断响应对 RTT 敏感，WebRTC/Opus 不消除 RTT；仍缺真实网络丢包/抖动样本，非正式门禁。文档 `docs/P8.md` §9。


### 2027-01-02 追加：浏览器服务端 PCM 抖动端到端探测（含收尾竞态修复）

- `web/p7/app.js` 增加 `window.P7_WS_URL` 测试注入点（默认同源 /ws，不影响正常页面）；`tools/p7_browser_e2e.py` 新增 `browser_pcm_playback`（服务端 Piper PCM + `ServerPcmPlayer` WebAudio）与 `--net-*`（本地抖动代理）；E2E 点“结束会话”后等待 `session_end` 日志再关页面；`p8_jitter_proxy.py` 在一端结束后给另一端最多 2s 排空（修复最后 `session_end` 被丢弃导致 `transport_lost` 的竞态）。新增 `scripts/run_p7_browser_pcm_probe.sh` 与 1 项单测。
- 结果（n=3，每会话 1 轮）：基线 gap 539.2/469.2/520.6ms；注入 50ms 单向+0–30ms 抖动+250ms/2s 停顿 gap 450.9/433.1/425.2ms；全部通过、`playback_position` 通过、无 `transport_lost`；浏览器全量 E2E 4 场景通过（34.8s）。报告 `reports/p7_browser_pcm_{baseline,jitter}_report.md`、`reports/p7_browser_e2e_report.md`；非真实网络/真实扬声器听感，不替代 P7.1/P7.2 正式门禁。文档 `docs/P8.md` §9.1。


### 2027-01-02 追加：浏览器断网→手动重连 E2E（非真实网络）与全量注入 5 场景

- `tools/p8_jitter_proxy.py` 新增 `--cut-after-ms N`（默认只断第一个连接，重连后的新会话不再断；模拟网络中断）；`tools/p7_browser_e2e.py` 新增 `browser_network_drop`：约 2.5s 后断链 → 前端提示“连接已断开…清空缓冲队列…不会自动重试”、保持未连接 2.5s → 手动点“连接并开始”得到新 session_id → 1 轮 PTT 完成 → 正常结束会话。首会话 `transport_lost`/`session_close=transport_lost`，恢复会话审计/对齐通过且 `session_close=session_end`、无 `transport_lost`。新增 2 项单测。
- 全量浏览器 E2E 5 场景（ptt/aec_duplex/disconnect/pcm_playback/network_drop）：基线 5/5 通过（44.6s）；本地注入 50ms+0–30ms+250ms/2s 下 5/5 通过（50.3s）。报告 `reports/p7_browser_e2e_report.md`、`p7_browser_e2e_jitter_report.md`、`p7_browser_network_drop_report.md`；文档 `docs/P8.md` §9.2。仍为伪媒体+本地代理模拟，不替代 P7.1/P7.2 正式门禁。


### 2027-01-02 追加：4090 已租到；P7.2 真机执行清单/证据工具/流量估算；P9 合规评审按用户决定跳过

- 用户已租到 4090，开始 P7.2 真机+4090 门禁执行。
- 新增 `docs/P7_2_DEVICE_GATE.md`（可执行清单：4090 `setup_p7_env`、4B+真实 VAD/ASR+Piper/浏览器 TTS 启动、Windows `ssh -N -L 8000:127.0.0.1:8000`、Chrome 真机 PTT 3 轮 / duplex AEC / 打断/附和/按钮、`tools/p7_2_device_evidence.py` 回收、`run_p7_4b_measure.sh` 扩样本、结果回传与判定口径）；`docs/P7_2_RUNBOOK.md` 增执行清单指引与 §7 移动/远程流量估算。
- 新增 `tools/p7_2_device_evidence.py` + 单测（一次汇总多会话的组件/UA/AEC/align 非strict+strict/审计/墙钟指标，输出 MD+JSON，明确非正式门禁结论）。
- 流量估算（现行 WS PCM16）：上行 32KB/s；服务端 TTS 下行 32KB/s；决策 JSON 常驻约 3.1KB/s（≈11MB/h）；PTT 每轮约 0.12MB（浏览器 TTS）/0.24MB（Piper）；duplex 10min 约 21/30.7MB；最坏 1h 全双工+Piper ≈241MB；`adb reverse` USB 不计蜂窝流量。
- P9 合规评审：用户决定本项目按**实验用项目**推进，跳过该人工评审（不宣称通过/不用于生产；清单保留，将来公网部署仍需评审）。P9/P7.2 剩余阻塞只剩 P7.2 正式门禁与真实网络/WebRTC/Opus。

### 2027-01-02 追加：新 GPU 镜像一键准备/启动 P7.2 真机门禁脚本

- 新增 `scripts/run_p7_2_device_gate_gpu.sh`（可执行；`[check|ptt|duplex]`，默认 `ptt`）：拉代码（可 `P7_GATE_PULL=0`）→ `scripts/setup_gpu_env.sh`（可 `P7_GATE_SKIP_GPU_ENV=1`）→ `P7_DEPS=full P7_ASR_MODEL=small bash scripts/setup_p7_env.sh` → 缺失时 `MODEL_DIR=... bash scripts/download_model.sh` 下载 Qwen3-4B（`P7_AUTO_DOWNLOAD=0` 关闭）→ 检查 `nvidia-smi`/torch CUDA/4B/`faster-whisper` small/Piper（`P7_TTS=piper` 时）→ 以 `P7_LLM=qwen3-4b P7_LLM_DEVICE=cuda P7_LLM_DTYPE=bfloat16 P7_LLM_MAX_NEW_TOKENS=96 P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=zh P7_TTS=browser|piper P7_POLICY=sft P7_HOST=127.0.0.1 P7_PORT=8000` 启动 `scripts/run_p7_demo.sh`（duplex 加 `P7_AEC_CHECK=1`），日志 `.cache/p7/gate/p7_2_gate_<phase>_<时间>.log`，最多等 180s 至 `/health` 的 `llm_preloaded=true` 并打印健康摘要、SSH 隧道与证据回收命令；`P7_GATE_SKIP_SETUP=1` 跳过已就绪准备；`check` 只检查不启动；前台 `wait` + trap 清理；`bash -n` 通过，健康摘要块用 `HEALTH_JSON` 环境变量注入（修复 heredoc 与 herestring 覆盖的问题）。
- 文档：`docs/P7_2_DEVICE_GATE.md` §0（新 GPU 镜像一键准备/启动 + 环境变量表）、`docs/P7_2_RUNBOOK.md`、README、PLAN 同步；新增 `tests/test_p7_2_gpu_script.py`。
- 用途：换用新 GPU 镜像/新租用实例时照 `git clone` + `bash scripts/run_p7_2_device_gate_gpu.sh check|ptt|duplex` 执行；模型/依赖/录音仍只在 `.cache` 不入库，不替代正式门禁；真机操作与证据回传按 `docs/P7_2_DEVICE_GATE.md`。
- 用户反馈：4090 上 `check` 在安装 torch 阶段看起来卡住。排查为 `setup_gpu_env.sh` 用 `--quiet` 静默下载 CUDA torch + nvidia 依赖（约 1–3GB、数分钟），并非死锁。修复：移除 `--quiet` 显示 pip 进度并打印体积/耗时提示；`setup_gpu_env.sh` 增加 `--timeout 60 --retries 3`；门禁脚本新增单步超时 `P7_GATE_SETUP_TIMEOUT_S`（默认 7200s，0=不限时，超时明确报错）并把“是否 GPU 主机”检查提前到所有安装之前（无 GPU 本机直接退出，不清理 `.cache/vendor` torch）；`P7_GATE_SKIP_GPU_ENV=1`/`TORCH_INDEX_URL` 说明写入文档与 `troubleshooting`（`docs/P7_2_DEVICE_GATE.md` §0）。
- 用户再反馈：4090 上下载已 25 分钟。核实：慢网络下 CUDA torch+nvidia 依赖（1–3GB）可能 10 分钟以上；正确观察点是 `/tmp/pip-*` 与 `~/.cache/pip`（`--target` 安装前 `.cache/vendor` 不增长，先前提示有误，已改）；修复只设 `TORCH_INDEX_URL` 时 `TORCH_SPEC` 为空导致 pip requirement 无效的 bug（现在按驱动自动补 spec；实测 SJTU 镜像 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/` 能解析 `torch-2.6.0+cu124` 768MB，PyPI 依赖建议 `PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/`）。
- 用户再反馈：`download_model.sh` 超时（1800s），当时 4B 模型已下到 7.35/8.06GB（约 91%）。原因：我新增的单步默认 1800s 超时把接近完成的模型下载中止了（不是下载失败）。修复：默认超时改为 7200s（2h）并支持 `P7_GATE_SETUP_TIMEOUT_S=0` 不限时；超时提示说明分片保留/断点续传；`download_model.sh` 提示支持断点续传；文档写明 HF 未完成分片在 `<MODEL>/.cache/huggingface/download/`（`.incomplete`），重跑按 `Range` 续传、不要删目录；新增测试断言默认 7200、`-gt 0` 分支与续传提示。
- 进一步修复：HF `snapshot_download(local_dir=...)` 会先落盘 `config.json` 等小文件，原 `[ -f config.json ]` 的“已存在”判断会把 91% 的模型误判为完整而跳过续传。`download_model.sh` 新增 `model_complete()` 与 `--check`（要求 `config.json` + 权重分片齐全 / index 引用分片齐全 + 无 `*.incomplete`），门禁脚本两处检查改用 `download_model.sh --check`；下载源列表去重（HF_ENDPOINT=hf-mirror 时不再重复试）；测试覆盖仅 config/齐全/带 .incomplete/index 缺分片。
- 用户新镜像实测失败：`[silero] 校验 Silero VAD` 报 `No module named 'numpy'`（torch 在 vendor、silero_vad 实例化时才 import numpy）。根因：新镜像无 numpy，`setup_gpu_env.sh` 装的 transformers 依赖缺失/被跳过，`setup_p7_env.sh` 语音依赖是 `--no-deps`，不会补 numpy。修复：`setup_p7_env.sh` 在核心依赖后显式检查并安装 `numpy/pyyaml/tqdm/tokenizers/huggingface_hub/safetensors/packaging/requests`（minimal/full 都做；语音列表加 numpy）；`setup_gpu_env.sh` 把 `transformers/accelerate` 从“仅重装 torch 时”移到独立 ensure 块（系统自带 CUDA torch 时也会安装，`--no-deps` 避免重装 torch，再显式补纯 Python 依赖）；门禁 `check` 预检 `numpy/transformers/silero_vad/faster_whisper`。测试补 3 项；本机验证这些 import 均可用（accelerate 本地缺但不影响 P7 服务）。
- 用户新镜像再报错：`transformers` ImportError——`tokenizers>=0.23.1,<0.24.0 is required ... found tokenizers==1.0.1`。原因：上一轮为补 numpy 而显式无约束安装 `tokenizers`，拉到 1.x，破坏 transformers 5.20.2。修复：`setup_p7_env.sh` 基础依赖不再装 tokenizers，改由 transformers 依赖解析；新增“transformers 可导入检查→失败且有 torch 时清理旧 tokenizers 并重装 transformers”；`setup_gpu_env.sh` ensure 块改为 `transformers` 正常装（按其约束解析 deps）+ `accelerate --no-deps` + `psutil`，装前清理不兼容 tokenizers；测试断言无约束 tokenizers 不再出现、清理与重装逻辑存在。教训：不要用无约束显式清单补 transformers 生态依赖。
- 用户反馈：门禁报“缺少或不完整的 4B 模型”，但模型看起来已下载完。检查发现旧 `model_complete()` 把任何 `*.incomplete` 都判为不完整，HF 中断重下后残留旧残片会误报已完整模型；且 `--check` 只给一句话不打印原因。修复：`download_model.sh` 的 `--check` 改为检查 `config.json` + `model.safetensors.index.json` 引用的分片存在且非空 + 分片总大小 ≥ `metadata.total_size` + tokenizer 文件存在；残留 `.incomplete` 只告警不判失败；失败时打印具体缺哪个分片/差多少字节；`snapshot_download` 返回成功后再跑一次完整性检查，未通过则提示并尝试下一源；门禁 step2 错误消息提示用 `--check` 查看原因。模型布局已核对（Qwen3-4B-Instruct-2507：3 分片 3.96+3.99+0.0996GB、index、tokenizer.json/config）。测试更新覆盖单文件/缺 tokenizer/残留 incomplete/index 缺分片/index 大小；新语义。
- 用户实测 `--check` 报 `权重未下完: 8044982000 / 8045591552 字节`。核对 hf-mirror 官方 index：`metadata.total_size`=8,045,591,552，而官方 3 个分片文件实际大小之和=8,044,982,000（3,957,900,840+3,987,450,520+99,630,640）——用户磁盘上 8,044,982,000 与官方分片字节数完全一致，模型是完整的；`total_size` 不是文件字节数（相差 609,552 字节）。修复：移除与 `metadata.total_size` 的比较；改为逐分片解析 safetensors 头（8 字节头长 + JSON 的 data_offsets），核对文件大小 ≥ 8+头长+最大偏移，能发现截断/损坏；单文件模式同样校验；缺分片/截断时打印具体文件与字节数。测试用人工构造的合法/截断 safetensors 夹具覆盖（含故意放大的 total_size 不再影响判定）。
- 4090 新镜像 `check` 已通过（`环境/模型检查通过（未启动服务）`），日志另有三条非阻断警告：① `piper-phonemize==1.1.0` 在镜像 Python 版本无 wheel（该包仅部分 CPython 版本，如 cp310；3.12+ 没有）；② 新镜像无 `curl`，导致冒烟样本与 Piper 声音下载 `curl: command not found`。修复：`setup_p7_env.sh` 新增 `fetch_url()`（有 curl 用 curl，无则 `python3 urllib` 回退），样本与 Piper 声音下载改用 `$HF_ENDPOINT` + `fetch_url`；Piper 安装失败提示明确写“piper-phonemize 1.1.0 只有部分 Python 版本 wheel（当前 python 版本），改用 browser”；门禁 `P7_TTS=piper` 时预检 `import piper` 并提前报错。测试补 curl 回退/piper 提示断言；默认 `P7_TTS=browser` 主流程不受影响，用户可直接进入 ptt/duplex。
- 用户反馈：4090 上 ptt 服务 `ss -tlnp` 显示 `127.0.0.1:8000 LISTEN`，但本机经云平台远程隧道访问 `http://127.0.0.1:8000/`（curl 5s 超时 0 字节）。原因：门禁默认只绑 127.0.0.1，云平台隧道/端口映射代理从实例外部连，连不到回环地址。修复：门禁新增 `P7_GATE_BIND_HOST=127.0.0.1|0.0.0.0`（默认 127.0.0.1）并传给 `P7_HOST`；打印的访问提示随之变化（0.0.0.0 时提示平台隧道填远端端口并警告无鉴权/测完关闭）；文档排查项补充：优先用平台 SSH 做 `ssh -N -L 8000:127.0.0.1:8000 -p …`，或 `P7_GATE_BIND_HOST=0.0.0.0 P7_PORT=…` 重跑。测试补常量断言。
- 用户补充：云平台对外端口强制为 8080。采用方案 B：`P7_GATE_BIND_HOST=0.0.0.0 P7_PORT=8080 ... ptt`，4090 上应 `0.0.0.0:8080` LISTEN，平台隧道远端端口填 8080，浏览器用平台给出的地址（同源 `/ws`，需平台支持 WS 升级）；若平台不支持 WS，回退 SSH `-L 8000:127.0.0.1:8080`。文档已补该示例。

### 2027-01-02 追加：4090 真机 PTT 首会话证据（阶段 A，浏览器 TTS）

- 会话：`p7-20270102-213339-bddb24`，`log_hash=03d66aebaafa0feea8f35007ae15764f8b1370e434df6e2388d6bb6c9d2e71b1`；mode=ptt；4 回合；4090 Qwen3-4B(cuda/bfloat16) + Silero VAD + faster-whisper small + browser TTS。
- 对齐（非 strict）：通过（含不适用项）——`vad_asr_end` n=5 最大偏差 16ms（≤150）、`decision_audio_lag` n=4 最大 tick 延迟 0ms（≤150）、`playback_order` 6/6 违规 0、timeline_integrity ok；`playback_position` 不适用（浏览器 TTS 无精确播放位置）→ strict 未通过属既定口径。审计通过。
- 延迟：TTFT p50 69.0 / p95 86.1ms（≤300 通过）；`first_tts_text_ms` p50 263.5 / p95 467.0ms；`playback_started_ms` p50 623.5 / p95 720.0ms。首音频墙钟：`speech_end_detect_to_first_audio_ms` p50 2491.0 / p95 3327.9ms；`ptt_release_to_first_audio_ms` p50 1983.0 / p95 3207.9ms——**超过 P7 暂定 1.5–2.0s 目标**；瓶颈为 ASR 收尾 `asr_commit_after_speech_end_detect_ms` p50 1575.0 / p95 2584.2ms，LLM/TTS 不是瓶颈；event 口径 `first_audio_after_speech_end_event_ms` p50 2751.0 / p95 3609.1 仅诊断。
- 样本：仅 1 PTT 会话 4 回合，低于清单建议的真机样本量（PTT ≥2–3 会话 ≥10 回合；duplex ≥1–2 会话）；声学 AEC（duplex）、打断/附和/停止按钮尚未测（AEC=-）；Piper 未测（新镜像 `piper-phonemize 1.1.0` 无当前 Python wheel）。原始 `reports/p7_2_device_gate_metrics.json` / `p7_2_device_gate_report.md` 待从 4090 推送后在本地核对。
- 判定：**P7.2 正式门禁仍阻塞，不宣称通过**；首音频未达暂定目标如实记录；下一步最小必需：duplex 阶段 B（AEC 检查、3+ 轮、>0.6s 持续说话打断、短“嗯嗯/好的”不打断、停止按钮），并尽量补 2 个 PTT 会话到 ≥10 回合；人工听感/设备/OS/Chrome/网络方式与 4090 费用待补。

### 2027-01-02 追加：4090 真机 duplex 会话证据（阶段 B，浏览器 TTS）与 P7.2 缺口

- 会话：`p7-20270102-214043-f131c5`，`log_hash=70d40712a1f444903cfc4497a8a14894e2f51c55bbce15e4d56115d74e2373f2`；mode=duplex；8 回合（completed 6 / cancelled 1（打断）/ stopped 1（停止按钮））；bargein=1、护栏让出=1；浏览器 Windows Chrome 159；AEC 回环 `passed=true, corr_max=0.0488, lag_ms=285.6, echo_ratio=0.005, bargein_allowed=true`（**通过**）；审计通过。
- 人工确认：AEC 通过；连续对话正常无重复；长回复时持续说话 >0.6s 立即停播，出现 `bargein`/`tts_cancel`/`agent_turn_end=cancelled`；`fallback_reason=sustained_user_speech` 记录在 **decision** 记录（`yield_guard=true`；本次护栏让出=1），不在 bargein/agent_turn_end 上；短“嗯嗯/好的”不打断；停止按钮立即停（stopped）；会话正常结束。
- 对齐：timeline_integrity 通过；decision_audio_lag max tick 93ms（≤150 通过）；playback_order 11/11 违规 0；`playback_position` 不适用；**`vad_asr_end` 未通过：n=9，最大偏差 1500ms（阈值 150ms）** → duplex align 未通过、strict 未通过；原因待查（需 align `违规明细`：可能是双工下未配对的 speech_end 造成 FIFO 配对错位，或真实 ASR 末词结束偏差；不预先改阈值/对齐逻辑）。
- 延迟：duplex TTFT p50 72 / p95 88.5ms（≤300 通过）；`speech_end_detect_to_first_audio_ms` p50 2622.5 / p95 3975.8ms（跨两会话 n=12 p50 2622.5 / p95 3954.0）；`asr_commit_after_speech_end_detect_ms` p50 1600 / p95 3290.2ms；`bargein_after_speech_start_detect_ms` 478ms（≤900 让出判定）；`playback_stop_after_speech_start_detect_ms` 631ms → 推算 hold→停播上报 ≈153ms（≤200 P8 门禁，待时间轴确认）；首音频仍超 P7 暂定 1.5–2.0s。
- 证据归档：`reports/p7_2_device_gate_metrics.json`、`reports/p7_2_device_gate_report.md`（2 会话/12 回合，用户回传附件复制入仓）；原始 `.cache/p7/sessions/...` 仅在 4090，不入库。
- 判定：**P7.2 仍阻塞，不宣称通过**：duplex 对齐门禁 `vad_asr_end` 有 1 项未通过（最大 1500ms）需定位；PTT 样本仍仅 1 会话 4 回合（用户稍后补）；Piper 未测（新镜像 `piper-phonemize` 无当前 Python wheel）；设备/网络/费用待补。
- Duplex `p7-20270102-214043-f131c5` 对齐违规明细（用户回传 align 输出）：① `end_mismatch`：`vad_event_t_ms=7815` vs `asr_last_word_end_ms=6315`，deviation **1500ms**（VAD 语音结束比 ASR 末词结束晚 1.5s）；② `asr_empty`：`vad_event_t_ms=30695`，`asr_t_ms=34517`，该 VAD 语音段对应的 asr_committed words 为空（可能是短附和“嗯嗯/好的”或噪声段被 faster-whisper 转写为空）。其余检查（timeline_integrity、decision_audio_lag max 93ms、playback_order 11/11）通过；`playback_position` 不适用。**当前对齐门禁判据下这两条是失败项，不修改阈值/判据**；下一步需用时间轴上下文（必要时重跑 duplex 并 `P7_SAVE_AUDIO=1` 保存 `.cache` 音频，不入库）判断是 VAD 拖尾/ASR 截尾、短附和空转写，还是配对问题，再决定运行时修复或如实记录。
- Duplex 时间轴上下文（用户导出）确认：① `fallback_reason=sustained_user_speech` **存在**——decision t=16010（state=speaking/action=hold/fallback=sustained_user_speech），同时 `bargein 16010`、`agent_turn_end cancelled 16010`；`playback_event stopped t=16163` → **hold→停播上报=153ms（≤200ms，P8 门禁通过）**；用户开口检测→bargein 478ms（≤900ms 让出判定）。② 1500ms `end_mismatch` 对应首句“你好,这是一条长语音测试”：VAD speech_end event_t=7815 detect_t=10168，ASR committed t=12253 last_end=6315；后续句子偏差 4–20ms（如 event_t 14215/last 14195、26375/26355、50407/50415、64487/64475、72839/72835、89127/89135），仅首句异常 → 倾向首句 VAD 拖尾（高概率/高能量尾音）或 ASR 末段截断，非全局时钟漂移；本次未开 `P7_SAVE_AUDIO=1` 无音频可离线复核。③ `asr_empty` 对应代理长回复播放期间（playback started t=30852，ended 34086）的一次短附和：VAD speech_end event_t=30695 detect_t=33049 → ASR committed t=34517 `last_end=None, n_words=0`，未打断（符合“附和不断”）；后续“好的”附和（ASR words last_end=42175，commit t=46315）能正常转写且未打断。**当前对齐门禁下 end_mismatch/asr_empty 仍是失败项**；下一步重跑 duplex 带 `P7_SAVE_AUDIO=1` 复现并用 `tools/diagnose_vad_asr.py` 查看首句尾部 VAD 概率/能量，或导出首句 speech_start/words 时间；不修改阈值/判据。
- 用户反馈“这个参数下识别我的语音很慢”。根因排查：`runtime/audio/server.py` 把 faster-whisper **硬编码 `device="cpu"`**（预加载 `FasterWhisperASR(device="cpu")` 与会话 `asr_kwargs["device"]="cpu"` 两处），`run_p7_demo.sh` 也未传 asr device/compute；即使 4090 也没用 GPU → `asr_commit_after_speech_end_detect_ms` p50 1.6–1.8s / p95 3.3s、首音频墙钟 p50 2.5s+（此前 4090 PTT/duplex 会话是 CPU ASR 数字，首音频超暂定目标的主因）。修复：`server.py` 新增 `--asr-device cpu|cuda`（默认仍 cpu 保兼容）、health 增加 `asr_device`/`asr_compute_type`、预加载打印并给出 CUDA/cuDNN 失败提示；`run_p7_demo.sh` 传 `--asr-device`/`--asr-compute-type` 并把 `.cache/vendor/nvidia/*/lib` 加入 `LD_LIBRARY_PATH`；门禁默认 `P7_ASR_DEVICE=cuda` + `P7_ASR_COMPUTE_TYPE=int8_float16` 并在 `check` 做 faster-whisper 设备预检（失败明确报错，可 `P7_ASR_DEVICE=cpu` 回退但慢）。文档 README/P7/RUNBOOK/DEVICE_GATE 同步；测试 223 项（1 skipped）通过。**对齐违规（首句 1500ms、asr_empty）与 ASR 设备无关，仍需另行定位/如实记录；P7.2 仍阻塞。** 下一步：4090 上 `git pull` 后 `check`（看 ASR 预检）→ 重跑 ptt/duplex 获取 GPU ASR 延迟数字。
