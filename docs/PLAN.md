# 全双工解码运行时 · 工作计划（待批准）

> 状态：草案 v0.1（2026-12-31）。本文件由会话内计划整理而来，未经批准不开始实施。

## 0. 一句话目标

按 **规则状态机 → 轻量时机头 → 事件级 GRPO → 离线多教师蒸馏** 的顺序，交付一个**可回放、可审计、可统计验证**的全双工解码运行时原型；在线路径只有“双流解码 + 时机决策 + 流式 KV 管理”，GRPO 与多教师蒸馏一律留在离线供能层。

## 1. 范围边界

| 在范围内 | 明确不在范围内 |
|---|---|
| 事件 IR（版本化）+ 校验器 | 改 Transformer decoder 结构 |
| 规则版双流状态机 + 回放器 | 在线调用多教师 |
| 流式语义解码 + KV Cache 管理 | 把 GRPO 做成全序列语义优化 |
| 轻量时机头 + 校准与回退 | 用神经奖励模型替代显式时间边沿奖励 |
| 离线单教师 GRPO + KL 锚定 | Antigravity 消费级账号 / 第三方代理 |
| 离线多教师蒸馏（路由→兼容性→动态加权） | 用 <20 条 DSH fine-tune 数据下架构结论 |
| 延迟/回退/灾难性遗忘门禁 + 审计链 | 纯音视频生成 |
| 语音产品层：VAD/流式 ASR/流式 TTS 级联、实时传输、产品化门禁（P7–P9） | 端到端 speech-to-speech 训练、音视频生成 |

## 2. 交付物

| 编号 | 交付物 | 内容 |
|---|---|---|
| D0 | 事件 IR v0.1 | 事件边界、时机标签、语义状态、延迟预算、版本号；JSON Schema + 校验器 + 文档 |
| D1 | 规则版状态机 | 静默 / 监听 / 准备说 / 说话 / 被打断 / 让步 / 附和；不确定时继续听 |
| D2 | 流式语义解码 | SFT 基座 + chunked prefill + KV Cache；打断时丢弃未完成缓存、保留上下文摘要 |
| D3 | 轻量时机头 | 共享 backbone 表征 + 语义状态 → 说/不说/继续听/打断/附和；阈值与回退曲线 |
| D4 | 事件级 GRPO | 训练/推理同源窗口；FCDR 风格显式时间边沿奖励 + KL 锚定；语义监控 |
| D5 | 多教师蒸馏 | 先路由 → 兼容性诊断 → 动态加权，蒸进语义 decoder，推理期不调用 |
| D6 | 门禁与闭环 | 端到端延迟/回退/抢话/语义退化/遗忘报告；审计回放闭环 |
| D7 | 语音 I/O 最小闭环 | VAD/流式 ASR → 运行时 → 流式 TTS，音频时间轴与事件对齐 |
| D8 | 实时与打断工程 | AEC/降噪客户端、可取消 TTS、WebSocket 音频流、断线降级 |
| D9 | 产品化门禁 | 并发会话、延迟拆账、监控埋点、隐私与安全审核、灰度回滚 |

建议目录：`schema/events/`、`runtime/fsm/`、`runtime/timing_head/`、`runtime/kv/`、`replay/`、`eval/`、`train/grpo/`、`train/distill/`、`audit/`、`docs/`。

## 3. 阶段计划（单人估算，时长待定投入强度后调整）

**P0 口径冻结（0.5–1 周）**
- 定义并评审 7 种状态的事件边界、时机标签、语义状态、延迟预算、版本号策略。
- 冻结指标与门禁阈值表。
- 第一次微调前记录基座通用能力基线分数；准备评估集与样本量下限。
- 退出条件：IR 评审通过；标注一致性 κ ≥ 0.7；标注不可得则显式标记阻塞。

**P1 规则状态机 + 回放器（1 周）**
- 纯规则状态机 + 回放器；每次决策记录事件、置信度、动作、延迟、版本号。
- 退出条件：标注集一致率达到约定；抢话率在阈值内；回放逐条可复现。

**P2 流式语义解码接入（1–2 周）**
- SFT 基座接入；TTFT、chunked prefill、KV Cache 实测；打断时丢弃未完成缓存并保留上下文摘要，测恢复后漂移。
- 退出条件：TTFT p50/p95、打断响应延迟进入预算。

**P3 轻量时机头（1–2 周）**
- 共享表征 + 语义状态 → 小头；离线回放评估准确率、混淆矩阵、ECE、阈值-回退曲线。
- 退出条件：优于规则基线；误打断率低于门禁；延迟占比在预算内。

**P4 事件级 GRPO（1–2 周，前置门禁）**
- 前置：事件窗口标注存在且同源；组内优势有比较对象，否则不动手。
- 奖励 = FCDR 风格显式时间边沿；KL 锚定为必选；训练与运行时共用同一份 IR 代码路径。
- 退出条件：相对 P3 显著提升且语义不越过退化门限；可回滚。

**P5 离线多教师蒸馏（1–2 周）**
- 先路由 → 兼容性诊断 → 动态加权；不做简单平均；只蒸进语义 decoder；推理期不调用教师。
- 退出条件：语义质量提升且时机指标无回归。

**P6 成型与门禁（1 周）**
- 端到端打断响应、让步延迟、抢话率、语义退化、灾难性遗忘（对照 P0 基线）。
- 审计链抽检；发布门禁清单与回滚 SOP。

**P7 语音 I/O 最小闭环（1–2 周）**
- 级联方案：VAD + 流式 ASR → 事件 IR → 解码运行时 → 流式 TTS。
- 统一音频时间轴：音频帧、词时间戳、事件边界、TTS 播放位置同一时间基准。
- 退出条件：能听、时间戳对齐核对通过；回放器支持音频时间线。

**P8 实时与打断工程（1–2 周）**
- 客户端 WebRTC 采集（AEC/降噪/AGC）+ WebSocket 音频流；TTS 可取消与缓冲丢弃；断线降级。
- 退出条件：模拟用户脚本测打断响应、接话延迟、抢话率进入门禁。

> **P8.0 状态（2027-01-01）**：无需真实设备/GPU 的自动部分已完成（断线降级/心跳、模拟用户脚本与门禁，见 `docs/P8.md`、`reports/p8_gate_report.md`）；WebRTC/Opus 延后（无真实设备/网络样本）；P7.1 人工验收 B–F 已于 2027-01-02 通过、iPhone G 由用户决定跳过（未测、不计通过）；P7.2 正式门禁仍阻塞（4090 4B+真机+更多样本）；真实设备证据见 `reports/p7_2_real_device_evidence.md`。

**P9 产品化门禁（1 周）**
- 延迟拆账（VAD + ASR + LLM 首 token + TTS 首包 + 网络抖动）、并发会话、监控埋点、隐私与安全审核、灰度与回滚。
- 退出条件：语音 MVP 门禁报告通过。

> **P9.0 状态（2027-01-01）**：本地自动部分已完成（并发/超限保护、`/metrics` 监控、隐私/安全自动审核、灰度/回滚 SOP、汇总报告，见 `docs/P9.md`、`reports/p9_gate_report.md`）；**语音 MVP 退出仍阻塞**（P7.2 真实设备正式门禁与更多样本、真实网络抖动/WebRTC/Opus、公网合规评审（用户 2027-01-02 决定按实验用项目跳过，不宣称通过/不用于生产）；P7.1 人工验收 B–F 于 2027-01-02 通过、iPhone G 由用户决定跳过不计通过；4090 真实 4B 并发/性能自动门禁已于 2027-01-02 通过但不替代真机门禁），不宣称通过。

依赖：P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7 → P8 → P9；P7 可在 P4–P6 期间并行准备，P8 依赖 P7。

## 4. 指标与统计门禁（数值待填）

| 维度 | 指标 | 来源 | 门禁 |
|---|---|---|---|
| 时机 | hold（让出话轮）F1；macro-F1（有支持类） | 留出 val 回放（reports/interactspeech_val_comparison.md、backbone_head_report.md、p4_grpo_report.md） | hold F1 ≥ 0.90；macro-F1 ≥ 0.90 且相对规则基线提升 ≥ +0.10（实测全量 val 特征头 0.980；子集共享表征 0.999；P4 GRPO 头 val 0.9949 / hold F1 0.9857，略低于 SFT 0.9959 / 0.9883，未启用） |
| 安全 | 误打断率（FP/总决策）、抢话率（预测 speak 但金标 hold） | 回放 + 端到端 | 误打断率 ≤ 1%；抢话率 ≤ 1%（全量 val 规则/特征头实测 FP=0） |
| 延迟 | TTFT p95；打断响应（回滚后首 token）p95 | 运行时埋点（4090 + Qwen3-4B，reports/p2_streaming_report.md） | TTFT p95 ≤ 300 ms；打断响应 p95 ≤ 200 ms（P2 v3 实测：TTFT p95 59.4 ms；回滚首 token p50 43.9 / p95 45.1 ms → 通过） |
| 语义 | 相对 P0 基座通用能力分数 | MMLU 全量 14042 为主 + GSM8K 抽样 200 为辅 + held-out 对话偏好（reports/p0_base_baseline.md、p5_semantic_compare.md、p5_heldout_eval.md） | ≥ 0.98×；基座实测 MMLU 68.8%（±0.77pp，macro 70.8%，0.98×≈67.4%）、GSM8K 92.0%（±3.76pp，0.98×≈90.2%）；P5 正式 LoRA（895 条；adapter e09edc0a）MMLU 68.7%（ratio 0.9981）、GSM8K 95.5%（ratio 1.0380）→ 门禁通过；held-out 50 条偏好 LoRA 胜率 82.0%±10.6%（judge qwen3.8-flash，同厂偏差风险） |
| 训练 | 组内奖励方差非零窗口占比；KL 散度；窗口数 | 训练日志 / P4 预检 reports/p4_precheck_report.md / P4 GRPO reports/p4_grpo_report.md | 非零方差窗口占比 ≥ 20%（SFT 特征头实测 0.3%；采样温度 scale=4 可达 39.6%；均匀策略 99.3%；P4 GRPO scale=4 首 epoch 34.2%→末 epoch 25.3%，KL 0.0085）；KL 上限待定 |
| 统计 | 样本量；GRPO 组大小 | — | 单次实验 <20 条不下结论；组大小 G ≥ 4（建议 8） |
| 工程 | 时机头延迟占比、KV 内存 | profiler / 基准（reports/p6_gate_report.md） | 时机头延迟占比 ≤ 10%（主机 CPU 实测 p50 0.048ms / p95 0.062ms，占 TTFT p95 59.4ms 的 0.105% → 通过）；KV cache p50 40.0 MB / p95 45.8 MB，CUDA 峰值 allocated 8319 MB / reserved 8609 MB（P2 v3）→ 通过 |

> 数字来源：2026-12-31 Demo / P2 / P4-precheck 实测；未测项标“待测”。
| 语音交互 | 打断响应、接话延迟、抢话率、附和适当率、回合准确率 | 模拟用户脚本 + 回放 + P7 会话时间轴（reports/p7_smoke_*.md、p7_audio_report.md） | P7.0（2027-01-01）：链路/时间轴/取消路径冒烟通过；P7.1 自动部分（2027-01-01）：150ms 对齐门禁（real 词尾偏差 40ms；tts_piper 全项通过、playback_position 0ms）、3 轮连续对话、AEC 回环代码/仿真冒烟、Piper 服务端 TTS 通过；**真实 Chrome 麦克风/扬声器、安静房间 AEC、设备验收与 P7.2 真实 4B 门禁数字仍待做**；P7.2 准备（2027-01-01）：CPU/stub 延迟拆账基线 reports/p7_latency_cpu_report.md（非门禁数字）；4090 4B 自动初值（3 会话 × 2 轮）：热 TTFT p50/p95 61ms、冷加载≈7.1s（报告 reports/p7_latency_4b_report.md；真实设备/更多样本/打断/AEC/P5 LoRA 仍待）；P8.0 模拟用户门禁（2027-01-01，stub，非真实设备门禁）：接话延迟 p95 508.4ms（≤2000，n=9）、TTFT p95 123.0ms（≤300，n=9）、打断响应（hold→停播上报）p95 6.7ms（≤200，n=3）、让出判定延迟 p95 471.7ms（≤900，n=3）、抢话率 0/3、误打断率 0/18 → 全部通过（reports/p8_gate_report.md）；4090 可选补测（2027-01-01，自动协议非门禁）：10 会话 × 2 轮全过，TTFT p50 70.5 / p95 75.0ms（n=20；首轮 72/75.5，热 62/70），启动加载 p50 6766ms + warmup p50 449ms（不计 TTFT），首音频 p50 652.5 / p95 660.3ms；服务端 --llm-adapter 4B+P5 LoRA smoke 通过（adapter e09edc0a…，2 轮 14 token，8/8 检查）——仍不替代真实设备门禁（reports/p7_extra_summary.md、p7_audio_report.md §15）；真实 4B 自动门禁（2027-01-02，4090，自动非门禁）：P8 模拟用户 3/3 场景通过（接话 p95 505.5ms≤2000、TTFT p95 69.8ms≤300、打断响应 p95 6.0ms≤200、让出判定 p95 555.9ms≤900、抢话 0/3、误打断 0/18），P9 并发 4×2 轮通过（TTFT p95 277.1ms、首音频 p95 1081.8ms、显存 8338/24564MiB、超限保护通过）——仍不替代真实设备门禁（reports/p8_gate_4b_report.md、p9_gate_4b_report.md） |
| 听觉 | ASR 词错误率、端点延迟、VAD 漏检/误检 | ASR/VAD 埋点 | 待定 |
| 发声 | TTS 首包延迟、自然度 MOS、被打断后残留播放 | 录音评测 + 埋点 | 待定 |

## 5. 风险与回退

| 风险 | 触发信号 | 回退动作 |
|---|---|---|
| 无事件标注 | P0 标注不可得 | 停 P4，仅用 P3 监督头 + 规则基线 |
| 时机流太重 | 决策延迟超预算 | 缩特征 / 换更小头 |
| 语义被带偏 | KL 上升、语义指标下滑 | 提高 KL 权重或回滚 checkpoint |
| 多教师冲突 | 冲突样本比例高 | 切断加权，改路由或单教师 |
| 抢话 | 误打断率超门禁 | 强制回退“继续听” |
| 账号/合规 | 出现代理路由 | 只允许 AI Studio / Vertex 标准 API |
| 架构误判 | 数据量 <20 条 | 结论标记为无统计意义 |
| 无回声消除 | 系统把自己声音当用户打断 | 先上 AEC，未解前不做打断判定 |
| TTS 不可取消 | 被打断后仍有残留播放 | 未实现可取消 TTS 前不上线语音 |
| 时间轴不统一 | 事件与音频时间戳对不上 | 统一时间基准，停止训练/评测 |

## 6. 学习排期（不占关键路径）

| 阶段 | 资料 | 目的 |
|---|---|---|
| P0–P1 | ① 李沐 Higgs Realtime Duplex；③ 全双工综述 | 调度直觉、backchannel/interruption 标签体系 |
| P2 | ④ KV Cache / Prefill-Decode / Chunked Prefill | 打断时的缓存管理 |
| P3 | ④ + 校准/置信度材料 | 阈值与回退策略 |
| P4 | ② DuplexPO（窗口选择、FCDR、KL 锚定）；⑤ GRPO 最小实现 | 够用即可 |
| P5 | ⑥ HuggingFace MOPD + verl OPD | 路由式多教师与冲突意识 |
| P6 | ⑦ DSH 教程 + dsh-fine-tune；⑧ Antigravity 标准路由文档 | 最小闭环与合规 |

## 7. 语音产品补充要点

> 详细设计见 `docs/P7.md`：客户端用手机/电脑浏览器 Web App；级联 VAD(Silero)→流式 ASR(faster-whisper)→IR/运行时→TTS；统一会话时间轴 timeline.jsonl；AEC 回环检查不通过则只保留 push-to-talk；里程碑 P7.0 能听 → P7.1 连续+打断+对齐 → P7.2 门禁。**不绑定 4090**：P7.0/P7.1 可本机无 GPU 用 stub/0.6B LLM + 浏览器 TTS 验证链路，4090 仅在 P7.2/P8 真实 4B 演示与门禁数字时开机。

- 先级联（VAD/ASR → 运行时 → TTS），不做端到端 speech-to-speech；级联可分层评估、分层回滚。
- AEC 是打断检测的前置条件：没有回声消除，系统会把自己的声音当成用户。
- 流式 TTS 必须可取消：被抢话时停下来，并丢弃未播出的音频缓冲。
- 统一时间轴：音频帧、ASR 词时间戳、事件边界、TTS 播放位置共用同一基准，避免训练窗口与线上对不上。
- 时机头需要预留声学特征输入（能量、音高、语速、笑声、嗯嗯），否则会漏掉“准备接话”的信号。
- 延迟账要分层：VAD 窗口 + ASR 增量 + LLM 首 token + TTS 首包 + 网络/抖动缓冲。
- 明确不做：音视频生成、端到端 speech-to-speech 训练不进入 P0–P9 关键路径。

## 8. 算力需求与工期估算

### 8.1 算力（按负载）

| 阶段 | 负载 | 建议规格 |
|---|---|---|
| P0–P1 | IR、规则状态机、回放器 | 无需 GPU |
| P2–P3 | 7B 级基座推理 + 小头训练/特征提取 | 1× 24GB（RTX 4090 / L4 / A10） |
| P4 | 事件级 GRPO（LoRA / 小头） | 1× 24GB 起步；48GB 更稳 |
| P5 | 多教师离线蒸馏（教师走 API + 学生 LoRA/微调） | 1× 48GB（L40S/A40）或 80GB（A100/H100） |
| P7–P9 | VAD + ASR + TTS + LLM 同机实时 | 1× 24GB 起步；48GB 舒适 |

- 起步建议：单卡 24GB 按小时租；到 P4/P5 再按需升到 48–80GB；不要一上来包月 80GB。
- 若语义流用 API，P2–P3 可不占 GPU；GRPO 与蒸馏仍需训练侧 GPU。
- 基座选 14B+ 或本地多教师时，直接按 48GB 准备。
- 预算参考：全项目约 130–220 GPU 小时（推理 70–100h、GRPO 40–80h、蒸馏 20–40h）。

### 8.2 工期（按投入强度）

| 投入 | 首个可回放原型（P0–P2） | 运行时成型（P3–P6） | 语音 MVP（P7–P9） | 总计 |
|---|---|---|---|---|
| 全职 35–40h/周 | 3–4 周 | +4–6 周 | +3–4 周 | 10–14 周 |
| 兼职 10–15h/周 | 6–9 周 | +8–12 周 | +6–9 周 | 5–8 个月 |

关键路径：事件标注数据、GPU 到位时间、AEC 与实时音频调试。

## 9. 决策记录（2026-12-31）

| 事项 | 结论 |
|---|---|
| 计划批准状态 | Demo 阶段已批准启动（2026-12-31）；P0–P9 全量计划仍未批准 |
| 基座与推理栈 | **已定：Qwen3-4B-Instruct-2507**（Apache-2.0，dense+GQA，262K 上下文，非思考模式）；本地 GPU 推理 |
| 算力（GRPO） | 已租用并跑通脚本：1×RTX 4090 24GB（23028 MiB） |
| 事件标注来源 | 公开全双工数据集 |
| 时间预算 | 先不定，按周推进 |
| 语音产品范围 | 补入 P7–P9（级联语音 I/O、实时打断工程、产品化门禁） |
| GPU 规格 | 建议 24GB 起步、按需升 48–80GB，待用户决定 |
| Demo 范围 | 先做一个验证型 Demo（P0/P1/P3 裁剪版），2–3 周全职；详见 §11 |
| Demo 版本 | `demo-v0.2` 完成：含共享 Qwen3-4B 表征时机头结果；Demo 预算记录 `reports/demo_budget.md` 已建、金额待填 |
| P4 前置校验（2026-12-31） | 事件窗口覆盖 100%；特征头组内非零奖励方差 0.3%（未达 20% 门禁），采样温度 scale=4 可达 39.6%、均匀策略 99.3%；GRPO 需要探索/更不确定初始策略才有效 |
| 消融/随机子集复测（2026-12-31） | 哈希随机 val 500 episode：完整 partial 共享表征头 macro-F1 0.994 / hold F1 0.984；仅首词 0.981 / 0.948；无 partial 0.807 / 0.475 → 结论复现，但高度依赖 oracle partial text；真实系统需增量 ASR/声学特征（先拿到首词即可恢复大部分） |
| P7 实现路线（2027-01-01 确认） | 先 A：本机无 GPU 的 P7.0 stub 版（浏览器客户端 + stub LLM + faster-whisper base CPU + Silero VAD + 浏览器 TTS）验证链路/时间轴/回放；可行后再开 4090 做真实 4B 与 P7.1/P7.2。**全双工优先**：P7.0 即落地可切换适配器接口（VAD/ASR/LLM/TTS/Transport）与全双工状态机/取消路径（push-to-talk 仅输入模式，duplex 复用同一状态机；speaking 期间采集/ASR 不停止；打断→停播+取消生成+记录 dropped）；AEC 回环检查未过前 duplex 不做打断判定。详见 docs/P7.md §1.1–§1.2 |
| P7 设计（2027-01-01） | 客户端=手机/电脑浏览器 Web App（桌面 Chrome → Android Chrome（adb reverse）→ iPhone Safari（HTTPS/手势））；服务端 Python(FastAPI+WebSocket)+4090；级联 VAD(Silero) / 流式 ASR(faster-whisper small) / TTS(P7.0 浏览器 SpeechSynthesis → P7.1 本地流式 Piper/sherpa-onnx)；统一会话时间轴 timeline.jsonl（帧/VAD/词/事件/决策/TTS/播放位置）+ 对齐核对；AEC 前置（回环检查失败→仅 push-to-talk，不把系统声音当用户打断）；复用 IR/FSM/SFT 头/回放/审计；P7.0 能听 → P7.1 连续+打断+对齐 → P7.2 门禁。详见 docs/P7.md |
| P7.0 实现与冒烟（2027-01-01，本机 CPU） | 无 GPU A 路径落地：`runtime/audio/*`（timeline/adapters/online_ir/session/server）、`web/p7/*`、`tools/{align_audio_timeline,p7_smoke}.py`、`replay/audio_render.py`、`scripts/{setup_p7_env,run_p7_demo,run_p7_smoke}.sh`、3 个音频单测文件；全双工接口/取消路径（ptt/duplex、AEC 门控、bargein→llm_cancel/tts_cancel）、统一时间轴与 log_hash、浏览器 SpeechSynthesis 可取消；冒烟 stub_ptt / duplex_cancel / real（Silero+faster-whisper base，28 词）均通过，单测 107 项全过；**限制**：未做真实桌面 Chrome 人工验收、real VAD/ASR 词尾偏差 296ms（>150ms 设计阈值，P7.1 门禁）、SpeechSynthesis 无精确播放位置、SFT 头中文打断短句仍判 speak。详见 reports/p7_audio_report.md |
| P7.1 自动部分（2027-01-01，本机 CPU） | 无需人工/设备/GPU 的部分完成：Silero 结束边界能量护栏（三样本偏差 20/-40/-44ms，real 40ms）、3 轮连续对话（multi_turn）、中文持续说话让出护栏（`--bargein-min-user-ms=600`，附和不断）、AEC 回环分析/协议/按钮（静音通过、回采失败仿真）、Piper 服务端流式 TTS（`piper-tts==1.2.0` MIT + `piper-phonemize` MIT + `en_US-ljspeech-high` LJSpeech public domain；`tts_piper` 对齐全项通过、playback_position 0ms）、客户端 `ServerPcmPlayer`；7 场景冒烟全过、全仓 120 单测通过；**仍待**：真实桌面 Chrome 麦克风/扬声器、安静房间 AEC 回环、Android/iPhone、真实 4B/P7.2（需 4090）；中文 Piper 声音许可 Unknown 未下载；可选 0.6B LLM 未做。详见 reports/p7_audio_report.md §8 |
| P7.2 准备（2027-01-01，本机 CPU，不改变 P7.1 人工验收计划） | 新增本地 Transformers 流式 LLM 适配器（`--llm qwen3-4b|qwen3-0.6b|transformers`；tiny 模型仅验接口/取消/服务端集成，4B 需 4090）；`tools/p7_latency_report.py` + `scripts/run_p7_latency.sh` 生成 CPU/stub 延迟拆账基线 `reports/p7_latency_cpu_report.md`（8 个 smoke 场景，标明非门禁数字）；`llm_local` 冒烟场景（tiny 通过）；`docs/P7_2_RUNBOOK.md` + `scripts/run_p7_4b_measure.sh` 为 4090 准备（含 N 次 smoke + 延迟汇总；未在 GPU 上验证）；全仓 129 单测通过；P5 LoRA 尚未接入 P7.2 LLM |
| P7 会话审计（2027-01-01，CPU） | 新增 `audit/audio_session.py` + `scripts/run_p7_audit.sh`：校验 P7 时间轴/`log_hash`/在线决策字段/`semantic_state_hash`/回合配对/AEC 配对/policy bargein 门控/cancelled 取消记录；默认审计最新 `smoke-*`（不读人工录音/验收记录）；8 个自动会话通过，人工会话抽检 2 个亦通过；`tests/test_p7_audit.py` 8 项，全仓 137 单测；结果 reports/p7_session_audit.md |
| P7.2 语义离线对照（2027-01-01，4090+Qwen API，离线） | 新增 `tools/run_p7_semantic_eval.py`（`local_vs_cloud`/`local_vs_lora`，20 条合成 prompts；4090 本地生成 + Qwen API 裁判/云端参考）与 `scripts/run_p7_semantic_eval.sh`；服务端启动预加载 LLM（`/health.llm_load_ms`）与 `--llm-adapter` LoRA 支持（tiny LoRA 单测通过）；全仓 144 单测；**需 4090 + DASHSCOPE_API_KEY 实际运行，仅离线方向性对照，不进入在线路径/不作本地门禁**；2027-01-01 实测：local_vs_cloud 本地 2/17/1（胜率 0.105±0.138）、local_vs_lora P5 LoRA 15/1/4（0.938±0.119）；启动预加载 llm_load_ms p50 6706ms + warmup p50 431ms；首轮 TTFT p50 72ms/热 60ms（warmup 复跑通过） |
| P5 正式结论（2027-01-01，4090） | 对话域接入 LLM 语义裁判（qwen3.8-flash）后一致率 0.706（3-gram 代理仅 0.120），冲突率 0.294 → 恢复动态加权并重训；adapter sha256 `e09edc0a…`；LoRA 894 例 / 2 epoch / 448 步 / 868s，ce 0.840、KL 1.511。语义门禁：MMLU 68.7% vs 68.8%（ratio 0.9981，±0.76pp）、GSM8K 95.5% vs 92.0%（ratio 1.0380）→ 通过；held-out 对话偏好（50 条，base vs LoRA，裁判两两比较、A/B 随机化）：LoRA 胜 41 / 负 9 / 平 0，胜率 82.0%±10.6%（95% CI），偏好方向明确。**P5 退出条件（方向性）通过**：语义提升（held-out 偏好 + GSM8K 提升，MMLU 基本持平）+ 时机不回归（未动时机头/IR/规则；P6 门禁 10/10）。限制：裁判与 Qwen 教师同厂（偏差风险）、held-out n=50 单次 greedy、无人工评测 |
| P6 GPU 补测结果（2027-01-01，4090） | P2 v3：TTFT p95 59.4 ms；打断响应回滚 p50 43.9 / p95 45.1 ms（基线 p50 42.3 / p95 46.6 ms，加速比 0.97×）；KV cache p50 40.0 MB / p95 45.8 MB；CUDA 峰值 allocated 8319 MB / reserved 8609 MB；主机 CPU 时机头延迟 p50 0.048 ms / p95 0.062 ms（占 TTFT p95 0.105%）。P6 门禁 **10/10 通过**（审计 20 episode × 3 策略仍全通过）；P6 退出清单中“端到端打断响应（音频）/让步延迟”仍待 P7–P9 |
| P6 本地门禁与审计（2027-01-01，CPU） | 审计链抽检 20 episode × 3 策略（规则/SFT 头/GRPO 头）全部通过（IR 有效、两次重放 log_hash 一致、log_hash 可复算、字段/覆盖 0 错）；门禁 8 通过 / 1 部分（打断响应 p95 未记录，p50 43.0ms）/ 1 待测（KV 内存）；时机头本地延迟 p50≈0.05ms / p95≈0.11ms（占 TTFT p95 的 ≈0.16%，通过）；回滚 SOP 见 docs/ROLLBACK.md；语音端到端/让步延迟/4090 复测待 P7–P9 或 GPU 会话 |
| P5 扩量结果（2027-01-01，4090） | 教师：SCNet `DeepSeek-V4.1-Flash-1017-Event`（deepseek 槽）+ `qwen3.8-max`（qwen 槽）；900 prompt → 894 样本（对话 300/知识 295/数学 299；50 次教师调用重试后仍失败，6 条跳过）。诊断：knowledge 一致率 0.978、math 0.969，加权开启（教师金标准确率 knowledge DS 0.946/Qwen 0.928、math DS 0.948/Qwen 0.970）；dialogue 一致率 0.121、冲突率 0.879 → 仍触发单教师回退。LoRA：893 样本 × 2 epoch = 448 步、858s，ce 0.832、KL 1.532；语义门禁 MMLU 70.0%（ratio 1.0179）、GSM8K 95.5%（ratio 1.0380）通过；adapter sha256 `42a1d084…`（.cache，不入库）。结论：扩量后仍无退化、略升；仍缺 held-out 与对话域语义评判，不声称显著提升 |
| P5 多教师蒸馏 pilot 结果（2027-01-01，4090） | 教师 DeepSeek=deepseek-chat + Qwen=qwen3.8-max（token-plan 兼容端点）；200 条（对话100/知识50/数学50）。诊断：knowledge 一致率 0.918、math 0.980（Gold 准确率 DeepSeek/Qwen：knowledge 0.940/0.918、math 0.980/1.000），加权开启；**dialogue 字符3-gram 一致率仅 0.060、冲突率 0.940 → 按规则切断加权、退回单教师（DeepSeek）**（该代理指标对开放式回复过严）。LoRA r=16/α=32、200 样本、2 epoch、100 步、202s，ce 0.891、KL 1.590（λ=0.1）。语义门禁：MMLU 69.8% vs 68.8%（ratio 1.0148）、GSM8K 94.5% vs 92.0%（ratio 1.0272）→ 通过；时机头/IR/规则未动。adapter sha256 6f974e70…（存 `.cache`，不入库）。结论：pilot 链路成立、无退化；正式结论需扩量 + 改进对话域兼容性度量 |
| P5 多教师蒸馏方案（2026-12-31 决策） | 1A 两教师（DeepSeek 对话/指令域 + Qwen 知识/数学域）；2A 教师全走官方标准 API（DeepSeek / DashScope OpenAI 兼容；不接第三方代理）；3A 只蒸语义 decoder 的 LoRA（r=16、α=32、target 7 模块；基座与时机头冻结）；数据=InteractSpeech train 对话 + MMLU validation 知识 + GSM8K train 数学（不用 test 防污染 P0）；pilot 每域 100 条共 200 条；路由→兼容性诊断→动态加权（冲突降权、冲突率>0.5 切断加权退回单教师）；KL 锚定基座必选；脚本与本地 mock/tiny 冒烟完成，待在 4090 跑出结果 |
| P0 基座通用能力基线（2026-12-31，4090） | Qwen3-4B-Instruct-2507 零样本基线：MMLU 全量 14042 题 68.8%（95% CI ±0.77pp，按学科 macro 70.8%）；GSM8K 200 题 92.0%（95% CI ±3.76pp，max_new=768，截断 6/200，抽数失败 0）；首跑 max_new=256 时 58.5% 且约 6/10 样本截断，提高上限并修正截断计数后重跑作准；语义门禁 0.98× 以 MMLU 为主判据 |
| P4 事件级 GRPO（2026-12-31，CPU） | 已实现特征时机头 GRPO（G=8、采样温度 scale=4、FCDR 显式奖励、KL 锚定 SFT、PPO clip 0.2），通过非零方差 ≥20% 门禁（末 epoch 25.3%）；val macro-F1 0.9949 / hold F1 0.9857，**略低于 SFT 0.9959 / 0.9883**（未达“相对 P3 显著提升”退出条件）→ 默认保留 SFT 头，GRPO 头单独存 `weights_grpo_v0.1.json` 不启用；partial-1word/no-partial 下 SFT 与 GRPO 都退化为规则水平（hold F1 0），GRPO 无额外鲁棒性 |
| P8.0 实时/打断工程自动部分（2027-01-01，CPU） | 断线降级：服务端 `on_transport_lost`（发送失败/断开/空闲超时→`transport_lost`、取消生成、`agent_turn_end cancelled`、`state→listening`、`session_close/session_end.reason`、`log_hash` 可复算、不记 `bargein`、幂等）+ 可选 `--idle-timeout-s`；客户端 5s 心跳/15s 超时、断线停播清队列、重置为继续听、手动重连不自动重试；`--stub-asr-phrases` 支持多轮 stub ASR。模拟用户门禁 `tools/p8_sim_user.py` + `scripts/run_p8_gate.sh`（`sim_latency`/`sim_bargein`/`sim_backchannel`，金标口径 `docs/P8.md` §4.2，在线不写 gold_action）：9 会话全部通过——接话延迟 p95 508.4ms（≤2000）、TTFT p95 123.0ms（≤300）、打断响应（hold→停播上报）p95 6.7ms（≤200）、让出判定延迟 p95 471.7ms（≤900）、抢话率 0/3、误打断率 0/18（stub 时序小幅波动）；单测 +12（全仓 156）。**限制**：stub/模拟客户端瞬时停播结果，非真实设备/4090 真实 4B 门禁；WebRTC/Opus 延后；P7.1 人工验收与 P7.2 正式门禁仍阻塞 |
| P9.0 产品化门禁自动部分（2027-01-01，CPU） | 服务端 `--max-active-sessions`（默认 0；超限 `server_busy`+close 1013、计入 `sessions_rejected`）、会话计数与 `/metrics`（不含转写/音频）、`/health` 兼容扩展；`audit/privacy_check.py` 隐私/安全自动审核（无音频/模型二进制入库、无 `.cache`/时间轴入库、无凭据值、默认仅本机、在线路径无外部云 API；人工验收记录仅信息项）；`docs/ROLLBACK.md` 增 P9 行/触发信号；`scripts/run_p9_gate.sh` + `tools/p9_product_gate.py` 汇总报告（并发 4×2 轮全部完成且隔离、审计/对齐通过、`active_sessions=0`；`--max-active-sessions 1` 下第 2 会话被拒、第 1 个正常完成；监控 6 项通过；隐私 5 项 gate 通过；延迟拆账 stub 基线 TTFT p95 ≈123ms（122–125）、接话延迟 p95 ≈430ms（428–438））；单测 +8（全仓 164）。**语音 MVP 退出判定：阻塞（不宣称通过）**：P7.1 人工/设备验收、P7.2 真实设备正式门禁、真实网络抖动/WebRTC、4090 真实 4B 并发/性能自动门禁（脚本 `scripts/run_p8_p9_gpu_auto.sh` 已备待运行）、公网合规评审仍待（P5 LoRA 服务端 smoke 已于 2027-01-01 通过） |
| 4090 可选补测脚本（2027-01-01，未在 GPU 运行） | 新增 `scripts/run_p7_gpu_extra.sh`：默认 10 会话 `llm_local` Qwen3-4B 扩样本 + 延迟拆账（独立 `reports/p7_extra_*`，不覆盖既有 3 次基线）、存在 `.cache/p5/lora_adapter.pt` 时跑 1 会话 2 轮服务端 `--llm-adapter` 4B+P5 LoRA smoke、生成 `reports/p7_extra_summary.md` 并 push；`docs/P7_2_RUNBOOK.md` §2.1 与 `docs/HANDOFF.md` 云主机指令已补充。仅作可选自动补测，**不替代** P7.1 人工验收与 P7.2 真实设备正式门禁；本机仅语法检查，需用户租 4090 后运行 |
| 4090 可选补测结果（2027-01-01，4090） | 用户租用 4090 运行 `scripts/run_p7_gpu_extra.sh` 并推送（commit `13e6896`，批次 `20270101-234843`，Qwen3-4B-Instruct-2507 cuda/bfloat16）。**A 扩样本 10 会话 × 2 轮全部通过**：启动预加载 `llm_load_ms` p50 6766ms / p95 6892ms + warmup p50 449ms / p95 527ms（均不计 TTFT）；**TTFT p50 70.5 / p95 75.0ms（n=20；首轮 72/75.5，热 62/70）**；首音频 p50 652.5 / p95 660.3ms；回合时长 p50 367 / p95 375.3ms。**B 服务端 `--llm-adapter` 4B+P5 LoRA smoke 通过**（adapter sha256 `e09edc0a48b5…`，2 轮、14 token、8/8 检查、load 7099.3ms + warmup 509.6ms）→ 补上“server `--llm-adapter` 路径仅 tiny 验证”的缺口（仅证明加载/流式/回合协议；语义质量另评）。修复摘要模板 `%d` 未渲染并回填“10 份 smoke 报告（10/10 通过）”。报告 `reports/p7_extra_summary.md`、`p7_extra_smoke_llm_4b_1..10.*`、`p7_extra_latency_4b_*`、`p7_extra_smoke_llm_4b_lora.*`、`p7_audio_report.md` §15。**仍不替代 P7.1 人工/设备验收与 P7.2 真实设备正式门禁**；10 会话仅扩样本初值，语义质量与真实设备行为未测；4090 时长/费用待用户记入 `reports/demo_budget.md` |
| 非人工验收自动补测准备（2027-01-02，本地） | `tools/p8_sim_user.py` 与 `tools/p9_product_gate.py` 新增 `--llm transformers`（`--llm-model/--llm-device/--llm-dtype/--llm-adapter/--llm-max-new-tokens`）真实 4B 参数化：P8 长提示触发（“请详细介绍一下杭州，至少说十句话。”）+ 长回复以覆盖持续说话/附和窗口；P9 并发/超限/监控 + GPU 显存采样（nvidia-smi，若有）；报告标题/限制自动标注“真实本地 LLM + stub VAD/ASR，自动非正式门禁”。新增 `scripts/run_p8_p9_gpu_auto.sh`（4090 一键：4B P8 模拟用户门禁 + 4B P9 并发/超限/监控 + push，产物 `reports/{p8,p9}_gate_4b_*`）；`docs/P7_2_RUNBOOK.md` §2.2、`docs/HANDOFF.md` 云主机指令、README、docs/P8.md §4.1.1、docs/P9.md 已更新。P9 阻塞项/文档过时表述（P5 LoRA 服务端 smoke）已改为“2027-01-01 已通过”。本机仅 stub 回归 + 单测（新增参数化用例）+ 语法检查，**未在 4090 运行**；仍不替代真实设备人工验收与 P7.2 正式门禁 |
| 浏览器伪媒体自动端到端（2027-01-02，本地 headless Chromium） | 新增 `tools/p7_browser_e2e.py` + `scripts/run_p7_browser_e2e.sh` + `tests/test_p7_browser_e2e.py`（Playwright 1.66.1 + Chromium 161.0.8219.4 装在 `.cache`，不入库）：合成 440Hz 伪麦克风 + headless Chromium 跑 3 场景全过（约 24s）——`browser_ptt`（getUserMedia/AudioWorklet/WS/stub VAD/ASR/LLM → 转写/回复/回合完成，且服务端 `--idle-timeout-s 7` 下静默 9s 仍连接，验证心跳保活）、`browser_aec_duplex`（duplex 点击“AEC 回环检查” → aec_probe_start/aec_result 记录与 UI 更新；伪音频下通过与否不代表真实声学 AEC）、`browser_disconnect`（终止服务端 → 提示“连接已断开…不会自动重试”、清播放队列、保持未连接 2.5s 无自动重连）；每场景时间轴/审计/对齐通过；报告 `reports/p7_browser_e2e_report.md` / `.json`、`p7_audio_report.md` §16；全仓 173 单测（1 skipped）通过。**仍是伪媒体自动验证，不替代真实麦克风/扬声器/AEC/手机人工验收与 P7.2 正式门禁**；未改动 `docs/P7_1_MANUAL_ACCEPTANCE.md` 与用户本地记录 |
| 真实 4B P8/P9 自动门禁结果（2027-01-02，4090） | 用户租 4090 运行 `scripts/run_p8_p9_gpu_auto.sh` 并推送（commit `5e9c87f`；Qwen3-4B cuda/bfloat16 + stub VAD/ASR + 浏览器 TTS 协议、模拟客户端瞬时停播）。**P8 模拟用户门禁 3/3 场景通过**（r=3、sim_latency 2 轮）：接话延迟 p95 505.5ms（≤2000，n=6）；TTFT p95 69.8ms（≤300，n=6；热态 p50 58.0/p95 60.7）；打断响应（hold→停播上报）p95 6.0ms（≤200，n=3）；让出判定延迟 p95 555.9ms（≤900，n=3）；抢话率 0/3、误打断率 0/18；时间轴/审计/对齐通过。**P9 并发/超限/监控门禁自动部分通过**：4 并发会话 × 2 轮全部完成且隔离、`active_sessions=0`、`started=closed=4`、`transport_lost=0`；超限保护（`--max-active-sessions 1`）通过；监控/隐私通过；并发下 TTFT p50 241.5 / p95 277.1ms（n=8）、首音频 p50 993.5 / p95 1081.8ms、回合时长 p50 4847.5ms；`nvidia-smi` 显存 `with_llm` 8338/24564MiB（无模型 2MiB）。报告 `reports/p8_gate_4b_report.md`/`.json`、`reports/p9_gate_4b_report.md`/`.json`、`p7_audio_report.md` §17；修正生成报告残留“stub LLM”措辞与 P9 阻塞项。**仍不替代 P7.1 人工/设备验收与 P7.2 真实设备正式门禁**；语音 MVP 退出仍阻塞；4090 时长/费用待用户记 `reports/demo_budget.md` |
| P7 SileroVAD PTT 时间基准修复（2027-01-02，本地） | 手动 Case C 会话 `p7-20270102-142647-051bd0` 暴露 `vad_asr_end` n=5 最大偏差 11963ms：PTT 松开 12.2s 后重新按下，`SileroVAD` 的 `event_t_ms` 仍按累计音频流时间（≈11.5s），ASR 词时间戳按会话时钟（≈23.5s）。修复：`SileroVAD.flush()`（`on_audio_end`/`ptt_up` 调用）重置采样流时钟与尾帧缓冲，新按下按会话时间重新锚定；连续流内保持采样时钟（抗调度抖动）。追加修复：新会话 `p7-20270102-143341-4198df`（968ms）定位为首帧懒加载 `SileroVAD`（`import torch`≈1.06s）阻塞事件循环致帧时间戳压缩；新增 `warmup_silero_vad()` 启动预热并在 `make_session`（`session_ready` 前）为每会话预加载独立 Silero 模型。未改 150ms 阈值/对齐口径。新增 `TestSileroVADClock` 2 项；`--scenario real` 首帧间隔恢复 40ms、`vad_asr_end` 40ms 通过。用户复测 `p7-20270102-143733-f19efe` 对齐通过（100ms）。后续两次失败会话（`143952-90ffad` 221/152ms、`144120-2dba24` 201/208ms）方向一致为 VAD 结束晚于 ASR 词尾 150–220ms；加 `--save-audio`/`P7_SAVE_AUDIO=1` 调试录音与 `tools/diagnose_vad_asr.py`。带录音复测 `145104-c2952e` 通过（135ms），录音诊断确认 Whisper base 末词 end 偏早 ~125–165ms（VAD 尾部有语音能量支撑；small/beam/condition 无改善；全局提高 energy_floor 会损伤样本，不安全）。再两次带录音失败 `150436-299e08`（164/156ms）与 `150644-8be5c5`（156/142ms）证明同一偏差；修复：新增 `refine_last_word_end()`（20ms 帧 RMS 能量尾校正末词 end，只延伸不缩短、最多 300ms、噪声自适应；时间轴记 `raw_last_word_end_ms`/`energy_refined`）。离线回放偏差 164/156→16/4ms、156/142→4/0ms、135→4ms；`--scenario real` 0ms；**阈值/对齐口径未改**（独立性下降已如实记录）。新增 3 项单测，全仓 180 项（1 skipped）通过。记录 `reports/p7_audio_report.md` §18。旧会话时间轴不追溯，需重启服务后用新会话复测 |
| Case D 真实组件修复（2027-01-02，本地） | 手动 Case D 会话 `p7-20270102-153459-f7ef62`（duplex+silero+faster-whisper）出现大量非用户话语识别与自说自话；AEC 检查有效（corr 0.0341/ratio 0.0036/passed）、D2 可沿用。诊断：① 13 次 `speech_start` 能量仅 0.0005–0.0036（近静音）但 Silero 概率 0.5–0.75 → 起点未要求能量门槛 → 静音送 ASR 幻听并循环触发回合；② 双工连续流帧到达/采样时钟漂移最大 -2901ms，`user_speech_start_ms` 用采样时钟 `event_t` 与墙钟 tick 混用 → 代理开口后 ~90ms 误触 `sustained_user_speech` bargein；③ ASR 帧时间与 VAD 不同源。修复：`SileroVAD` 起点/持续统一要求 `prob≥threshold 且 energy≥energy_floor`；会话维护与 VAD 同源音频采样时钟、`user_speech_start_ms` 漂移补偿到墙钟；送 ASR 的帧时间改用同一音频采样时钟；CPU 演示默认 `--asr-partial-ms` 600→1500ms。新增低能量不触发 speech_start 单测；全仓 181 项（1 skipped）通过；`--scenario real` 全项通过。记录 `reports/p7_audio_report.md` §19。D3/D4 需重启服务端后用新会话复测 |
| Case D 第二次会话修复（2027-01-02，本地） | 会话 `p7-20270102-154754-612c8b`（用户记录已更新）：`decision_audio_lag` n=11 最大 381ms（双工突发帧饿死 ticker）；**修复** 收包循环每帧 `asyncio.sleep(0)` + 默认 tick 120→100ms。D3：4 次 policy bargein 决策均有 `fallback_reason=sustained_user_speech`（8353/18204/53770/62653），其中 53770/62653 是“嗯嗯嗯”~512ms/“好的”~448ms 短附和因墙钟漂移（音频 167.6s vs 墙钟 162.4s）被误断；**修复** VAD 接口加 `audio_t_ms`，Stub/Silero 统一用音频采样时钟生成 event_t，`user_speech_ms` 改用音频采样时长（持续非附和 ≥600ms 音频才让出）。D3 缺 `llm_cancel`：仅 1/4 有（其余 LLM 已 `llm_done`，仅 TTS 被取消），属正常；**修复** `_cancel_agent` 增写 `tts_cancel` 时间轴记录与 `llm_in_progress` 字段。D4“停下等下一句”为正常轮次等待。`vad_asr_end` 52ms 通过、AEC passed 仍有效。新增墙钟漂移护栏单测 + `tts_cancel` 断言；全仓 182 项（1 skipped）通过；真实冒烟/P8/P9 stub/浏览器 E2E 回归通过。记录 `reports/p7_audio_report.md` §19。需重启服务端重测 D3/D4/D5 |

| Case D 第三次会话修复（2027-01-02，本地） | 会话 `p7-20270102-160817-f45073`（duplex+silero+faster-whisper+浏览器 TTS，AEC `passed=true`/corr 0.017/lag 207.2/ratio 0.0025）：`playback_order` 通过、审计通过（5 回合/1 bargein/0 error）；`vad_asr_end` n=8 最大 160ms（唯一超标对“你的功能是什麼?” 32663 vs 32823，末词后 20ms 帧 RMS 0.0141 挡住能量延伸）、`decision_audio_lag` n=5 最大 632ms（决策在等 ASR partial 文本，但 `_last_audio_event` 未在 partial 更新、归因到 speech_end 34102）；D4 发现回复慢一拍（t3 回上一句“好的”，t4 才回答“你的功能是什么?”，因 ASR 未 committed 时 partial 触发 speak 取旧 `last_user_text`）。修复：① 新增 `_utterance_pending_commit`，当前话语 committed 前 `requires_response=false`（等 committed 再回复）；② partial 到达更新 `_last_audio_event`（修复决策归因；配合门控，speak 落在 commit 35318 后 tick 35345，lag 27ms）；③ `refine_last_word_end(..., max_gap_ms=40)` 允许跨 ≤40ms 低能量帧（按录音离线模拟 8 对≤48ms，该对→32799 偏差 24ms）。**150ms 阈值/对齐口径未改**；D3 本会话 t=13726 正确触发 `sustained_user_speech` hold（含 `tts_cancel`/`agent_turn_end=cancelled`，`llm_in_progress=false` 故无 `llm_cancel` 属预期），短附和未打断。新增 `TestUtteranceCommitGate` 与 gap-bridge 单测；全仓 184 项（1 skipped）通过；真实冒烟/P8/P9 stub/浏览器 E2E 回归通过。记录 `reports/p7_audio_report.md` §20；需重启服务端重测 D3/D4/D5 |

| Case D 第四次会话验证与附和修复（2027-01-02，本地） | 会话 `p7-20270102-161649-697313`（duplex+silero+faster-whisper+浏览器 TTS，AEC `passed=true`/corr 0.0176/lag 83.6/ratio 0.0038）：**对齐通过**（`vad_asr_end` n=8 最大 28ms、`decision_audio_lag` n=7 最大 101ms、`playback_order` 18/18、`playback_position` 不适用）、审计 0 error；**D4 修复生效**（7 回合用户文本均等于当前 committed，慢一拍消除）；D3 持续非附和 t=13171（`speech_ms=640`）正常让出，两次 bargein `llm_in_progress=false` 无 `llm_cancel` 属预期。新发现并修复：附和“嗯嗯嗯”（有声 448ms）被误让出并触发回复——① `is_backchannel_text` 支持重复/拼接附和（token ≤4 全为附和词，或去标点后由附和词完整拼成且 ≤8 字）；② 护栏只用当前话语 `user_partial_text`，不再回退上一句 `last_user_text`；③ VAD 适配器增 `last_voiced_audio_ms()`，会话 `user_speech_ms` 改用有声时长（448ms 有声 + 152ms 尾静默不再算成 600ms）。新增 3 项单测；全仓 187 项（1 skipped）通过；真实冒烟/P8/P9 stub/浏览器 E2E 回归通过。记录 `reports/p7_audio_report.md` §21；需重启服务端后用新会话复测 D3 附和项 |

| Case D 附和复测通过（2027-01-02，本地） | 会话 `p7-20270102-162513-e4b76b`（duplex+silero+faster-whisper+浏览器 TTS，AEC `passed=true`/corr 0.0113/lag 69.6/ratio 0.0102）：**对齐通过**（`vad_asr_end` n=5 最大 20ms、`decision_audio_lag` n=2 最大 69ms、`playback_order` 6/6、`playback_position` 不适用）、审计 0 error（2 回合/1 bargein）；D3 持续非附和 t=18096（`speech_ms=640`、`sustained_user_speech`）正常让出（含 `tts_cancel`、`agent_turn_end=cancelled`，`llm_in_progress=false` 无 `llm_cancel` 属预期）；附和“嗯嗯”（26560）与两次“好的”（36727/37892）**未打断、未触发新回复**（`speak_without_requires_response`），上一轮修复生效；D4 两个回合回复均对应当前 committed 文本。与 `p7-20270102-161649-697313`（7 回合、对齐 28ms/101ms、AEC 通过）合计覆盖 Case D 各项。记录 `reports/p7_audio_report.md` §22；最终勾选以用户本地记录为准 |

| Case E 服务端 Piper TTS 修复（2027-01-02，本地） | 会话 `p7-20270102-162831-4d079a`（ptt+stub VAD/ASR+`tts_mode=piper`，702 条记录）：用户 align `playback_position` 未通过（n=2 最大 2095ms）。定位：t1 完整播放 3820ms vs chunk 3819.8ms（0.2ms 正常）；t2 是客户端“停止播放/打断”回合（stopped 1574ms、`agent_turn_end=stopped`、`client_stop`），旧对齐只跳过 bargein/tts_cancel 回合而误计入整段比对。语音质量差：`ServerPcmPlayer` 逐 40ms 块等 `onended` 再 `now+20ms` 排下一块 → 每块 ~20ms 空隙（96 块≈1.9s）断续；且 `_emit_sentence` 在 LLM 循环内 await Piper 整句合成阻塞后续 token → 句间 ~2.3s 停顿。修复：① 对齐跳过 stopped/cancelled 回合（阈值 100ms 未改；全部被打断记“不适用”）；② playback.js 无缝排程（nextStartTime 累加）；③ 服务端 TTS 句子队列 + `_tts_worker`（LLM 不阻塞、chunks 有序、`llm_done` 仍在最后一块后）。新增对齐 2 项、Node 播放器测试与 TTS 解耦测试；全仓 191 项（1 skipped）通过；`tts_piper` 冒烟（align --strict 通过、playback_position 0ms）、真实冒烟、P8/P9 stub、浏览器 E2E 通过。记录 `reports/p7_audio_report.md` §23；旧会话重跑 align 已通过，音质需重启后人工复听 |

| Case E 复测通过（2027-01-02，本地） | 会话 `p7-20270102-163910-e7e385`（ptt+stub VAD/ASR+`tts_mode=piper`，含 `P7_LLM_CHUNK_DELAY_MS=0 P7_LLM_CHUNK_CHARS=64`）：**align `--strict` 通过**（`vad_asr_end` n=3 最大 0ms、`decision_audio_lag` n=3 最大 0ms、`playback_order` 6/6、`playback_position` n=2 最大 0ms）、审计 0 error（3 回合）。无缝排程验证：t1 音频 3645.6ms、播放 started→ended 3876ms（修复前 3819.8ms 历时 8146ms），t3 3668.8ms/3993ms；`ended position_ms` 3646/3669（偏差 0.4/0.2ms）；t2 客户端停止回合（position 1652ms、stopped、client_stop）按口径跳过。解耦验证：t1 两句 `tts_text` 1870/1871ms 连续发出、`llm_done` 在最后 chunk 后（4086ms）。**用户确认 Case E 通过**；记录 `reports/p7_audio_report.md` §24；下一项 Case F（Android Chrome + `adb reverse`） |

| Case F Android/HarmonyOS Chrome 通过（2027-01-02，真机） | 会话 `p7-20270102-165633-3ac309`：设备 HUAWEI MatePad 11.5''S、HarmonyOS 4.2.0.166 / Android 12、Chrome 109.0.5414.118（UA `X11; Linux x86_64 … Chrome/109.0.0.0`）；`adb` 正常（`adb reverse tcp:8000 tcp:8000` + 手机 `http://localhost:8000/`），服务端默认 ptt + stub VAD/ASR + 浏览器 TTS。**align 通过（含不适用项）**：`vad_asr_end` n=3 最大 0ms、`decision_audio_lag` n=3 最大 7ms、`playback_order` 12/12、`playback_position` 不适用；审计 3 回合、0 bargein、0 error；log_hash `407ce2070f41ec1093e77939807c3a97680419f9cbb05e5d2c55785e46f318f1`（1058 条记录）。3 轮 PTT 全链路完成（3/3 `agent_turn_end=completed`）、无串话/重复；用户确认 PTT 正常。duplex/AEC 可选未做；`adb reverse --remove tcp:8000` 清理待用户确认。记录 `reports/p7_audio_report.md` §25；下一项 Case G（iPhone HTTPS + mkcert） |

| P7.1 人工验收收尾（2027-01-02，真机） | Case B–F 通过：C `151802-2ed4f2`（真实 Silero+faster-whisper base PTT，align `vad_asr_end` 12ms）；D `161649-697313`（duplex 7 回合、AEC passed corr 0.0176、align 28ms/101ms/18-18）与 `162513-e4b76b`（附和“嗯嗯/好的”未打断未回复、持续非附和非语音 normal 让出、align 20ms/69ms/6-6）；E `163910-e7e385`（Piper 服务端 TTS，align `--strict` 通过、`playback_position` 0ms）；F `165633-3ac309`（Android/HarmonyOS Chrome PTT 3 轮，align 通过含不适用项）。**iPhone Case G 由用户决定跳过（未测、不计通过）**；记录以用户本地 `reports/p7_1_manual_acceptance.md` 为准；详见 `reports/p7_audio_report.md` §18–§25 |
| P7.2 真实设备证据汇总（2027-01-02，本地） | 新增 `reports/p7_2_real_device_evidence.md` + `_metrics.json`/`_sessions.json`（由 `tools/p7_latency_report.py`/`align_audio_timeline.py` 对 5 个真机会话汇总；LLM 均为 stub、仅 C/D 为真实 VAD/ASR，**非正式门禁**）：align 全通过；AEC 2 次通过；Piper `playback_position` 0ms；duplex 打断 VAD 检测→hold p50 401ms/p95 412.7ms（n=3）、hold→stopped 上报 5–6ms；**真实设备墙钟：VAD 说完检测→首音频 n=17 p50 1844ms/p95 3074ms（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默）高于 P7 暂定 1.5–2.0s**；agent_turn_start→首音频 p50 990ms/p95 1992.6ms；event_t 口径 2588/4254ms 受音频时钟漂移影响、不作墙钟结论（墙钟原始数据 `reports/p7_2_real_device_evidence_wall_metrics.json`）。P7.2 正式门禁仍需 4090 4B+真实 VAD/ASR+真机+更多样本与真实网络环境 |
| 诊断工具 AEC 探测帧偏移修复（2027-01-02，本地） | `tools/diagnose_vad_asr.py` 新增 `_map_streams`：AEC 回环探测帧写入 audio.wav 但不喂 VAD/ASR，只推进字节偏移、不计入语音流（原实现把探测帧算入流导致 chunk/末尾位置整体偏移、出现上万 ms 假偏差）；流数据改为只拼接本流帧。新增 `tests/test_diagnose_vad_asr.py` 2 项；全仓 193 项（1 skipped）通过。记录 `reports/p7_audio_report.md` §26 |

| PTT ASR 收尾抑制 partial + 证据时钟口径修正（2027-01-02，本地） | 问题：PTT 释放时排队 partial 转写在 committed 之前（真实录音 `150644-8be5c5` 释放后仍跑两次 partial，committed 延后）；修复：`_asr_pending_flushes` + `asr.push(..., suppress_partial=True)`，VAD speech_end/on_audio_end 入队 flush 后排队帧只缓冲不 partial（StubASR/FasterWhisperASR；默认 False 不影响正常 partial）。离线实时回放（partial=600）：收尾 3578→661ms（跳过 30 次排队 partial）；无积压场景无变化；默认 partial=1500 下收益约 0–100ms（尾部延迟优化）。新增 2 项单测；全仓 195 项（1 skipped）通过。另：`p7_latency_report.py` 增加“event_t 音频时钟≠墙钟”警告；真实设备首音频结论改用墙钟（`reports/p7_2_real_device_evidence_wall_metrics.json`）：VAD 说完检测→首音频 n=17 p50 1844/p95 3074ms（PTT 释放→首音频 p50 1170/p95 3202；duplex p50 2268/p95 2787 + 约 300ms），仍高于 P7 暂定 1.5–2.0s。报告 §27 |

| 服务端 Piper TTS 会话预加载（2027-01-02，本地） | 问题：Piper 模型在首轮首次合成时懒加载（约 1.2–1.5s），抬高首轮首音频延迟；修复：`runtime/audio/server.py` 新增 `preload_tts_adapter()`，`make_session` 在 `session_ready` 前 `_load()`（失败不阻断）。验证：新增 1 项单测；全仓 196 项（1 skipped）通过；`tts_piper` 冒烟 `first_tts_chunk_ms` 2401→720ms（同场景改动前后）、`tts_total_ms` 3341→1625ms，对齐/播放全部通过。报告 §28 |

| 延迟工具墙钟首音频指标（2027-01-02，本地） | `tools/p7_latency_report.py` 新增墙钟口径指标 `speech_end_detect_to_first_audio_ms`（VAD detect_t→首 playback started）与 `ptt_release_to_first_audio_ms`（PTT audio_end 释放→首音频），并补充 event_t 音频时钟≠墙钟警告；更新测试断言；`reports/p7_2_real_device_evidence_metrics.json` 重新生成（墙钟 p50 1844/p95 3074ms；PTT 释放 p50 1170/p95 3202ms；duplex 检测 p50 2268/p95 2787ms）；以后 4090+真机门禁直接出正确口径数字 |
| P9 会话清理工具与合规自评清单（2027-01-02，本地） | 新增 `tools/p7_cleanup_sessions.py`（默认 dry-run；只处理 `.cache/p7/sessions` 直接子目录；拒绝 `..`/路径分隔符/符号链接；`--apply` 必须搭配 `--older-than-days` 或 `--session`）+ `tests/test_p7_cleanup.py` 4 项；本地现状 221 会话/46.8MB，`--older-than-days 14` dry-run 0 个（未删除任何文件）。新增 `docs/P9_COMPLIANCE_CHECKLIST.md`（公网部署/隐私合规自评：数据清单/采集同意/传输鉴权/保留清理/许可复核/8 项待人工评审问题；**待评审，不宣称通过**）；P9/P8/README 状态同步（P8 WebRTC/Opus 仍延后，前置条件改为取得真实网络抖动/丢包样本；P7.1 B–F 已通过、G 跳过）；全仓 200 项（1 skipped）通过，privacy_check 六项通过 |

| P8 本地网络抖动注入探测（2027-01-02，本地模拟，非真实网络） | 新增 `tools/p8_jitter_proxy.py`（双向延迟代理：固定延迟+随机抖动+周期突发停顿，独立 reader/sender 按到达时间排程、保序、关闭前排空）+ `tools/p8_sim_user.py --net-*` + `scripts/run_p8_network_probe.sh` + `tests/test_p8_jitter_proxy.py` 4 项；报告 `reports/p8_network_probe_report.md`、`p8_baseline_2x2_report.md`、`p8_network_probe_harsh_report.md`。结果：基线 2×2 全过（接话 p95 496ms、打断响应 2.9ms、让出 454ms）；50ms 单向+0–30ms 抖动+250ms/2s 停顿全过（671/151/523ms）；120ms+0–80ms+600ms/3s 仅打断响应 332ms>200ms 未通过（其余通过）。WS/TCP 不丢消息；客户端为模拟用户/stub；**非真实网络、不替代正式门禁、不改阈值**。

| 浏览器服务端 PCM 抖动端到端探测（2027-01-02，headless Chromium+本地注入） | `web/p7/app.js` 增加 `window.P7_WS_URL` 测试注入点（默认同源 /ws）；`tools/p7_browser_e2e.py` 新增 `browser_pcm_playback` 场景（服务端 Piper PCM + ServerPcmPlayer WebAudio）与 `--net-*`（拉起 `p8_jitter_proxy.py`；点“结束会话”等待 `session_end`；代理一端结束后 2s 排空修复 `transport_lost` 竞态）；新增 `scripts/run_p7_browser_pcm_probe.sh` 与 1 项单测。结果（每会话 1 轮，n=3）：基线 gap 539.2/469.2/520.6ms；注入 50ms+0–30ms+250ms/2s gap 450.9/433.1/425.2ms；全通过、`playback_position` 通过、无 transport_lost。非真实网络/扬声器听感，不替代 P7.1/P7.2 正式门禁；报告 `reports/p7_browser_pcm_{baseline,jitter}_report.md`、`p7_browser_e2e_report.md`（4 场景全过） |

| 浏览器断网/手动重连与全量注入 E2E（2027-01-02，headless Chromium+本地代理） | `p8_jitter_proxy.py` 增 `--cut-after-ms N`（默认只切第一个连接；模拟网络中断）；`p7_browser_e2e.py` 增 `browser_network_drop`（代理断链→降级提示/清播放队列/不自动重试/保持未连接→手动重连获得新 session_id→1 轮 PTT 完成→正常 session_end；首会话 transport_lost、恢复会话无 transport_lost）；新增 2 项单测。全量浏览器 E2E 5 场景：基线 5/5 通过（44.6s）、注入 50ms+0–30ms+250ms/2s 下 5/5 通过（50.3s）；报告 `reports/p7_browser_e2e_report.md`、`p7_browser_e2e_jitter_report.md`、`p7_browser_network_drop_report.md`。仍为伪媒体/本地模拟，不替代 P7.1/P7.2 正式门禁 |

| P7.2 4090+真机执行清单与证据回收工具（2027-01-02，本地） | 新增 `docs/P7_2_DEVICE_GATE.md`（4090 启动 4B+真实 VAD/ASR+Piper/浏览器 TTS、Windows SSH 隧道、真机 PTT/duplex AEC/打断/附和/按钮、更多样本、结果回传与判定口径）；新增 `tools/p7_2_device_evidence.py`（会话组件/UA/AEC/align 非strict+strict/审计/墙钟延迟摘要；`--session` 多次、`--metrics`/`--report`）+ `tests/test_p7_2_device_evidence.py`；`docs/P7_2_RUNBOOK.md` 增 §7 移动/远程链路流量估算（上行 32KB/s、服务端 TTS 下行 32KB/s、决策 JSON 常驻约 3.1KB/s≈11MB/h；PTT 一轮 ~0.12MB(浏览器TTS)/~0.24MB(Piper)；duplex 10min ~21/30.7MB；最坏 1h 全双工+Piper ~241MB）。用户已租到 4090，待执行 |
| 4B 模型下载超时事故与修复（2027-01-02） | 4090 上 `download_model.sh` 被单步默认 1800s 超时中止，当时模型已下 7.35/8.06GB（约 91%），非下载失败。修复：门禁脚本 `P7_GATE_SETUP_TIMEOUT_S` 默认改 **7200s（2h）** 并支持 `0=不限时`；超时提示与文档说明分片保留在 `<MODEL>/.cache/huggingface/download/`（`.incomplete`）、重跑按 `Range` 断点续传；`download_model.sh` 打印续传提示并新增 `--check` 完整性模式（config.json+权重分片+无 `.incomplete`，防“config.json 已在但权重只到 91%”误判；门禁脚本改用它，HF 轮子列表去重）；测试断言默认 7200s、`-gt 0` 分支、续传提示与 `--check` 四种情况。经验：对 8GB 级模型下载不要用短超时硬杀，重跑会续传 |
| 新镜像缺 numpy 导致 Silero 校验失败修复（2027-01-02） | 4090 新镜像 `check` 在 `[silero]` 报 `No module named 'numpy'`：`setup_gpu_env.sh` 依赖缺失/被跳过 + `setup_p7_env.sh` 语音依赖 `--no-deps` 不补依赖。修复：`setup_p7_env.sh` 显式检查并安装 `numpy/pyyaml/tqdm/tokenizers/huggingface_hub/safetensors/packaging/requests`（minimal/full 均执行），语音列表加 `numpy`；`setup_gpu_env.sh` 新增独立 ensure 块：系统自带 CUDA torch 而跳过安装时也会装 `transformers/accelerate`（`--no-deps` 避免重装 torch，再显式补纯 Python 依赖）；门禁 `check` 预检 `numpy/transformers/silero_vad/faster_whisper`，缺失直接报错。测试补 setup_p7_env 基础依赖、setup_gpu_env ensure、门禁预检模块断言 |
| tokenizers 1.0.1 与 transformers 冲突修复（2027-01-02） | 上一修复中无约束安装 tokenizers 拉到 1.0.1，导致 `transformers` ImportError（要求 `>=0.23.1,<0.24.0`）。修复：`setup_p7_env.sh` 基础依赖不再装 tokenizers（改由 transformers 依赖解析），新增“transformers 可导入检查→失败且有 torch 时清理旧 tokenizers 并重装 transformers”；`setup_gpu_env.sh` ensure 块改为装 `transformers`（正常依赖解析）+ `accelerate --no-deps` + `psutil`，装前清理不兼容 tokenizers；文档补充 tokenizers 约束说明；测试断言无约束 tokenizers 消失、清理/重装逻辑存在。教训：不要用无约束显式清单补 transformers 生态依赖 |
| 模型完整性误报修复（2027-01-02） | 门禁报“缺少或不完整的 4B 模型”但模型看似已下完：旧检查把残留 `.incomplete` 判失败（HF 中断重下可能留下旧残片）。修复：`download_model.sh --check` 改为检查 config + index 引用分片齐全非空 + 分片总大小 ≥ index `total_size` + tokenizer 文件；`.incomplete` 只告警；失败打印具体缺失项；下载成功后再校验；门禁错误消息提示 `--check`。核对模型布局为 3 分片 3.96+3.99+0.0996GB+index+tokenizer。测试覆盖新语义 |
| 模型完整性判据修正：`total_size` 不是文件大小（2027-01-02） | 用户 `--check` 报 `权重未下完: 8044982000 / 8045591552`。核实：官方 index `metadata.total_size`=8,045,591,552，但 3 个分片文件实际大小之和=8,044,982,000，与用户磁盘一致 → 模型完整；`total_size` 不能当文件字节数（差 609,552 字节）。修复：移除 total_size 比较，改为逐分片解析 safetensors 头（8 字节头长 + JSON `data_offsets`），核对文件大小 ≥ 8+头长+最大偏移，能发现截断/损坏（单文件模式同样校验）；缺失/截断打印具体文件与字节数。测试用人工构造合法/截断 safetensors 夹具覆盖。教训：离线完整性校验用文件自身格式（safetensors 头）而不是仓库聚合元数据 |
| 新镜像无 curl / Piper 不可用（2027-01-02） | 4090 新镜像 `check` 通过；非阻断警告：`piper-phonemize==1.1.0` 无镜像 Python 版本 wheel（该包仅部分 cp 版本，cp310 有、3.12+ 无）；镜像无 `curl` 导致样本/Piper 声音下载失败。修复：`setup_p7_env.sh` 新增 `fetch_url()`（有 curl 用 curl、无则 python urllib 回退）并改用 `$HF_ENDPOINT`；Piper 警告明确 Python 版本 wheel 原因；门禁 `P7_TTS=piper` 预检 `import piper` 提前报错。默认 `P7_TTS=browser` 主流程不受影响；测试补断言 |
| 云平台隧道访问 `127.0.0.1:8000` 超时修复（2027-01-02） | 4090 `ptt` 服务 `ss` 显示 `127.0.0.1:8000 LISTEN`，本机经云平台远程隧道 curl 5s 超时 0 字节：门禁默认只绑 127.0.0.1，平台隧道代理从实例外部连。修复：门禁新增 `P7_GATE_BIND_HOST`（默认 127.0.0.1，可选 0.0.0.0，校验非法值）并传入 `P7_HOST`，访问提示随绑定地址变化（0.0.0.0 提示在平台隧道填远端端口并警告无鉴权、测完关闭）；文档说明优先平台 SSH `ssh -N -L 8000:127.0.0.1:8000 -p …`，或临时 `P7_GATE_BIND_HOST=0.0.0.0` 重跑；测试补断言 |
| 4090 真机 PTT 首会话证据（2027-01-02，阶段 A） | 会话 `p7-20270102-213339-bddb24` log_hash=`03d66aeb…e71b1`；ptt 4 回合；4B cuda + Silero + faster-whisper small + browser TTS。align 非 strict 通过（vad_asr_end max 16ms、decision_audio_lag max tick 0ms、playback_order 6/6、timeline ok；playback_position 不适用→strict 未通过属口径）；审计通过。TTFT p50 69.0/p95 86.1ms（≤300 过）；首音频墙钟 speech_end_detect→首音频 p50 2491.0/p95 3327.9ms，PTT 释放→首音频 p50 1983.0/p95 3207.9ms，**超 P7 暂定 1.5–2.0s**；瓶颈 ASR 收尾 p50 1575.0/p95 2584.2ms（LLM/TTS 非瓶颈）；event 口径 2751.0/3609.1 仅诊断。仅 1 会话 4 回合，duplex/AEC/打断/附和/停止按钮未测，Piper 未测（wheel）；原始 metrics/report 待推送。**P7.2 仍阻塞不宣称通过** |
| P9 合规评审跳过（2027-01-02，用户决定） | 用户决定：本项目按**实验用项目**推进，跳过 P9 公网/隐私合规人工评审；不宣称合规通过、不用于公网/生产部署；自评清单 `docs/P9_COMPLIANCE_CHECKLIST.md` 保留为将来公网部署前的评审清单（状态已标注“已跳过评审（用户决定）”）。P9/P7.2 剩余阻塞：P7.2 正式门禁（4090 4B+真机+更多样本）、真实网络样本/WebRTC/Opus。README/HANDOFF/P9 同步 |

| 新 GPU 镜像一键准备/启动 P7.2 真机门禁（2027-01-02，本地） | 新增 `scripts/run_p7_2_device_gate_gpu.sh`（`[check|ptt|duplex]`，默认 ptt）：`git pull`（可 `P7_GATE_PULL=0`）→ `scripts/setup_gpu_env.sh`（可 `P7_GATE_SKIP_GPU_ENV=1`）→ `P7_DEPS=full P7_ASR_MODEL=small scripts/setup_p7_env.sh` → 缺失时 `scripts/download_model.sh` 下载 4B（`P7_AUTO_DOWNLOAD=0` 可关闭）→ 检查 `nvidia-smi`/torch CUDA/4B/`faster-whisper` small/Piper → `P7_LLM=qwen3-4b P7_VAD=silero P7_ASR=faster-whisper P7_TTS=browser|piper P7_POLICY=sft P7_HOST=127.0.0.1` 启动服务（duplex 加 `P7_AEC_CHECK=1`），日志 `.cache/p7/gate/p7_2_gate_<phase>_<时间>.log`，最多等 180s 至 `/health` 的 `llm_preloaded=true` 并打印健康摘要/SSH 隧道/证据命令；`P7_GATE_SKIP_SETUP=1` 可跳过已就绪准备；`bash -n` 通过。同步 `docs/P7_2_DEVICE_GATE.md` §0、`docs/P7_2_RUNBOOK.md`、README；新增 `tests/test_p7_2_gpu_script.py`（脚本存在、可执行、`bash -n`、关键步骤与健康注入不含 `<<<` herestring 覆盖）。模型/依赖/录音仍只在 `.cache` 不入库；不替代正式门禁 |
| 新 GPU 镜像 torch 安装“卡住”排查与加固（2027-01-02） | 4090 上 `check` 在安装 torch 阶段看似卡住：`setup_gpu_env.sh` 用 `--quiet` 静默下载 CUDA torch + nvidia 依赖（约 1–3GB、数分钟到 10 分钟+）。修复：移除 `--quiet` 显示 pip 进度、打印体积/耗时提示；`setup_gpu_env.sh` 增加 `--timeout 60 --retries 3`；门禁脚本新增单步超时 `P7_GATE_SETUP_TIMEOUT_S`（默认 7200s，0=不限时）、把 GPU 主机检查提前到所有安装之前（无 GPU 本机直接退出、不会清理 `.cache/vendor` torch）；下载进度看 `/tmp/pip-*`/`~/.cache/pip`（装完才进 `.cache/vendor`）；修复只设 `TORCH_INDEX_URL` 时 `TORCH_SPEC` 为空导致 pip requirement 无效的 bug（现在按驱动自动补）；文档补国内镜像（已验证 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/` 可解析 `torch==2.6.0+cu124`、PyPI 用阿里镜像（清华 simple 在测试环境返回 403））；测试补 GPU 守卫顺序、`--quiet` 缺失、索引覆盖检查 |
| 4090 真机 duplex 证据与缺口（2027-01-02，阶段 B） | 会话 `p7-20270102-214043-f131c5` log_hash=`70d40712…3f2`；duplex 8 回合（completed 6 / cancelled 1 打断 / stopped 1 停止按钮）；bargein=1、护栏让出=1；UA Windows Chrome 159；AEC `passed=true corr=0.0488 lag_ms=285.6 echo_ratio=0.005 bargein_allowed=true` 通过；审计通过；人工：AEC 通过、连续对话正常无重复、持续说话 >0.6s 立即停播、附和“嗯嗯/好的”不打断、停止按钮立即停、正常结束；`fallback_reason=sustained_user_speech` 在 decision 记录（yield_guard=true）。对齐：timeline ok、decision_audio_lag max 93ms 通过、playback_order 11/11、playback_position 不适用；**vad_asr_end 未通过 n=9 最大偏差 1500ms**（阈值 150）→ align 未通过待查。延迟：duplex TTFT p50 72/p95 88.5ms 通过；首音频墙钟 p50 2622.5/p95 3975.8ms 超暂定目标；ASR 收尾 p50 1600/p95 3290.2ms；bargein 记录 478ms、playback stopped 631ms（推算 hold→停播≈153ms 待确认）。证据归档 `reports/p7_2_device_gate_metrics.json`、`reports/p7_2_device_gate_report.md`。P7.2 仍阻塞不宣称通过：待 vad_asr_end 定位、补 PTT 样本、Piper 未测、设备/网络/费用待补 |
| Duplex 对齐违规定位（2027-01-02） | `p7-20270102-214043-f131c5` align 违规明细：`end_mismatch`（vad_event_t_ms=7815 vs asr_last_word_end_ms=6315，差 1500ms）+ `asr_empty`（vad_event_t_ms=30695 / asr_t_ms=34517，words 为空）。当前门禁判据下为失败项，不改阈值/判据；需时间轴上下文/录音判断是 VAD 拖尾、ASR 截尾、短附和空转写还是配对问题；必要时重跑 duplex 开 `P7_SAVE_AUDIO=1`（音频仅 `.cache` 不入库）。P7.2 仍阻塞 |
| Duplex 时间轴上下文确认（2027-01-02） | decision t=16010 `fallback_reason=sustained_user_speech` 确认存在（state=speaking/hold），同刻 bargein + agent_turn_end cancelled；playback_event stopped t=16163 → **hold→停播 153ms ≤200ms**（P8 门禁通过）；开口检测→bargein 478ms ≤900ms。1500ms `end_mismatch` 仅首句（VAD event_t=7815 vs ASR last_end=6315），其余句 4–20ms，倾向首句 VAD 拖尾或 ASR 末段截断，无音频（未开 P7_SAVE_AUDIO）；`asr_empty` 为代理播放期间的短附和（VAD event_t=30695→ASR t=34517 空 words，未打断）。对角门禁仍失败项，待重跑 duplex 开 P7_SAVE_AUDIO=1 + diagnose_vad_asr 定位；不改阈值/判据 |
| ASR 支持 GPU（faster-whisper device 可配，2027-01-02） | 用户反馈“这个参数下识别我的语音很慢”：`runtime/audio/server.py` 硬编码 faster-whisper `device="cpu"`（预加载与会话两处），`run_p7_demo.sh` 未传 `--asr-device/--asr-compute-type`；4090 仍跑 CPU ASR → ASR 收尾 p50 1.6–1.8s/p95 3.3s、首音频 p50 2.5s+（此前 4090 PTT/duplex 证据是 CPU ASR 数字，首音频超暂定目标主因）。修复：server 新增 `--asr-device cpu|cuda`（默认 cpu 保持兼容）、health 增 `asr_device/asr_compute_type`、预加载 CUDA 失败提示；`run_p7_demo.sh` 传参并把 vendor/nvidia/*/lib 加入 `LD_LIBRARY_PATH`；门禁默认 `P7_ASR_DEVICE=cuda` + `int8_float16`，`check` 做 faster-whisper 设备预检（失败可 `cpu` 回退但慢）。文档/测试同步（223 项 1 skipped 通过）。对齐违规与 ASR 速度无关，P7.2 仍阻塞；需 GPU ASR 重跑更新延迟 |

## 10. 待决策事项

1. 计划的修改意见（用户将提出）。
2. 延迟预算：TTFT p95、打断响应上限、让步延迟上限（数字）。
3. 基座与推理栈：哪个 SFT 基座，本地 GPU 还是云 API。
4. 算力：GRPO 可训练 GPU 何时到位。
5. 教师模型集合与领域划分（已定：见 §9 P5 决策）。
6. 是否接受规则版先上线作为安全回退与基线。
7. 顺序确认：先规则→时机头→GRPO→蒸馏，还是蒸馏提前。

## 11. Demo 路线（验证型 Demo，优先做）

目标：用最小代价验证设想的三个核心假设，交付 `demo-v0.1`。工期：全职 2–3 周 / 兼职每周 10–15h 约 4–6 周。

### 11.1 假设

| 假设 | 怎么验证 | 不通过怎么办 |
|---|---|---|
| H1 事件窗口真实存在、可定义、训练与运行时同源 | IR + 校验器；回放器与训练读同一份 IR 代码 | 停，先解决标注与 IR |
| H2 时机决策可学，且优于规则基线 | 轻量时机头 vs 规则状态机，在留出集上对比 | 停，只保留规则版 |
| H3 可审计、可复现 | 每次决策有事件/置信度/动作/延迟/版本号，回放逐条一致 | 修日志与版本链 |

### 11.2 范围

必做：
1. 事件 IR v0.1（7 种状态 + 时机标签 + 语义状态 + 延迟预算 + 版本号）+ 校验器
2. 规则版状态机（静默/监听/准备说/说话/被打断/让步/附和；不确定→继续听）
3. 回放器：公开数据集转 IR，输出时间线日志
4. 轻量时机头（监督学习）：共享表征/语义状态 → 说/不说/打断/附和
5. 评测报告：规则基线 vs 时机头（准确率、混淆矩阵、误打断率、附和精确率、ECE）
6. 演示壳：CLI 或网页回放时间线

不做：GRPO（只留接口，不作验收）、多教师蒸馏、在线 KV 工程化、产品化（并发/监控/隐私/灰度）、实时语音全链路。
可选加分：薄语音壳（麦克风 → VAD/ASR → 运行时 → TTS），仅在必做项通过后再做。

### 11.3 排期

| 周 | 内容 |
|---|---|
| 第 1 周 | IR 与校验器、公开数据集挑选与转换、规则状态机 |
| 第 2 周 | 回放器、规则基线评测、时机头训练管线、特征提取 |
| 第 3 周 | 时机头训练与校准、基线对比报告、Demo 打包与结论 |

### 11.4 验收

- H1：回放器与训练走同一份 IR 代码；字段校验全覆盖。
- H2：留出集上时机头 macro-F1/准确率显著高于规则基线；误打断率低于门禁。
- H3：随机抽 20 条回放逐条可复现（含版本号）。
- 附带：阈值-回退曲线能说明“不确定时继续听”有效。
- 结论要写清：Demo 只能证明“事件窗口 + 时机头成立”，不能证明 GRPO 增益、蒸馏有效或实时延迟达标。

### 11.5 产出物

`schema/events/`、`runtime/fsm/`、`runtime/timing_head/`、`replay/`、`eval/`、`reports/demo_report.md`；打 `demo-v0.1` tag。

## 12. Demo 资金预算与设备推荐

### 12.1 结论

- 只租 **1×24GB 按小时**，全程约 **30–60 GPU 小时**。
- 预算：**¥100–300**（含备份金），预算上限 **¥500**。
- 不需要 48GB/80GB，不需要包月；Demo 阶段不要买/包月大卡。

### 12.2 推荐平台（价格为 2026-12-31 参考，以下单页为准）

数据来源：rentgpu.link（GPU 算力雷达，2026-12-31 抓取）与 2026-07 社区横评；价格波动大，下单前核对。

| 平台 | 官网 | 卡型 / 参考价 | 备注 |
|---|---|---|---|
| **AutoDL** | autodl.com | 4090 24G ≈ ¥2.19/h；3090 ≈ ¥1.66/h | 镜像全、文档好、可开票；高峰期难抢 |
| **算家云** | suanjiayun.com | 4090 ≈ ¥1.24/h；3090 ≈ ¥0.84/h | 低价，库存较松 |
| **恒源云** | gpushare.com | 4090 ≈ ¥1.99/h（区间 1.32–2.60） | 学生认证/代金券多，免费个人存储 |
| **晨涧云** | mornai.cn | 4090 ≈ ¥2.09/h；有 4090 48G | 中低端卡好开，支持原环境升降配 |
| **智星云** | ai-galaxy.com | 4090 ≈ ¥1.65/h | 备选 |
| **共绩算力** | suanli.cn | 4090 ≈ ¥1.98/h；L40S ≈ ¥4.98/h | 备选 |
| **极智算** | jygpu.com | 4090 ≈ ¥2.10/h | 备选 |
| **优云智算（UCloud）** | compshare.cn | 4090 24G 按量 ≈ ¥2.31/h | 大厂背景，发票规范 |
| **Vast.ai** | vast.ai | 4090 spot ≈ ¥0.87/h | 最便宜但可被回收；跨境网络/数据合规注意 |
| **RunPod** | runpod.io | L40S 48G spot ≈ ¥5.69/h | 海外备选，按需升 48G 时用 |
| **阿里云** | aliyun.com（GPU 云服务器） | gn7i A10 24G 按量 ≈ ¥13.4/h，竞价 ≈ ¥2.7–4.0/h | 按量太贵，仅作发票/合规备选 |
| **腾讯云** | cloud.tencent.com（GPU 云服务器） | 按量偏贵，竞价可少量用 | 仅作备选 |

推荐顺序：**AutoDL、算家云、恒源云** 三家都注册、各充小额余额，错峰（晚/清晨）开卡；需要更大显存时加 **晨涧云 4090 48G**；海外 spot 仅作省钱备选。

### 12.3 Demo 预算表

| 项目 | 数量/口径 | 小计 |
|---|---|---|
| GPU 4090 24G 按量 | 30–60h × ¥1.2–2.5/h | ¥36–150 |
| 云盘/存储 | 10–50GB，含随实例 | ¥0–50 |
| 公开数据集 | 免费（hf-mirror 下载） | ¥0 |
| 语义流 API（可选） | 少量调用，或改用本地小模型 | ¥0–50 |
| 备份金 | 约 30% | ¥20–75 |
| **合计** | | **¥60–325（建议上限 ¥500）** |

### 12.4 省钱与避坑

- 先在 3090 等便宜卡上调通环境并打成镜像，再换 4090 跑正式任务；长任务加断点续训。
- 提前把数据放到云盘/对象存储，别让 GPU 空转等下载；国内下载 HuggingFace 设 `HF_ENDPOINT=https://hf-mirror.com`。
- 不包月、不预定 48/80GB；不用阿里云/腾讯云按量价跑 Demo。
- 用户录音等敏感数据不传到境外平台；海外 spot 会被中断回收，只跑可续跑任务。
- 每次租用记录到 `reports/demo_budget.md`（平台、卡型、起止时间、花费）。
- 预算下限可压到 ¥0：用 0.5–1.5B 小模型 + CPU 抽特征，但耗时显著变长，不推荐作为主路径。
