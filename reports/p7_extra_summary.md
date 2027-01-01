# P7 可选 4090 补测摘要（自动；非正式门禁）

> 生成：2027-01-01T15:50:59Z；运行批次：`20270101-234843`；模型：`Qwen3-4B-Instruct-2507`；设备：cuda / bfloat16。
> **定位**：仅 4090 可选自动补测（扩样本 + 服务端 `--llm-adapter` LoRA smoke）；stub VAD/ASR + 浏览器 TTS 协议，**不替代** P7.1 人工/设备验收与 P7.2 真实设备正式门禁，不作门禁通过结论。

## A 扩样本（llm_local Qwen3-4B，10 会话 × 2 轮）

- 状态：`pass(10/10)`；延迟报告会话数：10
- 成功/失败会话：10 份 smoke 报告（10/10 通过）；报告：`reports/p7_extra_smoke_llm_4b_*.md`、`reports/p7_extra_latency_4b_report.md` / `.json`

| 指标 | n | p50 | p95 | max |
|---|---|---|---|---|
| ttft_ms | 20 | 70.5 | 75.0 | 76.0 |
| ttft_ms_first_turn_ms | 10 | 72.0 | 75.5 | 76.0 |
| ttft_ms_after_first_turn_ms | 10 | 62.0 | 70.0 | 70.0 |
| first_audio_after_speech_end_event_ms | 20 | 652.5 | 660.3 | 666.0 |
| turn_duration_ms | 20 | 367.0 | 375.3 | 381.0 |

- 启动预加载 `llm_load_ms`：n=10，min=6580ms，max=6902ms（启动开销，不计入 TTFT）
- 启动 warmup `llm_warmup_ms`：n=10，min=424ms，max=578ms（启动开销，不计入 TTFT）
- 各次 smoke 状态：`extra-llm_local-20270101-234843-1=pass, extra-llm_local-20270101-234843-10=pass, extra-llm_local-20270101-234843-2=pass, extra-llm_local-20270101-234843-3=pass, extra-llm_local-20270101-234843-4=pass, extra-llm_local-20270101-234843-5=pass, extra-llm_local-20270101-234843-6=pass, extra-llm_local-20270101-234843-7=pass, extra-llm_local-20270101-234843-8=pass, extra-llm_local-20270101-234843-9=pass`

## B 服务端 `--llm-adapter` 4B+P5 LoRA smoke

- 状态：`pass`；adapter sha256 前缀：`e09edc0a48b5`；报告：`reports/p7_extra_smoke_llm_4b_lora.md` / `.json`
- smoke 判定：`pass`；`llm_preloaded`=True；`llm_load_ms`=7099.3；`llm_warmup_ms`=509.6；轮数=2；token 数=14
- 检查项：8 项全部通过

## 限制（不要当门禁）

- 以上为自动协议/离线补测结果；真实桌面 Chrome 麦克风/扬声器、AEC 回环、Android/iPhone 仍待 P7.1 人工验收。
- 真实设备播放/打断/AEC、更多真实设备样本与 P7.2 正式门禁仍待；不得用本摘要代替。
- 模型、adapter 与 `.cache` 不入库；本次 4090 时长/费用请记入 `reports/demo_budget.md`，跑完停止实例。
