# P7.2 延迟拆账报告（4090 Qwen3-4B 自动测量）

> 生成：2027-01-01T14:59:36Z；会话数：3
> **口径**：本报告来自 4090 上 Qwen3-4B 自动测量（`llm_local`，stub VAD/ASR + 浏览器 TTS 协议）；用于 P7.2 4B 冷/热 TTFT 初值；真实麦克风/扬声器的播放/打断、更多样本与最终门禁仍待补测。所有延迟为毫秒；playback 为服务端观测（客户端上报到达服务端的时间），非客户端精确波形时刻。

## 会话清单

| 场景 | mode | policy | vad/asr/llm/tts | 回合 | bargein | 护栏让出 | 时间轴 | log_hash |
|---|---|---|---|---|---|---|---|---|
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | fab5cbe33dde0325… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | db028ae78b91da42… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | 50156502f7994047… |

## 延迟拆账（跨会话，n / p50 / p95 / min / max）

- 服务端启动 warmup（`/health.llm_warmup_ms`）：n=3，p50=431ms / p95=435ms / max=436ms（首轮一次性 kernel/warmup 开销已移出 TTFT）。
- 服务端启动预加载（`/health.llm_load_ms`）：n=3，p50=6706ms / p95=6748ms / max=6753ms（模型加载不计入会话 TTFT）。

| 指标 | n | p50 | p95 | min | max | 说明 |
|---|---|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 6 | 0.0 | 0.0 | 0.0 | 0.0 | VAD speech_end 检测 → ASR committed 投递（含 ASR 转写/排队） |
| asr_commit_after_speech_end_event_ms | 6 | 244.5 | 245.8 | 243.0 | 246.0 | 真实声学说完（event_t_ms）→ ASR committed 投递 |
| speech_end_to_speak_decision_event_ms | 6 | 286.0 | 287.8 | 285.0 | 288.0 | 真实声学说完（event_t_ms）→ speak 决策 |
| speech_end_to_speak_decision_detect_ms | 6 | 42.0 | 42.0 | 41.0 | 42.0 | VAD speech_end 检测 → speak 决策 |
| decision_to_turn_start_ms | 6 | 0.0 | 0.0 | 0.0 | 0.0 | speak 决策 → agent_turn_start |
| ttft_ms | 6 | 64.5 | 72.8 | 59.0 | 73.0 | agent_turn_start → 首 llm_token |
| ttft_ms_first_turn_ms | 3 | 72.0 | 72.9 | 67.0 | 73.0 | 同会话第 1 轮 TTFT（旧版 4B 含模型加载；启动预加载+warmup 后应接近热态） |
| ttft_ms_after_first_turn_ms | 3 | 60.0 | 61.8 | 59.0 | 62.0 | 同会话第 2 轮起 TTFT（模型已加载/预热；4B 热 TTFT） |
| first_tts_text_ms | 6 | 352.0 | 372.2 | 343.0 | 373.0 | agent_turn_start → 首 tts_text |
| first_tts_text_ms_after_first_turn_ms | 3 | 349.0 | 350.8 | 343.0 | 351.0 | 同会话第 2 轮起首 tts_text（热态） |
| playback_started_ms | 6 | 362.0 | 376.2 | 353.0 | 377.0 | agent_turn_start → 首 playback_event started（服务端观测） |
| first_audio_after_speech_end_event_ms | 6 | 648.5 | 662.8 | 638.0 | 663.0 | 真实声学说完（event_t_ms）→ 首 playback started（服务端观测） |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 3 | 640.0 | 649.0 | 638.0 | 650.0 | 同会话第 2 轮起 真实声学说完 → 首 playback started（热态） |
| turn_duration_ms | 6 | 362.5 | 376.5 | 353.0 | 377.0 | agent_turn_start → agent_turn_end |
| turn_duration_ms_after_first_turn_ms | 3 | 355.0 | 362.2 | 353.0 | 363.0 | 同会话第 2 轮起回合时长（热态） |

## 打断/护栏统计

- 回合总数：6；bargein 记录：0（来源：{}）；护栏让出（sustained_user_speech）：0；用户 VAD speech_start：6。
- 说明：自动场景里的 bargein 主要来自客户端停止按钮（`source=client`）；策略触发的打断/护栏由单测与人工验收覆盖，P7.2 需用脚本化模拟用户补 N 次样本并统计误打断率（当前无标签真值，不做“误打断率”结论）。

## 解读与边界

- `stub_ptt` / `multi_turn` / `duplex_cancel` 的 LLM/TTS 均为 stub，TTFT/TTS 数值只反映协议与脚本延迟，不代表 4B/Piper 真实性能。
- `real` 使用 Silero VAD + faster-whisper base(CPU)：`asr_commit_*` 与 `speech_end_to_speak_decision_*` 反映本机 CPU 的 ASR 延迟；GPU 上需用 4B + 模型重测。
- `llm_local` 使用 `.cache/tiny_qwen3`（随机权重 tiny 模型，仅验证 Transformers 流式适配器/取消/服务端集成；其 TTFT/输出不具语义质量，4B 在 4090 用同一 `llm_local` 场景 + `--llm-device cuda --llm-dtype bfloat16` 复测）。
- 4B 服务端已启用启动预加载（`/health.llm_load_ms` 见会话元数据）：模型加载不在 TTFT 内；`ttft_ms_first_turn_ms` 与 `ttft_ms_after_first_turn_ms` 都应为热态（首轮若仍偏高，可能是首次 kernel/warmup 开销，保留服务端 warmup）。
- `tts_piper` 反映本机 CPU Piper 合成（22.05k→16k 重采样、40ms 分块）；`playback_position` 已验证 0ms 偏差（见对齐报告）。
- `playback_started`/`first_audio_after_speech_end_event_ms` 的首播时刻由客户端 playback_event 上报；在自动脚本里是立即回执，真实浏览器/扬声器的实际首音频延迟需人工验收时另行测量并在 P7.2 报告中标注。
- 打断响应（停播）在真实设备上应以客户端播放停止时刻为准；本报告的服务端观测值只作 CPU/协议基线。

## 复现

```bash
RUN_REAL=1 bash scripts/run_p7_smoke.sh      # 生成 smoke-* 会话
P7_SKIP_SMOKE=1 bash scripts/run_p7_latency.sh
# 或指定会话：
PYTHONPATH=.cache/vendor:. python3 tools/p7_latency_report.py --session .cache/p7/sessions/<id>
```
