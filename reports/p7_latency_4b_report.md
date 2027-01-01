# P7.2 延迟拆账报告（4090 Qwen3-4B 自动测量）

> 生成：2027-01-01T14:45:53Z；会话数：6
> **口径**：本报告来自 4090 上 Qwen3-4B 自动测量（`llm_local`，stub VAD/ASR + 浏览器 TTS 协议）；用于 P7.2 4B 冷/热 TTFT 初值；真实麦克风/扬声器的播放/打断、更多样本与最终门禁仍待补测。所有延迟为毫秒；playback 为服务端观测（客户端上报到达服务端的时间），非客户端精确波形时刻。

## 会话清单

| 场景 | mode | policy | vad/asr/llm/tts | 回合 | bargein | 护栏让出 | 时间轴 | log_hash |
|---|---|---|---|---|---|---|---|---|
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | 6d51e6f6e5c06cd5… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | 9707b4ed32ffcef2… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | 1c733e8ffe1f241e… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | 00c2fa51bb5f4acb… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | ae0f1e6d5e18f1f1… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-Qwen3-4B-Instruct-2507/browser | 2 | 0 | 0 | 通过 | 6d7bed2be538601e… |

## 延迟拆账（跨会话，n / p50 / p95 / min / max）

| 指标 | n | p50 | p95 | min | max | 说明 |
|---|---|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 12 | 0.0 | 0.0 | 0.0 | 0.0 | VAD speech_end 检测 → ASR committed 投递（含 ASR 转写/排队） |
| asr_commit_after_speech_end_event_ms | 12 | 245.0 | 246.0 | 242.0 | 246.0 | 真实声学说完（event_t_ms）→ ASR committed 投递 |
| speech_end_to_speak_decision_event_ms | 12 | 286.5 | 287.4 | 258.0 | 288.0 | 真实声学说完（event_t_ms）→ speak 决策 |
| speech_end_to_speak_decision_detect_ms | 12 | 42.0 | 42.5 | 13.0 | 43.0 | VAD speech_end 检测 → speak 决策 |
| decision_to_turn_start_ms | 12 | 0.0 | 0.0 | 0.0 | 0.0 | speak 决策 → agent_turn_start |
| ttft_ms | 12 | 247.0 | 7228.2 | 57.0 | 7259.0 | agent_turn_start → 首 llm_token |
| ttft_ms_first_turn_ms | 6 | 3802.5 | 7245.0 | 429.0 | 7259.0 | 同会话第 1 轮 TTFT（4B 含模型加载/冷启动） |
| ttft_ms_after_first_turn_ms | 6 | 61.0 | 64.2 | 57.0 | 65.0 | 同会话第 2 轮起 TTFT（模型已加载/预热；4B 热 TTFT） |
| first_tts_text_ms | 12 | 545.5 | 7524.0 | 341.0 | 7557.0 | agent_turn_start → 首 tts_text |
| first_tts_text_ms_after_first_turn_ms | 6 | 355.5 | 362.5 | 341.0 | 363.0 | 同会话第 2 轮起首 tts_text（热态） |
| playback_started_ms | 12 | 550.0 | 7533.2 | 346.0 | 7569.0 | agent_turn_start → 首 playback_event started（服务端观测） |
| first_audio_after_speech_end_event_ms | 12 | 836.0 | 7820.2 | 622.0 | 7856.0 | 真实声学说完（event_t_ms）→ 首 playback started（服务端观测） |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 6 | 641.0 | 653.8 | 622.0 | 655.0 | 同会话第 2 轮起 真实声学说完 → 首 playback started（热态） |
| turn_duration_ms | 12 | 550.0 | 7533.2 | 347.0 | 7569.0 | agent_turn_start → agent_turn_end |
| turn_duration_ms_after_first_turn_ms | 6 | 362.5 | 369.2 | 347.0 | 371.0 | 同会话第 2 轮起回合时长（热态） |

## 打断/护栏统计

- 回合总数：12；bargein 记录：0（来源：{}）；护栏让出（sustained_user_speech）：0；用户 VAD speech_start：12。
- 说明：自动场景里的 bargein 主要来自客户端停止按钮（`source=client`）；策略触发的打断/护栏由单测与人工验收覆盖，P7.2 需用脚本化模拟用户补 N 次样本并统计误打断率（当前无标签真值，不做“误打断率”结论）。

## 解读与边界

- `stub_ptt` / `multi_turn` / `duplex_cancel` 的 LLM/TTS 均为 stub，TTFT/TTS 数值只反映协议与脚本延迟，不代表 4B/Piper 真实性能。
- `real` 使用 Silero VAD + faster-whisper base(CPU)：`asr_commit_*` 与 `speech_end_to_speak_decision_*` 反映本机 CPU 的 ASR 延迟；GPU 上需用 4B + 模型重测。
- `llm_local` 使用 `.cache/tiny_qwen3`（随机权重 tiny 模型，仅验证 Transformers 流式适配器/取消/服务端集成；其 TTFT/输出不具语义质量，4B 在 4090 用同一 `llm_local` 场景 + `--llm-device cuda --llm-dtype bfloat16` 复测）。
- 4B 测量脚本每个会话跑 2 轮：`ttft_ms` 同时包含第 1 轮（含 4B 模型首次加载）与第 2 轮；**`ttft_ms_after_first_turn_ms` 是模型已加载后的热 TTFT**；模型加载/冷启动时间 = 第 1 轮 TTFT − 同会话热 TTFT，需在 P7.2 报告中单列。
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
