# P7.2 延迟拆账报告（CPU/stub 基线，自动生成）

> 生成：2027-01-01T14:36:11Z；会话数：8
> **口径**：本报告来自自动冒烟/脚本化客户端会话（`smoke-*`），不是 P7.2 正式门禁数字；最终数字需 4090 上的 Qwen3-4B（可选 P5 LoRA）、真实麦克风/扬声器与人工验收后补测。所有延迟为毫秒；playback 为服务端观测（浏览器上报到达服务端的时间），非客户端精确波形时刻。

## 会话清单

| 场景 | mode | policy | vad/asr/llm/tts | 回合 | bargein | 护栏让出 | 时间轴 | log_hash |
|---|---|---|---|---|---|---|---|---|
| smoke-aec_check | duplex | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/stub-llm-v0.1/browser | 0 | 0 | 0 | 通过 | 8ac1674db8aada07… |
| smoke-aec_echo | duplex | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/stub-llm-v0.1/browser | 0 | 0 | 0 | 通过 | 02f7ec607cd65cab… |
| smoke-duplex_cancel | duplex | timing-head-v0.1 | stub-vad-v0.1/stub-asr-v0.1/stub-llm-v0.1/browser | 1 | 1 | 0 | 通过 | f352daee27cfd9b7… |
| smoke-llm_local | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/transformers-tiny_qwen3/browser | 1 | 0 | 0 | 通过 | fc99c9d07a293bc3… |
| smoke-multi_turn | duplex | timing-head-v0.1 | stub-vad-v0.1/stub-asr-v0.1/stub-llm-v0.1/browser | 3 | 0 | 0 | 通过 | 5008fe64801bf0aa… |
| smoke-real | ptt | rule-fsm-v0.1 | silero-vad-onnx/faster-whisper-base/stub-llm-v0.1/browser | 1 | 0 | 0 | 通过 | 93ec3ff9ab20abb5… |
| smoke-stub_ptt | ptt | timing-head-v0.1 | stub-vad-v0.1/stub-asr-v0.1/stub-llm-v0.1/browser | 1 | 0 | 0 | 通过 | dc696c0e2173c063… |
| smoke-tts_piper | ptt | rule-fsm-v0.1 | stub-vad-v0.1/stub-asr-v0.1/stub-llm-v0.1/piper | 1 | 0 | 0 | 通过 | f74931d989de858d… |

## 延迟拆账（跨会话，n / p50 / p95 / min / max）

| 指标 | n | p50 | p95 | min | max | 说明 |
|---|---|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 8 | 0.0 | 653.2 | 0.0 | 1005.0 | VAD speech_end 检测 → ASR committed 投递（含 ASR 转写/排队） |
| asr_commit_after_speech_end_event_ms | 8 | 246.0 | 1356.9 | 243.0 | 1954.0 | 真实声学说完（event_t_ms）→ ASR committed 投递 |
| speech_end_to_speak_decision_event_ms | 8 | 293.5 | 748.0 | 271.0 | 958.0 | 真实声学说完（event_t_ms）→ speak 决策 |
| speech_end_to_speak_decision_detect_ms | 8 | 43.5 | 109.1 | 9.0 | 114.0 | VAD speech_end 检测 → speak 决策 |
| decision_to_turn_start_ms | 8 | 0.0 | 0.0 | 0.0 | 0.0 | speak 决策 → agent_turn_start |
| ttft_ms | 8 | 122.0 | 2609.2 | 121.0 | 3948.0 | agent_turn_start → 首 llm_token |
| ttft_ms_first_turn_ms | 6 | 122.0 | 2991.5 | 121.0 | 3948.0 | 同会话第 1 轮 TTFT（4B 含模型加载/冷启动） |
| ttft_ms_after_first_turn_ms | 2 | 122.5 | 123.0 | 122.0 | 123.0 | 同会话第 2 轮起 TTFT（模型已加载/预热；4B 热 TTFT） |
| first_tts_text_ms | 7 | 153.0 | 1080.3 | 121.0 | 1464.0 | agent_turn_start → 首 tts_text |
| first_tts_text_ms_after_first_turn_ms | 2 | 153.5 | 153.9 | 153.0 | 154.0 | 同会话第 2 轮起首 tts_text（热态） |
| first_tts_chunk_ms | 1 | 2057.0 | 2057.0 | 2057.0 | 2057.0 | agent_turn_start → 首服务端 TTS chunk（含合成/重采样） |
| tts_total_ms | 1 | 2879.0 | 2879.0 | 2879.0 | 2879.0 | 首 tts_request → 末 tts_done（服务端 TTS 总合成） |
| playback_started_ms | 7 | 163.0 | 1081.0 | 125.0 | 1465.0 | agent_turn_start → 首 playback_event started（服务端观测） |
| first_audio_after_speech_end_event_ms | 7 | 458.0 | 1601.0 | 409.0 | 1823.0 | 真实声学说完（event_t_ms）→ 首 playback started（服务端观测） |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 2 | 457.0 | 457.9 | 456.0 | 458.0 | 同会话第 2 轮起 真实声学说完 → 首 playback started（热态） |
| turn_duration_ms | 8 | 186.0 | 3662.1 | 126.0 | 4017.0 | agent_turn_start → agent_turn_end |
| turn_duration_ms_after_first_turn_ms | 2 | 165.0 | 165.9 | 164.0 | 166.0 | 同会话第 2 轮起回合时长（热态） |

## 打断/护栏统计

- 回合总数：8；bargein 记录：1（来源：{"client": 1}）；护栏让出（sustained_user_speech）：0；用户 VAD speech_start：8。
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
