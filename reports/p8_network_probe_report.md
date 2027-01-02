# P8 模拟用户门禁报告（CPU/stub）

> 生成：2027-01-02T09:58:14Z；范围：模拟用户脚本 `tools/p8_sim_user.py`（stub VAD/ASR/LLM + 浏览器 TTS 协议）；场景：sim_latency / sim_bargein / sim_backchannel；每场景会话数 r=2，sim_latency 每会话轮数 turns=2。
> **总体：通过**
> **网络注入（本地模拟，非真实网络）**：单向 delay=50.0ms + jitter=0..30.0ms + 每 2000.0ms 停顿 250.0ms（WebSocket/TCP 不丢消息）；门禁阈值不变，注入下未通过用于量化余量，不能作为正式门禁结论。

## 限制（务必阅读）

- **本地网络注入模拟（非真实网络样本）**：经 `tools/p8_jitter_proxy.py` 注入单向延迟 50.0ms + 抖动 0..30.0ms + 每 2000.0ms 停顿 250.0ms（WebSocket/TCP 不丢消息）；门禁阈值按原口径不变，注入下未通过用于量化余量，不能当作正式门禁结论。
- 本报告是 stub VAD/ASR/LLM + 浏览器 TTS 协议的**自动模拟**结果，不是真实设备（麦克风/扬声器/AEC/手机）门禁，也不是 4090 真实 4B 的门禁数字。
- 模拟客户端收到 tts_text 即上报 playback started，收到 bargein/tts_cancel 即上报 playback stopped（瞬时停播）；真实设备停播延迟仍待 P7.1 人工验收。
- 在线决策不写 gold_action；抢话率/误打断率按 docs/P8.md §4.2 的脚本语义金标评估，仅用于验证门禁口径与状态机行为。
- 样本量（会话数/决策点数）见各表；n 小时只作方向性/管线验证，不做统计显著性结论。
- P7.1 人工/设备验收与 P7.2 真实设备正式门禁仍阻塞；不得用本报告替代。

## 门禁判定

| 门禁 | 场景 | 指标 | 实测 | 阈值 | n | 判定 |
|---|---|---|---|---|---|---|
| 接话延迟（用户声学说完→首音频）p95 | sim_latency | first_audio_after_speech_end_event_ms | 671.1 ms | 2000 ms | 4 | 通过 |
| 首 token（TTFT）p95 | sim_latency | ttft_ms | 121.8 ms | 300 ms | 4 | 通过 |
| 打断响应（hold 让出决策→停播上报）p95 | sim_bargein | hold_to_stop_ms | 151.3 ms | 200 ms | 2 | 通过 |
| 让出判定延迟（用户开口检测→hold 决策，含 600ms 护栏）p95 | sim_bargein | hold_after_speech_start_detect_ms | 522.6 ms | 900 ms | 2 | 通过 |
| 抢话率（金标 hold 而输出 speak） | sim_bargein | gold hold → speak | 0.0% | 1.0% | 2 | 通过 |
| 误打断率（附和金标 speak 而输出 hold/让出） | sim_backchannel | gold speak → hold/continue_listen | 0.0% | 1.0% | 16 | 通过 |

## 场景检查

| 场景 | 判定 | 检查项 |
|---|---|---|
| sim_latency | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；turns_started=通过；turns_completed=通过；no_cancelled_turns=通过 |
| sim_bargein | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；aec_passed=通过；bargein_recorded=通过；yield_decision_present=通过；llm_cancelled=通过；turn_cancelled=通过；no_duplicate_turn_start=通过；playback_stopped_reported=通过 |
| sim_backchannel | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；aec_passed=通过；no_bargein=通过；agent_completed=通过；no_cancelled_turns=通过；gold_points_present=通过 |

## 指标拆账（pooled；见 `reports/p8_network_probe_metrics.json`）

| 指标 | n | p50 | p95 | min | max |
|---|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| asr_commit_after_speech_end_event_ms | 10 | 275.0 | 1386.8 | 247.0 | 1408.0 |
| bargein_after_speech_start_detect_ms | 2 | 519.0 | 522.6 | 515.0 | 523.0 |
| bargein_after_speech_start_event_ms | 2 | 1482.5 | 1496.5 | 1467.0 | 1498.0 |
| decision_to_turn_start_ms | 8 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_audio_after_speech_end_event_ms | 8 | 928.5 | 1526.2 | 566.0 | 1537.0 |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 2 | 603.0 | 636.3 | 566.0 | 640.0 |
| first_tts_text_ms | 8 | 443.5 | 1037.0 | 152.0 | 1038.0 |
| first_tts_text_ms_after_first_turn_ms | 2 | 153.5 | 153.9 | 153.0 | 154.0 |
| playback_started_ms | 8 | 580.5 | 1183.2 | 290.0 | 1185.0 |
| playback_stop_after_speech_start_detect_ms | 2 | 664.0 | 666.7 | 661.0 | 667.0 |
| ptt_release_to_first_audio_ms | 2 | 1591.0 | 1635.1 | 1542.0 | 1640.0 |
| speech_end_detect_to_first_audio_ms | 8 | 656.5 | 1268.5 | 298.0 | 1279.0 |
| speech_end_to_speak_decision_detect_ms | 8 | 71.0 | 96.9 | 0.0 | 99.0 |
| speech_end_to_speak_decision_event_ms | 8 | 346.0 | 370.6 | 268.0 | 371.0 |
| ttft_ms | 8 | 121.5 | 122.0 | 121.0 | 122.0 |
| ttft_ms_after_first_turn_ms | 2 | 121.5 | 122.0 | 121.0 | 122.0 |
| ttft_ms_first_turn_ms | 6 | 121.5 | 122.0 | 121.0 | 122.0 |
| turn_duration_ms | 8 | 920.0 | 2899.4 | 295.0 | 2904.0 |
| turn_duration_ms_after_first_turn_ms | 2 | 304.0 | 309.4 | 298.0 | 310.0 |

## 会话明细

| 场景 | session_id | 记录 | 回合(完成/取消) | bargein | 金标点/错 | 审计 | 对齐 | 错误 |
|---|---|---|---|---|---|---|---|---|
| sim_latency | sim-sim_latency-20270102-175747-r0 | 126 | 2/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_latency | sim-sim_latency-20270102-175747-r1 | 128 | 2/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270102-175747-r0 | 176 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270102-175747-r1 | 176 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270102-175747-r0 | 209 | 1/0 | 0 | 8/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270102-175747-r1 | 210 | 1/0 | 0 | 8/0 | 通过 | 通过（含不适用项） |  |

## 复现

```bash
bash scripts/run_p8_gate.sh
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
```
