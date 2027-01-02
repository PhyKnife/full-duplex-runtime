# P8 模拟用户门禁报告（CPU/stub）

> 生成：2027-01-02T09:58:42Z；范围：模拟用户脚本 `tools/p8_sim_user.py`（stub VAD/ASR/LLM + 浏览器 TTS 协议）；场景：sim_latency / sim_bargein / sim_backchannel；每场景会话数 r=2，sim_latency 每会话轮数 turns=2。
> **总体：通过**

## 限制（务必阅读）

- 本报告是 stub VAD/ASR/LLM + 浏览器 TTS 协议的**自动模拟**结果，不是真实设备（麦克风/扬声器/AEC/手机）门禁，也不是 4090 真实 4B 的门禁数字。
- 模拟客户端收到 tts_text 即上报 playback started，收到 bargein/tts_cancel 即上报 playback stopped（瞬时停播）；真实设备停播延迟仍待 P7.1 人工验收。
- 在线决策不写 gold_action；抢话率/误打断率按 docs/P8.md §4.2 的脚本语义金标评估，仅用于验证门禁口径与状态机行为。
- 样本量（会话数/决策点数）见各表；n 小时只作方向性/管线验证，不做统计显著性结论。
- P7.1 人工/设备验收与 P7.2 真实设备正式门禁仍阻塞；不得用本报告替代。

## 门禁判定

| 门禁 | 场景 | 指标 | 实测 | 阈值 | n | 判定 |
|---|---|---|---|---|---|---|
| 接话延迟（用户声学说完→首音频）p95 | sim_latency | first_audio_after_speech_end_event_ms | 496.0 ms | 2000 ms | 4 | 通过 |
| 首 token（TTFT）p95 | sim_latency | ttft_ms | 122.0 ms | 300 ms | 4 | 通过 |
| 打断响应（hold 让出决策→停播上报）p95 | sim_bargein | hold_to_stop_ms | 2.9 ms | 200 ms | 2 | 通过 |
| 让出判定延迟（用户开口检测→hold 决策，含 600ms 护栏）p95 | sim_bargein | hold_after_speech_start_detect_ms | 453.8 ms | 900 ms | 2 | 通过 |
| 抢话率（金标 hold 而输出 speak） | sim_bargein | gold hold → speak | 0.0% | 1.0% | 2 | 通过 |
| 误打断率（附和金标 speak 而输出 hold/让出） | sim_backchannel | gold speak → hold/continue_listen | 0.0% | 1.0% | 14 | 通过 |

## 场景检查

| 场景 | 判定 | 检查项 |
|---|---|---|
| sim_latency | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；turns_started=通过；turns_completed=通过；no_cancelled_turns=通过 |
| sim_bargein | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；aec_passed=通过；bargein_recorded=通过；yield_decision_present=通过；llm_cancelled=通过；turn_cancelled=通过；no_duplicate_turn_start=通过；playback_stopped_reported=通过 |
| sim_backchannel | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；aec_passed=通过；no_bargein=通过；agent_completed=通过；no_cancelled_turns=通过；gold_points_present=通过 |

## 指标拆账（pooled；见 `reports/p8_baseline_2x2_metrics.json`）

| 指标 | n | p50 | p95 | min | max |
|---|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| asr_commit_after_speech_end_event_ms | 10 | 263.0 | 1200.2 | 250.0 | 1202.0 |
| bargein_after_speech_start_detect_ms | 2 | 452.0 | 453.8 | 450.0 | 454.0 |
| bargein_after_speech_start_event_ms | 2 | 1249.0 | 1249.9 | 1248.0 | 1250.0 |
| decision_to_turn_start_ms | 8 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_audio_after_speech_end_event_ms | 8 | 762.0 | 1336.0 | 462.0 | 1336.0 |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 2 | 496.0 | 496.0 | 496.0 | 496.0 |
| first_tts_text_ms | 8 | 443.5 | 1035.7 | 153.0 | 1036.0 |
| first_tts_text_ms_after_first_turn_ms | 2 | 154.0 | 154.0 | 154.0 | 154.0 |
| playback_started_ms | 8 | 447.0 | 1041.7 | 158.0 | 1042.0 |
| playback_stop_after_speech_start_detect_ms | 2 | 454.0 | 454.9 | 453.0 | 455.0 |
| ptt_release_to_first_audio_ms | 2 | 1143.5 | 1144.0 | 1143.0 | 1144.0 |
| speech_end_detect_to_first_audio_ms | 8 | 506.0 | 1084.0 | 197.0 | 1084.0 |
| speech_end_to_speak_decision_detect_ms | 8 | 42.5 | 74.9 | 37.0 | 77.0 |
| speech_end_to_speak_decision_event_ms | 8 | 299.5 | 338.0 | 293.0 | 338.0 |
| ttft_ms | 8 | 122.0 | 122.0 | 121.0 | 122.0 |
| ttft_ms_after_first_turn_ms | 2 | 122.0 | 122.0 | 122.0 | 122.0 |
| ttft_ms_first_turn_ms | 6 | 121.5 | 122.0 | 121.0 | 122.0 |
| turn_duration_ms | 8 | 739.5 | 2806.9 | 164.0 | 2808.0 |
| turn_duration_ms_after_first_turn_ms | 2 | 164.5 | 165.0 | 164.0 | 165.0 |

## 会话明细

| 场景 | session_id | 记录 | 回合(完成/取消) | bargein | 金标点/错 | 审计 | 对齐 | 错误 |
|---|---|---|---|---|---|---|---|---|
| sim_latency | sim-sim_latency-20270102-175822-r0 | 115 | 2/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_latency | sim-sim_latency-20270102-175822-r1 | 115 | 2/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270102-175822-r0 | 166 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270102-175822-r1 | 166 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270102-175822-r0 | 202 | 1/0 | 0 | 7/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270102-175822-r1 | 202 | 1/0 | 0 | 7/0 | 通过 | 通过（含不适用项） |  |

## 复现

```bash
bash scripts/run_p8_gate.sh
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
```
