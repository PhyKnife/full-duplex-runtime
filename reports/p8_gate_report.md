# P8 模拟用户门禁报告（CPU/stub）

> 生成：2027-01-01T15:16:03Z；范围：模拟用户脚本 `tools/p8_sim_user.py`（stub VAD/ASR/LLM + 浏览器 TTS 协议）；场景：sim_latency / sim_bargein / sim_backchannel；每场景会话数 r=3，sim_latency 每会话轮数 turns=3。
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
| 接话延迟（用户声学说完→首音频）p95 | sim_latency | first_audio_after_speech_end_event_ms | 502.6 ms | 2000 ms | 9 | 通过 |
| 首 token（TTFT）p95 | sim_latency | ttft_ms | 122.6 ms | 300 ms | 9 | 通过 |
| 打断响应（hold 让出决策→停播上报）p95 | sim_bargein | hold_to_stop_ms | 4.9 ms | 200 ms | 3 | 通过 |
| 让出判定延迟（用户开口检测→hold 决策，含 600ms 护栏）p95 | sim_bargein | hold_after_speech_start_detect_ms | 473.8 ms | 900 ms | 3 | 通过 |
| 抢话率（金标 hold 而输出 speak） | sim_bargein | gold hold → speak | 0.0% | 1.0% | 3 | 通过 |
| 误打断率（附和金标 speak 而输出 hold/让出） | sim_backchannel | gold speak → hold/continue_listen | 0.0% | 1.0% | 18 | 通过 |

## 场景检查

| 场景 | 判定 | 检查项 |
|---|---|---|
| sim_latency | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；turns_started=通过；turns_completed=通过；no_cancelled_turns=通过 |
| sim_bargein | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；aec_passed=通过；bargein_recorded=通过；yield_decision_present=通过；llm_cancelled=通过；turn_cancelled=通过；no_duplicate_turn_start=通过；playback_stopped_reported=通过 |
| sim_backchannel | 通过 | all_runs_completed=通过；no_client_error=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；aec_passed=通过；no_bargein=通过；agent_completed=通过；no_cancelled_turns=通过；gold_points_present=通过 |

## 指标拆账（pooled；见 reports/p8_gate_metrics.json）

| 指标 | n | p50 | p95 | min | max |
|---|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 18 | 0.0 | 0.0 | 0.0 | 0.0 |
| asr_commit_after_speech_end_event_ms | 18 | 246.0 | 248.0 | 242.0 | 248.0 |
| bargein_after_speech_start_detect_ms | 3 | 472.0 | 473.8 | 466.0 | 474.0 |
| bargein_after_speech_start_event_ms | 3 | 634.0 | 635.8 | 629.0 | 636.0 |
| decision_to_turn_start_ms | 15 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_audio_after_speech_end_event_ms | 15 | 502.0 | 1394.6 | 455.0 | 1396.0 |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 6 | 458.5 | 466.5 | 455.0 | 467.0 |
| first_tts_text_ms | 15 | 154.0 | 1036.0 | 152.0 | 1036.0 |
| first_tts_text_ms_after_first_turn_ms | 6 | 153.0 | 154.0 | 153.0 | 154.0 |
| playback_started_ms | 15 | 163.0 | 1044.2 | 155.0 | 1047.0 |
| playback_stop_after_speech_start_detect_ms | 3 | 476.0 | 476.9 | 471.0 | 477.0 |
| speech_end_to_speak_decision_detect_ms | 15 | 100.0 | 105.9 | 52.0 | 108.0 |
| speech_end_to_speak_decision_event_ms | 15 | 344.0 | 350.2 | 298.0 | 353.0 |
| ttft_ms | 15 | 122.0 | 122.3 | 121.0 | 123.0 |
| ttft_ms_after_first_turn_ms | 6 | 121.5 | 122.8 | 121.0 | 123.0 |
| ttft_ms_first_turn_ms | 9 | 122.0 | 122.0 | 121.0 | 122.0 |
| turn_duration_ms | 15 | 165.0 | 2807.3 | 163.0 | 2808.0 |
| turn_duration_ms_after_first_turn_ms | 6 | 164.5 | 165.0 | 164.0 | 165.0 |

## 会话明细

| 场景 | session_id | 记录 | 回合(完成/取消) | bargein | 金标点/错 | 审计 | 对齐 | 错误 |
|---|---|---|---|---|---|---|---|---|
| sim_latency | sim-sim_latency-20270101-231531-r0 | 167 | 3/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_latency | sim-sim_latency-20270101-231531-r1 | 167 | 3/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_latency | sim-sim_latency-20270101-231531-r2 | 167 | 3/0 | 0 | 0/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270101-231531-r0 | 161 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270101-231531-r1 | 161 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_bargein | sim-sim_bargein-20270101-231531-r2 | 161 | 0/1 | 1 | 1/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270101-231531-r0 | 195 | 1/0 | 0 | 6/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270101-231531-r1 | 195 | 1/0 | 0 | 6/0 | 通过 | 通过（含不适用项） |  |
| sim_backchannel | sim-sim_backchannel-20270101-231531-r2 | 195 | 1/0 | 0 | 6/0 | 通过 | 通过（含不适用项） |  |

## 复现

```bash
bash scripts/run_p8_gate.sh
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
```
