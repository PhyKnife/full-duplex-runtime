# P7.2 真实设备会话证据汇总（4090+真机 PTT/duplex）

> 生成：2027-01-02T13:44:38Z；会话数：2；回合数：12。**自动汇总，不替代 P7.2 正式门禁结论**。
> 墙钟口径优先看 `speech_end_detect_to_first_audio_ms` / `ptt_release_to_first_audio_ms`；`*_after_speech_end_event_ms` 使用音频采样时钟 event_t，双工漂移下会失真，仅作诊断。
> align strict 对浏览器 TTS 的 `playback_position` 为“不适用”→ strict 未通过属口径；服务端 Piper TTS 场景应要求 strict 通过。

## 会话清单

| session_id | mode | vad/asr/llm/tts | 回合 | bargein/护栏让出 | AEC | align | strict | 审计 |
|---|---|---|---|---|---|---|---|---|
| `p7-20270102-213339-bddb24` | ptt | silero/faster/transformers-Qwen3-4B-Instruct-2507/browser | 4 | 0/0 | - | 通过（含不适用项） | 未通过 | 通过 |
| `p7-20270102-214043-f131c5` | duplex | silero/faster/transformers-Qwen3-4B-Instruct-2507/browser | 8 | 1/1 | 通过 | 未通过 | 未通过 | 通过 |

## 关键指标（跨会话，ms）

| 指标 | n | p50 | p95 | min | max |
|---|---|---|---|---|---|
| speech_end_detect_to_first_audio_ms | 12 | 2622.5 | 3954.0 | 1919.0 | 4014.0 |
| ptt_release_to_first_audio_ms | 4 | 1983.0 | 3207.9 | 1257.0 | 3405.0 |
| playback_started_ms | 12 | 627.0 | 937.2 | 460.0 | 1089.0 |
| ttft_ms | 12 | 71.0 | 90.3 | 58.0 | 92.0 |
| first_tts_text_ms | 12 | 422.5 | 742.2 | 146.0 | 850.0 |
| asr_commit_after_speech_end_detect_ms | 15 | 1575.0 | 3286.5 | 1074.0 | 3297.0 |
| speech_end_to_speak_decision_detect_ms | 12 | 1876.5 | 3360.5 | 1224.0 | 3366.0 |
| first_audio_after_speech_end_event_ms | 12 | 4416.0 | 6334.9 | 2260.0 | 6364.0 |
| bargein_after_speech_start_detect_ms | 1 | 478.0 | 478.0 | 478.0 | 478.0 |

## 注意/限制

- 浏览器 TTS 无服务端 PCM/精确播放位置：`playback_position` 不适用、strict 未通过属口径。
- 样本量：2 会话/12 回合；样本不足时只作方向性/管线证据，不当作统计门禁结论。
- 不覆盖真实网络抖动/丢包/WebRTC/真实扬声器听感；需人工/真实网络另行验证。

## 复现

```bash
PYTHONPATH=.cache/vendor:. python3 tools/p7_2_device_evidence.py \
  --session .cache/p7/sessions/<id> [--session ...] \
  --metrics reports/p7_2_device_gate_metrics.json --report reports/p7_2_device_gate_report.md
```
