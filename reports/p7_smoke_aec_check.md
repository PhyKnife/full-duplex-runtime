# P7.0 冒烟结果（aec_check）

- 判定：**通过**；耗时 0.7s
- 会话：`smoke-aec_check-20270101-123041`；时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-aec_check-20270101-123041/timeline.jsonl`（43 条记录）
- 时间轴完整性：通过（ok）

## 检查项

| 检查 | 结果 |
|---|---|
| timeline_verified | 通过 |
| has_aec_probe | 通过 |
| has_aec_result | 通过 |
| aec_passed_expected | 通过 |
| bargein_allowed_expected | 通过 |
| align_not_failed | 通过 |

## 接收/记录类型计数

- 服务端→客户端消息类型：`{"aec_probe": 1, "aec_result": 1, "hello": 1, "session_end": 1, "session_ready": 1}`
- 时间轴记录类型：`{"session_start": 1, "aec_probe_start": 1, "frame": 38, "aec_result": 1, "session_close": 1, "session_end": 1}`

## 时间轴对齐核对

> 时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-aec_check-20270101-123041/timeline.jsonl`；记录数：43；总体：**通过（含不适用项）**

| 检查项 | 结果 | 说明 |
|---|---|---|
| timeline_integrity | 通过 | ok |
| vad_asr_end | 不适用 | 时间轴没有 speech_end + committed 配对（未产生语音或全为 stub 空段） |
| decision_audio_lag | 不适用 | 没有响应型决策（speak/bargein hold） |
| playback_order | 不适用 | 时间轴没有 tts_text（未播放语音） |
| playback_position | 不适用 | 无服务端 TTS chunk 或客户端未上报 position_ms（P7.0 浏览器 SpeechSynthesis 无精确播放位置；P7.1 服务端 TTS 再校） |

## 口径

- VAD speech_end 用 `event_t_ms`（真实声学边界），ASR 用 committed 最后词 `end_ms`；阈值 150ms。
- 决策 tick 偏差 = `decision.t_ms - audio_event_detect_t_ms`（事件被检测到之后多久做出响应型决策）；阈值 150ms。
- 播放顺序：`tts_text` 之后必须有 `playback_event`（started→ended/stopped）；被取消段允许缺 ended。
- 播放位置：仅服务端 TTS（tts_chunk）且有客户端 `position_ms` 时检查（100ms）；P7.0 浏览器 SpeechSynthesis 记“不适用”。


## 关键结果

```json
{
  "passed": true,
  "bargein_allowed": true,
  "corr_max": 0.0,
  "lag_ms": 0.0,
  "echo_ratio": 0.0,
  "expected_pass": true,
  "log_hash": "5a675a3f2fbb83a7f95bd57c2e67e710cc9436e60dbbec8fc4d8056d55b5cdba",
  "n_binary_messages": 0
}
```
