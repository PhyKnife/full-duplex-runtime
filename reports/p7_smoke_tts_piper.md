# P7.0 冒烟结果（tts_piper）

- 判定：**通过**；耗时 4.4s
- 会话：`smoke-tts_piper-20270101-220823`；时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-tts_piper-20270101-220823/timeline.jsonl`（174 条记录）
- 时间轴完整性：通过（ok）

## 检查项

| 检查 | 结果 |
|---|---|
| timeline_verified | 通过 |
| has_tts_text | 通过 |
| has_tts_chunks | 通过 |
| has_binary_audio | 通过 |
| agent_turn_completed | 通过 |
| align_playback_order | 通过 |
| align_playback_position | 通过 |
| align_not_failed | 通过 |

## 接收/记录类型计数

- 服务端→客户端消息类型：`{"agent_turn_end": 1, "agent_turn_start": 1, "asr_committed": 1, "asr_partial": 1, "decision": 18, "hello": 1, "llm_done": 1, "llm_token": 27, "session_end": 1, "session_ready": 1, "tts_done": 2, "tts_text": 2, "vad": 2}`
- 时间轴记录类型：`{"session_start": 1, "frame": 14, "decision": 18, "vad": 2, "asr_partial": 1, "state_update": 3, "asr_committed": 1, "client_event": 1, "agent_turn_start": 1, "llm_token": 27, "tts_text": 2, "tts_request": 2, "playback_event": 2, "tts_chunk": 93, "tts_done": 2, "llm_done": 1, "agent_turn_end": 1, "session_close": 1, "session_end": 1}`

## 时间轴对齐核对

> 时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-tts_piper-20270101-220823/timeline.jsonl`；记录数：174；总体：**通过**

| 检查项 | 结果 | 说明 |
|---|---|---|
| timeline_integrity | 通过 | ok |
| vad_asr_end | 通过 | n=1，最大偏差 0ms，阈值 150ms |
| decision_audio_lag | 通过 | n=1，最大 tick 延迟 41ms，阈值 150ms |
| playback_order | 通过 | tts_text=2，配到 playback=2，违规=0 |
| playback_position | 通过 | n=1，最大偏差 0ms，阈值 100ms（被打断回合跳过） |

## 口径

- VAD speech_end 用 `event_t_ms`（真实声学边界），ASR 用 committed 最后词 `end_ms`；阈值 150ms。
- 决策 tick 偏差 = `decision.t_ms - audio_event_detect_t_ms`（事件被检测到之后多久做出响应型决策）；阈值 150ms。
- 播放顺序：`tts_text` 之后必须有 `playback_event`（started→ended/stopped）；被取消段允许缺 ended。
- 播放位置：仅服务端 TTS（tts_chunk）且有客户端 `position_ms` 时检查（100ms）；P7.0 浏览器 SpeechSynthesis 记“不适用”。


## 关键结果

```json
{
  "committed_text": "你好，请介绍一下你自己。",
  "tts_texts": [
    "Hello.",
    "This is a local streaming text to speech test."
  ],
  "binary_messages": 93,
  "binary_bytes": 117774,
  "position_ms": 3680,
  "turn_end_status": "completed",
  "log_hash": "f74931d989de858d471c2fe24113852a30d888a7b2b2782cf7ca4480cdb4026f",
  "n_binary_messages": 93
}
```
