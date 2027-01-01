# P7.0 冒烟结果（multi_turn）

- 判定：**通过**；耗时 4.1s
- 会话：`smoke-multi_turn-20270101-220817`；时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-multi_turn-20270101-220817/timeline.jsonl`（161 条记录）
- 时间轴完整性：通过（ok）

## 检查项

| 检查 | 结果 |
|---|---|
| timeline_verified | 通过 |
| has_asr_committed | 通过 |
| agent_turns | 通过 |
| agent_turns_completed | 通过 |
| tts_turns | 通过 |
| no_repeat_speak | 通过 |
| align_not_failed | 通过 |

## 接收/记录类型计数

- 服务端→客户端消息类型：`{"agent_turn_end": 3, "agent_turn_start": 3, "asr_committed": 3, "asr_partial": 6, "decision": 27, "hello": 1, "llm_done": 3, "llm_token": 12, "session_end": 1, "session_ready": 1, "tts_text": 3, "vad": 6}`
- 时间轴记录类型：`{"session_start": 1, "frame": 75, "decision": 27, "vad": 6, "asr_partial": 6, "state_update": 11, "asr_committed": 3, "agent_turn_start": 3, "llm_token": 12, "tts_text": 3, "playback_event": 6, "llm_done": 3, "agent_turn_end": 3, "session_close": 1, "session_end": 1}`

## 时间轴对齐核对

> 时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-multi_turn-20270101-220817/timeline.jsonl`；记录数：161；总体：**通过（含不适用项）**

| 检查项 | 结果 | 说明 |
|---|---|---|
| timeline_integrity | 通过 | ok |
| vad_asr_end | 通过 | n=3，最大偏差 0ms，阈值 150ms |
| decision_audio_lag | 通过 | n=3，最大 tick 延迟 100ms，阈值 150ms |
| playback_order | 通过 | tts_text=3，配到 playback=3，违规=0 |
| playback_position | 不适用 | 无服务端 TTS chunk 或客户端未上报 position_ms（P7.0 浏览器 SpeechSynthesis 无精确播放位置；P7.1 服务端 TTS 再校） |

## 口径

- VAD speech_end 用 `event_t_ms`（真实声学边界），ASR 用 committed 最后词 `end_ms`；阈值 150ms。
- 决策 tick 偏差 = `decision.t_ms - audio_event_detect_t_ms`（事件被检测到之后多久做出响应型决策）；阈值 150ms。
- 播放顺序：`tts_text` 之后必须有 `playback_event`（started→ended/stopped）；被取消段允许缺 ended。
- 播放位置：仅服务端 TTS（tts_chunk）且有客户端 `position_ms` 时检查（100ms）；P7.0 浏览器 SpeechSynthesis 记“不适用”。


## 关键结果

```json
{
  "turns": [
    {
      "round": 1,
      "committed": "你好，请介绍一下你自己。",
      "turn_id": "smoke-multi_turn-20270101-220817#t1",
      "status": "completed"
    },
    {
      "round": 2,
      "committed": "你好，请介绍一下你自己。",
      "turn_id": "smoke-multi_turn-20270101-220817#t2",
      "status": "completed"
    },
    {
      "round": 3,
      "committed": "你好，请介绍一下你自己。",
      "turn_id": "smoke-multi_turn-20270101-220817#t3",
      "status": "completed"
    }
  ],
  "log_hash": "5008fe64801bf0aad31ab4273dff9d1e1ea49773c90f47f65a184cb1a40c557d",
  "n_binary_messages": 0
}
```
