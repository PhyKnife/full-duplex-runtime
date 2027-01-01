# P7.0 冒烟结果（llm_local）

- 判定：**通过**；耗时 10.7s
- 会话：`smoke-llm_local-20270101-223023-1`；时间轴：`/root/full-duplex-runtime/.cache/p7/sessions/smoke-llm_local-20270101-223023-1/timeline.jsonl`（50 条记录）
- 时间轴完整性：通过（ok）

## 检查项

| 检查 | 结果 |
|---|---|
| timeline_verified | 通过 |
| has_asr_committed | 通过 |
| has_decision_speak | 通过 |
| has_llm_tokens | 通过 |
| agent_turn_completed | 通过 |
| has_tts_text | 通过 |
| has_playback_events | 通过 |
| align_not_failed | 通过 |

## 接收/记录类型计数

- 服务端→客户端消息类型：`{"agent_turn_end": 1, "agent_turn_start": 1, "asr_committed": 1, "asr_partial": 1, "decision": 12, "hello": 1, "llm_done": 1, "llm_token": 7, "session_end": 1, "session_ready": 1, "tts_text": 1, "vad": 2}`
- 时间轴记录类型：`{"session_start": 1, "frame": 14, "decision": 12, "vad": 2, "asr_partial": 1, "state_update": 3, "asr_committed": 1, "client_event": 1, "agent_turn_start": 1, "llm_token": 7, "tts_text": 1, "llm_done": 1, "playback_event": 2, "agent_turn_end": 1, "session_close": 1, "session_end": 1}`

## 时间轴对齐核对

> 时间轴：`/root/full-duplex-runtime/.cache/p7/sessions/smoke-llm_local-20270101-223023-1/timeline.jsonl`；记录数：50；总体：**通过（含不适用项）**

| 检查项 | 结果 | 说明 |
|---|---|---|
| timeline_integrity | 通过 | ok |
| vad_asr_end | 通过 | n=1，最大偏差 0ms，阈值 150ms |
| decision_audio_lag | 通过 | n=1，最大 tick 延迟 42ms，阈值 150ms |
| playback_order | 通过 | tts_text=1，配到 playback=1，违规=0 |
| playback_position | 不适用 | 无服务端 TTS chunk 或客户端未上报 position_ms（P7.0 浏览器 SpeechSynthesis 无精确播放位置；P7.1 服务端 TTS 再校） |

## 口径

- VAD speech_end 用 `event_t_ms`（真实声学边界），ASR 用 committed 最后词 `end_ms`；阈值 150ms。
- 决策 tick 偏差 = `decision.t_ms - audio_event_detect_t_ms`（事件被检测到之后多久做出响应型决策）；阈值 150ms。
- 播放顺序：`tts_text` 之后必须有 `playback_event`（started→ended/stopped）；被取消段允许缺 ended。
- 播放位置：仅服务端 TTS（tts_chunk）且有客户端 `position_ms` 时检查（100ms）；P7.0 浏览器 SpeechSynthesis 记“不适用”。


## 关键结果

```json
{
  "committed_text": "What is the capital of France?",
  "decision": {
    "decision_id": "smoke-llm_local-20270101-223023-1-d00005",
    "action": "speak",
    "state_before": "ready_to_speak"
  },
  "llm_done_text": "The capital of France is Paris.",
  "n_llm_tokens": 7,
  "tts_texts": [
    "The capital of France is Paris."
  ],
  "turn_end_status": "completed",
  "log_hash": "a10f252aaaea2c80e048d214d9429e2ca817d21734b3acc562c7d80ce73560b2",
  "n_binary_messages": 0
}
```
