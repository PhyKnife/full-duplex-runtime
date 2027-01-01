# P7.0 冒烟结果（llm_local）

- 判定：**通过**；耗时 9.9s
- 会话：`extra-llm_local-20270101-234843-10`；时间轴：`/root/full-duplex-runtime/.cache/p7/sessions/extra-llm_local-20270101-234843-10/timeline.jsonl`（92 条记录）
- 时间轴完整性：通过（ok）
- 服务端预加载/健康：`{"mode": "ptt", "llm": "transformers", "llm_model": "/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507", "llm_device": "cuda", "llm_dtype": "bfloat16", "llm_adapter": "", "llm_preloaded": true, "llm_load_ms": 6690.5, "vad": "stub", "asr": "stub", "tts": "browser"}`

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

- 服务端→客户端消息类型：`{"agent_turn_end": 2, "agent_turn_start": 2, "asr_committed": 2, "asr_partial": 2, "decision": 17, "hello": 1, "llm_done": 2, "llm_token": 14, "session_end": 1, "session_ready": 1, "tts_text": 2, "vad": 4}`
- 时间轴记录类型：`{"session_start": 1, "frame": 28, "decision": 17, "vad": 4, "asr_partial": 2, "state_update": 8, "asr_committed": 2, "client_event": 2, "agent_turn_start": 2, "llm_token": 14, "tts_text": 2, "llm_done": 2, "playback_event": 4, "agent_turn_end": 2, "session_close": 1, "session_end": 1}`

## 时间轴对齐核对

> 时间轴：`/root/full-duplex-runtime/.cache/p7/sessions/extra-llm_local-20270101-234843-10/timeline.jsonl`；记录数：92；总体：**通过（含不适用项）**

| 检查项 | 结果 | 说明 |
|---|---|---|
| timeline_integrity | 通过 | ok |
| vad_asr_end | 通过 | n=2，最大偏差 0ms，阈值 150ms |
| decision_audio_lag | 通过 | n=2，最大 tick 延迟 42ms，阈值 150ms |
| playback_order | 通过 | tts_text=2，配到 playback=2，违规=0 |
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
    "decision_id": "extra-llm_local-20270101-234843-10-d00005",
    "action": "speak",
    "state_before": "ready_to_speak"
  },
  "llm_done_text": "The capital of France is Paris.",
  "turns": [
    {
      "round": 1,
      "turn_id": "extra-llm_local-20270101-234843-10#t1",
      "status": "completed",
      "llm_done_text": "The capital of France is Paris."
    },
    {
      "round": 2,
      "turn_id": "extra-llm_local-20270101-234843-10#t2",
      "status": "completed",
      "llm_done_text": "The capital of France is Paris."
    }
  ],
  "n_llm_tokens": 14,
  "tts_texts": [
    "The capital of France is Paris.",
    "The capital of France is Paris."
  ],
  "turn_end_status": "completed",
  "log_hash": "defe02199b0a980d16545f68ed6bc20fd623bcbb6784d86eea1f9f2930ec6841",
  "n_binary_messages": 0
}
```
