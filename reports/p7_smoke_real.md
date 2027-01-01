# P7.0 冒烟结果（real）

- 判定：**通过**；耗时 14.2s
- 会话：`smoke-real-20270101-115547`；时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-real-20270101-115547/timeline.jsonl`（387 条记录）
- 时间轴完整性：通过（ok）

## 检查项

| 检查 | 结果 |
|---|---|
| timeline_verified | 通过 |
| has_committed_words | 通过 |
| has_vad_events | 通过 |
| has_tts_text | 通过 |
| align_reported | 通过 |

## 接收/记录类型计数

- 服务端→客户端消息类型：`{"agent_turn_end": 1, "agent_turn_start": 1, "asr_committed": 1, "asr_partial": 7, "decision": 87, "hello": 1, "llm_token": 3, "session_end": 1, "session_ready": 1, "tts_text": 1, "vad": 2}`
- 时间轴记录类型：`{"session_start": 1, "decision": 87, "frame": 271, "vad": 2, "state_update": 6, "asr_partial": 7, "agent_turn_start": 1, "llm_token": 3, "tts_text": 1, "llm_done": 1, "playback_event": 2, "agent_turn_end": 1, "client_event": 1, "asr_committed": 1, "session_close": 1, "session_end": 1}`

## 时间轴对齐核对

> 说明：P7.0 只要求时间轴记录齐全并如实报数；150ms 对齐门禁属 P7.1。本次偏差见下表。

> 时间轴：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-real-20270101-115547/timeline.jsonl`；记录数：387；总体：**未通过**

| 检查项 | 结果 | 说明 |
|---|---|---|
| timeline_integrity | 通过 | ok |
| vad_asr_end | 未通过 | n=1，最大偏差 296ms，阈值 150ms |
| decision_audio_lag | 通过 | n=1，最大 tick 延迟 61ms，阈值 150ms |
| playback_order | 通过 | tts_text=1，配到 playback=1，违规=0 |
| playback_position | 不适用 | 无服务端 TTS chunk 或客户端未上报 position_ms（P7.0 浏览器 SpeechSynthesis 无精确播放位置；P7.1 服务端 TTS 再校） |

## 违规明细

- [vad_asr_end] {"kind": "end_mismatch", "vad_event_t_ms": 10317, "asr_last_word_end_ms": 10021, "deviation_ms": 296}

## 口径

- VAD speech_end 用 `event_t_ms`（真实声学边界），ASR 用 committed 最后词 `end_ms`；阈值 150ms。
- 决策 tick 偏差 = `decision.t_ms - audio_event_detect_t_ms`（事件被检测到之后多久做出响应型决策）；阈值 150ms。
- 播放顺序：`tts_text` 之后必须有 `playback_event`（started→ended/stopped）；被取消段允许缺 ended。
- 播放位置：仅服务端 TTS（tts_chunk）且有客户端 `position_ms` 时检查（100ms）；P7.0 浏览器 SpeechSynthesis 记“不适用”。


## 关键结果

```json
{
  "committed_text": "He hoped there would be stew for dinner, turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick, peppered flour-fatten sauce.",
  "n_words": 28,
  "words_sample": [
    {
      "text": "He",
      "start_ms": 141,
      "end_ms": 781,
      "prob": 0.879
    },
    {
      "text": "hoped",
      "start_ms": 781,
      "end_ms": 1081,
      "prob": 0.996
    },
    {
      "text": "there",
      "start_ms": 1081,
      "end_ms": 1261,
      "prob": 0.9897
    },
    {
      "text": "would",
      "start_ms": 1261,
      "end_ms": 1401,
      "prob": 0.9918
    },
    {
      "text": "be",
      "start_ms": 1401,
      "end_ms": 1601,
      "prob": 0.9928
    }
  ],
  "tts_texts": [
    "Okay."
  ],
  "log_hash": "96e9a7292660774ac77a40193f615f0659e1818b44ece265a3a7dd6da87b8889",
  "n_binary_messages": 0
}
```
