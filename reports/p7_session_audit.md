# P7 会话审计（时间轴 / 决策 / 回合 / AEC / 取消路径）

> 生成：2027-01-01T14:18:28Z；范围：`/home/frankli/dsh-workspace/.cache/p7/sessions/smoke-*`（latest_per_scenario=True）；会话数：8；**总体：通过**
> 说明：默认只审计 `smoke-*` 自动会话（不读人工录音/人工验收记录）；审计只写会话 id/hash/计数与错误，不输出转写文本。

| 场景 | session_id | mode/tts | 记录 | 决策 | 回合 | bargein | 护栏 | 时间轴 | 错误 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke-aec_check | smoke-aec_check-20270101-220821 | duplex/browser | 43 | 0 | 0 | 0 | 0 | 通过 | 0 | 通过 |
| smoke-aec_echo | smoke-aec_echo-20270101-220822 | duplex/browser | 43 | 0 | 0 | 0 | 0 | 通过 | 0 | 通过 |
| smoke-duplex_cancel | smoke-duplex_cancel-20270101-220814 | duplex/browser | 90 | 21 | 1 | 1 | 0 | 通过 | 0 | 通过 |
| smoke-llm_local | smoke-llm_local-20270101-220842 | ptt/browser | 50 | 6 | 1 | 0 | 0 | 通过 | 0 | 通过 |
| smoke-multi_turn | smoke-multi_turn-20270101-220817 | duplex/browser | 161 | 27 | 3 | 0 | 0 | 通过 | 0 | 通过 |
| smoke-real | smoke-real-20270101-220827 | ptt/browser | 386 | 86 | 1 | 0 | 0 | 通过 | 0 | 通过 |
| smoke-stub_ptt | smoke-stub_ptt-20270101-220811 | ptt/browser | 60 | 10 | 1 | 0 | 0 | 通过 | 0 | 通过 |
| smoke-tts_piper | smoke-tts_piper-20270101-220823 | ptt/piper | 174 | 18 | 1 | 0 | 0 | 通过 | 0 | 通过 |

## 检查项

- `seq/t_ms` 单调与 `session_end.log_hash` 可复算；session_start 必填字段/`ir_version`。
- 决策：在线字段完整（无 gold_action）、state/action 合法、policy 与 session_start 一致、`semantic_state_hash` 可由 `semantic_state` 复算。
- 回合：每个 `agent_turn_start` 有对应 `agent_turn_end` 且状态合法；cancelled 回合有 bargein/llm_cancel 记录。
- AEC：`aec_probe_start` 与 `aec_result` 配对，结果字段合法；policy 触发的 bargein 只在 AEC 通过/已启用时出现。
- 音频/播放记录：VAD 事件合法、ASR 词时间戳合法、playback_event 带 turn_id、TTS 分块 n_bytes>0。

## 复现

```bash
PYTHONPATH=.cache/vendor:. python3 -m audit.audio_session \
  --root .cache/p7/sessions --include 'smoke-*' --latest-per-scenario \
  --report reports/p7_session_audit.md --metrics reports/p7_session_audit_metrics.json
# 人工会话（自行决定是否审计；只输出计数/hash/错误，不输出转写文本）：
# python3 -m audit.audio_session --root .cache/p7/sessions --include 'p7-*'
```
