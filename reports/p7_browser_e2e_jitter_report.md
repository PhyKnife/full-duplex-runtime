# P7 浏览器伪媒体自动端到端报告（headless Chromium + fake audio）

> 生成：2027-01-02T10:11:48Z；浏览器：161.0.8219.4；Playwright：1.66.1；场景：browser_ptt / browser_aec_duplex / browser_disconnect / browser_pcm_playback / browser_network_drop；**总体：通过**
> 定位：无需人工/真实设备的浏览器链路自动验证；**不替代** P7.1 人工验收与 P7.2 真实设备正式门禁。
> **网络注入（本地模拟，非真实网络）**：浏览器 WebSocket 经 `tools/p8_jitter_proxy.py` 注入单向 delay=50.0ms + jitter=0..30.0ms + 每 2000.0ms 停顿 250.0ms（WebSocket/TCP 不丢消息）；检查项/口径不变，未通过用于量化余量，不作正式门禁结论。

## 限制（务必阅读）

- **本地网络注入（非真实网络）**：浏览器 WebSocket 经 `tools/p8_jitter_proxy.py` 注入单向延迟 50.0ms + 抖动 0..30.0ms + 每 2000.0ms 停顿 250.0ms（WebSocket/TCP 不丢消息）；检查项/口径不变；注入下未通过用于量化余量，不能当作正式门禁结论。
- 本报告是 headless Chromium + 伪麦克风（合成 440Hz WAV）+ 服务端 stub VAD/ASR/LLM 的自动端到端结果；不是真实桌面 Chrome 麦克风/扬声器、安静房间 AEC、Android/iPhone 人工验收。
- 浏览器 AEC 回环检查在伪音频下只验证协议/记录/UI 更新；通过与否不代表真实声学回声消除效果。
- 浏览器以 SpeechSynthesis/TTS 协议自动回执；真实设备播放、停播波形时刻与人工听感仍需 P7.1 人工验收。
- `browser_pcm_playback` 使用服务端 Piper PCM + WebAudio（`ServerPcmPlayer`）；headless Chromium 下仍不是真实扬声器听感/真实网络，`playback_wall`/`playback_gap` 仅作相对比较（含调度/运行时开销）。
- `browser_network_drop` 通过本地代理在 `--net-cut-after-ms`（默认 2500ms）后主动断开 WebSocket（模拟网络中断，非真实网络丢包/断网）；随后手动重连并用新会话跑 1 轮 PTT，验证降级与重连恢复。
- 仍不能替代 P7.1/P7.2 真实设备正式门禁；不得用本报告声明语音 MVP 门禁通过。

## 场景检查

| 场景 | 判定 | 时间轴/审计/对齐 | 检查项 |
|---|---|---|---|
| browser_ptt | 通过 | 通过/通过/通过（含不适用项） | no_page_error=通过；connected=通过；timeline_exists=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；audio_capture_started=通过；heartbeat_kept_alive=通过；vad_events=通过；asr_committed=通过；transcript_visible=通过；assistant_reply_visible=通过；agent_turn_completed=通过 |
| browser_aec_duplex | 通过 | 通过/通过/通过（含不适用项） | no_page_error=通过；connected=通过；timeline_exists=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；mode_duplex=通过；aec_probe_recorded=通过；aec_result_recorded=通过；aec_result_logged=通过；aec_pill_updated=通过 |
| browser_disconnect | 通过 | 通过/通过/通过（含不适用项） | no_page_error=通过；connected=通过；timeline_exists=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；disconnect_hint_shown=通过；playback_queue_cleared_hint=通过；no_auto_retry_hint=通过；stays_disconnected=通过 |
| browser_pcm_playback | 通过 | 通过/通过/通过 | no_page_error=通过；connected=通过；timeline_exists=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；tts_mode_piper=通过；transcript_visible=通过；assistant_reply_visible=通过；tts_text=通过；tts_chunks_present=通过；agent_turn_completed=通过；playback_started_reported=通过；playback_ended_reported=通过；playback_position_pass=通过 |
| browser_network_drop | 通过 | 通过/通过/通过（含不适用项） | no_page_error=通过；connected=通过；timeline_exists=通过；timeline_verified=通过；session_audit_ok=通过；align_not_failed=通过；disconnect_hint_shown=通过；playback_queue_cleared_hint=通过；no_auto_retry_hint=通过；stays_disconnected=通过；manual_reconnect_new_session=通过；recovered_audio_capture_started=通过；recovered_vad_events=通过；recovered_asr_committed=通过；recovered_transcript_visible=通过；recovered_assistant_reply_visible=通过；recovered_agent_turn_completed=通过 |

## 会话明细

| 场景 | session_id | 记录数 | 错误 |
|---|---|---|---|
| browser_ptt | p7-20270102-181057-22190b | 190 |  |
| browser_aec_duplex | p7-20270102-181113-1d5659 | 95 |  |
| browser_disconnect | p7-20270102-181118-7a7a0c | 5 |  |
| browser_pcm_playback | p7-20270102-181126-988cb2 | 231 |  |
| browser_network_drop | p7-20270102-181144-282283 | 103 |  |

## 复现

```bash
bash scripts/run_p7_browser_e2e.sh
# 依赖在 .cache（不入库）：pip install --target .cache/vendor playwright && \
#   PLAYWRIGHT_BROWSERS_PATH=.cache/ms-playwright python3 -m playwright install chromium
```
