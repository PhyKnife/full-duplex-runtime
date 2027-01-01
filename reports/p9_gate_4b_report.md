# P9 产品化门禁报告（真实本地 LLM（transformers）并发自动；非正式门禁）

> 生成：2027-01-01T23:04:25Z；**自动部分：通过**；**语音 MVP 退出判定：阻塞（不宣称通过；需完成阻塞项）**
> 配置：clients=4（并发会话）、turns=2、真实本地 Transformers LLM（model=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 device=cuda dtype=bfloat16）+ stub VAD/ASR + 浏览器 TTS 协议、本地回环网络；耗时 31.3s。

## 限制（务必阅读）

- 本报告为**真实本地 Transformers LLM（transformers）+ stub VAD/ASR + 浏览器 TTS 协议**的并发自动测量；仍不是真实设备或正式门禁（真实设备播放/打断/AEC、网络抖动仍待）。
- 并发/超限/监控用真实本地 4B + stub VAD/ASR + 浏览器 TTS 协议与本地回环网络验证；不代表真实网络条件或真实设备门禁。
- 隐私/安全为仓库级自动检查（模式匹配+git 跟踪文件清单），不代替人工合规评审。
- 延迟拆账为真实 4B 自动基线；真实设备与真实网络抖动仍阻塞。

## 自动门禁判定

| 维度 | 判定 | 检查项 |
|---|---|---|
| 并发会话 | 通过 | no_client_error=通过；all_sessions_returned=通过；unique_session_ids=通过；sessions_have_timeline=通过；all_timelines_verified=通过；all_session_audits_ok=通过；all_align_not_failed=通过；turns_completed=通过；active_sessions_zero=通过；sessions_started_match=通过；sessions_closed_match=通过；no_transport_lost=通过；no_rejections_in_normal_run=通过 |
| 超限保护 | 通过 | no_error=通过；busy_error_received=通过；busy_code_server_busy=通过；first_session_completed=通过；sessions_rejected_counter=通过；sessions_started_one=通过；active_sessions_zero=通过；first_timeline_verified=通过 |
| 监控埋点 | 通过 | metrics_fields_present=通过；metrics_no_transcript_audio_fields=通过；health_compat_fields=通过；metrics_config_echo=通过；metrics_sessions_started=通过；metrics_sessions_closed=通过 |
| 隐私/安全 | 通过 | no_audio_or_model_binaries_tracked=通过；no_cache_or_timeline_tracked=通过；no_secret_values_tracked=通过；server_default_local_bind=通过；online_audio_no_external_cloud=通过 |

## 并发会话明细

| session_id | 记录 | 回合(完成/取消) | 时间轴 | 审计 | 对齐 | 错误 |
|---|---|---|---|---|---|---|
| p9-conc-20270102-070353-c0 | 265 | 2/0 | 通过 | 通过 | 通过（含不适用项） |  |
| p9-conc-20270102-070353-c1 | 266 | 2/0 | 通过 | 通过 | 通过（含不适用项） |  |
| p9-conc-20270102-070353-c2 | 267 | 2/0 | 通过 | 通过 | 通过（含不适用项） |  |
| p9-conc-20270102-070353-c3 | 267 | 2/0 | 通过 | 通过 | 通过（含不适用项） |  |

## 监控埋点（`/metrics`）

```json
{
  "ok": true,
  "service": "full-duplex-p7",
  "uptime_s": 19.3,
  "active_sessions": 0,
  "max_active_sessions": 0,
  "sessions_started": 4,
  "sessions_closed": 4,
  "sessions_rejected": 0,
  "sessions_degraded": 0,
  "transport_lost": 0,
  "close_reasons": {
    "session_end": 4
  },
  "llm_preloaded": true,
  "llm_load_ms": 7092.7,
  "llm_warmup_ms": 488.3,
  "mode": "ptt",
  "policy": "rule",
  "vad": "stub",
  "asr": "stub",
  "tts": "browser",
  "llm": "transformers"
}
```

## GPU 显存采样（nvidia-smi；仅参考）

```json
{
  "before": [
    "NVIDIA GeForce RTX 4090, 2, 24564"
  ],
  "with_llm": [
    "NVIDIA GeForce RTX 4090, 8338, 24564"
  ],
  "after": [
    "NVIDIA GeForce RTX 4090, 2, 24564"
  ]
}
```

## 隐私/安全审核

| 检查 | 判定 | 说明 |
|---|---|---|
| no_audio_or_model_binaries_tracked | 通过 | 已跟踪音频/模型扩展名文件 0 个；非 P3 时机头 .npz 0 个（P3 时机头 npz 4 个：runtime/timing_head/weights_backbone_no-partial.npz, runtime/timing_head/weights_backbone_none.npz, runtime/timing_head/weights_backbone_partial-1word.npz, runtime/timing_head/weights_backbone_v0.1.npz） |
| no_cache_or_timeline_tracked | 通过 | 已跟踪 .cache/时间轴/日志 0 个；.gitignore 覆盖 .cache/ 与 data/derived/：是 |
| no_secret_values_tracked | 通过 | 扫描已跟踪文本文件 261 个；疑似凭据值命中 0 处、敏感文件名 0 个（只报文件/行号，不输出值） |
| server_default_local_bind | 通过 | runtime/audio/server.py 的 --host 默认为 127.0.0.1：是 |
| online_audio_no_external_cloud | 通过 | 在线语音路径文件 12 个；外部 URL/云 API 命中 0 处（离线评估脚本如 P5/P7.2 语义对照需显式 key，不在在线路径） |
| manual_acceptance_record_untouched | 信息项 | 人工验收记录 reports/p7_1_manual_acceptance.md 由用户本地维护；自动审核不读取其内容、不纳入自动提交（当前未提交改动：否） |

## 延迟拆账（真实本地 LLM 自动基线；非真实设备/正式门禁）

| 指标 | n | p50 | p95 | max |
|---|---|---|---|---|
| asr_commit_after_speech_end_detect_ms | 8 | 0.0 | 0.0 | 0.0 |
| asr_commit_after_speech_end_event_ms | 8 | 245.0 | 254.9 | 258.0 |
| decision_to_turn_start_ms | 8 | 0.0 | 0.0 | 0.0 |
| first_audio_after_speech_end_event_ms | 8 | 993.5 | 1081.8 | 1086.0 |
| first_audio_after_speech_end_event_ms_after_first_turn_ms | 4 | 976.0 | 1054.8 | 1061.0 |
| first_tts_text_ms | 8 | 715.5 | 758.9 | 761.0 |
| first_tts_text_ms_after_first_turn_ms | 4 | 710.0 | 759.5 | 761.0 |
| playback_started_ms | 8 | 721.0 | 766.5 | 770.0 |
| speech_end_to_speak_decision_detect_ms | 8 | 20.5 | 75.1 | 79.0 |
| speech_end_to_speak_decision_event_ms | 8 | 267.5 | 327.3 | 328.0 |
| ttft_ms | 8 | 241.5 | 277.1 | 281.0 |
| ttft_ms_after_first_turn_ms | 4 | 225.5 | 278.6 | 281.0 |
| ttft_ms_first_turn_ms | 4 | 241.5 | 268.9 | 270.0 |
| turn_duration_ms | 8 | 4847.5 | 4894.8 | 4899.0 |
| turn_duration_ms_after_first_turn_ms | 4 | 4804.0 | 4818.1 | 4820.0 |

## 阻塞项（语音 MVP 退出未完成，不伪造成通过）

- P7.1 人工/设备验收（桌面 Chrome 真实麦克风/扬声器、安静房间 AEC 回环、Android/iPhone）未完成。
- P7.2 真实设备正式门禁与更多样本未完成（不得用 stub/模拟数字代替）。
- 真实网络抖动/丢包测量与 WebRTC/Opus 评估延后（需真实设备与网络样本）。
- 公网部署/隐私合规人工评审未做（本审核仅仓库级自动检查）。

> 已完成的自动补测：真实 4B 并发/超限/监控门禁通过（本报告）；P5 LoRA 服务端 smoke 2027-01-01 通过；真实 4B P8 模拟用户门禁见 `reports/p8_gate_4b_report.md`。仍不等于真实设备正式门禁。

## 复现

```bash
bash scripts/run_p9_gate.sh
bash scripts/run_p8_gate.sh
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
```
