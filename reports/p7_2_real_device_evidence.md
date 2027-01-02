# P7.2 真实设备证据汇总（P7.1 人工验收会话；**非正式门禁**）

> 日期：2027-01-02；数据来源：`.cache/p7/sessions/`（本地保留，不入库）。
> 指标由 `tools/p7_latency_report.py` 与 `tools/align_audio_timeline.py` 计算，原始数据见
> `reports/p7_2_real_device_evidence_metrics.json`（延迟拆账）与
> `reports/p7_2_real_device_evidence_sessions.json`（逐会话 UA/组件/对齐/审计/AEC）。
>
> **边界（不要当正式门禁）**：以下为 P7.1 人工验收的真实设备会话（桌面 Windows Chrome 真实麦克风/扬声器、
> 华为平板 Android/HarmonyOS Chrome），但 **LLM 全部为 stub**；VAD/ASR 仅在 Case C/D 是真实组件
> （Silero + faster-whisper base，CPU），Case E/F 为 stub；只有 5 个会话、17 个回合。
> P7.2 正式门禁仍需要 **4090 Qwen3-4B + 真实 VAD/ASR + 真实设备**的组合、更多样本与真实网络环境。
> iPhone（Case G）由用户决定跳过（未测，不计通过）。

## 1. 会话清单

| Case | session_id | 设备/浏览器（UA） | mode | vad / asr / llm / tts | 回合 | AEC 回环 | align 结果 | 审计 |
|---|---|---|---|---|---|---|---|---|
| C | `p7-20270102-151802-2ed4f2` | 桌面 Windows Chrome 159（真实麦克风/扬声器） | ptt | silero / faster-whisper-base / stub / browser | 2 | — | 通过（含不适用项）：`vad_asr_end` 12ms(n=2)、`decision_audio_lag` 0ms(n=2)、`playback_order` 5/5、`playback_position` 不适用 | 0 error |
| D | `p7-20270102-161649-697313` | 同上 | duplex | silero / faster-whisper-base / stub / browser | 7 | passed（corr 0.0176、lag 83.6ms、echo_ratio 0.0038、bargein_allowed=true） | 通过（含不适用项）：28ms(n=8)、101ms(n=7)、18/18、N/A | 0 error |
| D 附和复测 | `p7-20270102-162513-e4b76b` | 同上 | duplex | silero / faster-whisper-base / stub / browser | 2 | passed（corr 0.0113、lag 69.6ms、echo_ratio 0.0102、bargein_allowed=true） | 通过（含不适用项）：20ms(n=5)、69ms(n=2)、6/6、N/A | 0 error |
| E | `p7-20270102-163910-e7e385` | 同上 | ptt | stub / stub / stub / piper（服务端 PCM） | 3 | — | **通过（`--strict`）**：0ms(n=3)、0ms(n=3)、6/6、`playback_position` n=2 最大 0ms | 0 error |
| F | `p7-20270102-165633-3ac309` | HUAWEI MatePad 11.5''S / HarmonyOS 4.2.0.166 / Android 12 / Chrome 109.0.5414.118 | ptt | stub / stub / stub / browser | 3 | — | 通过（含不适用项）：0ms(n=3)、7ms(n=3)、12/12、N/A | 0 error |

未纳入的历史会话：Case D 修复前的 `153459-f7ef62`、`154754-612c8b`、`160817-f45073`（问题与修复记录见
`reports/p7_audio_report.md` §19–§22）；Case B 是 stub 全链路（未纳入本证据）。

## 2. 延迟拆账（跨 5 会话；服务端观测口径）

| 指标 | n | p50 (ms) | p95 (ms) | min | max | 说明 |
|---|---|---|---|---|---|---|
| agent_turn_start → 首 `playback_event started` | 17 | 990.0 | 1992.6 | 292.0 | 2031.0 | 首音频（服务端观测，含 LLM/TTS） |
| VAD speech_end event_t（音频采样时钟）→ 首 playback started | 17 | 2588.0 | 4254.0 | 319.0 | 4566.0 | **仅音频时钟口径**：跨时钟相减，duplex 采样时钟/墙钟漂移下会高估，**勿作墙钟延迟结论**（墙钟见 §2.1） |
| VAD speech_end 检测 → ASR committed | 21 | 764.0 | 3024.0 | 0.0 | 4189.0 | 真实 faster-whisper base（CPU）延迟为主 |
| agent_turn_start → 首 `llm_token`（TTFT） | 17 | 122.0 | 123.0 | 121.0 | 123.0 | **stub LLM**，不代表 4B |
| agent_turn_start → 首 `tts_text` | 17 | 771.0 | 1727.4 | 122.0 | 1989.0 | stub 文本分句延迟 |
| agent_turn_start → 首服务端 TTS chunk（Piper） | 3 | 318.0 | 1308.9 | 289.0 | 1419.0 | 冷启动含模型加载 |
| 用户开口（VAD speech_start 检测）→ bargein/hold | 3 | 401.0 | 412.7 | 359.0 | 414.0 | 真实设备 duplex；其中 1 次为已修复的“嗯嗯嗯”误触发（仅作时延观测） |
| hold 决策 → 客户端 `stopped` 上报 | 3 | 5.0 | 6.0 | 5.0 | 6.0 | 服务端接收时间差；客户端实际可闻停播延迟未精确测量 |
| 用户开口（VAD 检测）→ 客户端 `stopped` 上报 | 3 | 406.0 | 417.7 | 365.0 | 419.0 | = 让出判定 + 停播上报 |

补充：Case E（Piper 服务端 TTS）t1 音频 3645.6ms、`playback_event started→ended` 3876ms；t3 3668.8ms/3993ms；
`ended position_ms` 3646/3669（偏差 0.4/0.2ms），`playback_position` 通过（n=2 最大 0ms）。

### 2.1 墙钟口径首音频延迟（以此为准）

数据文件：`reports/p7_2_real_device_evidence_wall_metrics.json`（逐会话明细）与 `reports/p7_2_real_device_evidence_metrics.json` 的 `speech_end_detect_to_first_audio_ms` / `ptt_release_to_first_audio_ms` 指标（定义：VAD speech_end `detect_t`（duplex 已含约 300ms 结束静默）或 PTT `audio_end` 释放时刻（墙钟）→ 首个 `playback_event started`；`tools/p7_latency_report.py` 已内置墙钟口径指标）。

| 指标 | n | p50 (ms) | p95 (ms) | min | max |
|---|---|---|---|---|---|
| VAD 说完检测（墙钟）→ 首音频 | 17 | **1844** | **3074** | 292 | 3382 |
| PTT：用户释放（`audio_end`）→ 首音频 | 7 | 1170 | 3202 | 292 | 3382 |
| Duplex：VAD 说完检测 → 首音频 | 9 | 2268 | 2787 | 1327 | 2997 |

- Duplex 的 `detect_t` 已含约 300ms 尾静默，故“用户实际停说→首音频”约 p50 2568ms / p95 3087ms。
- PTT 的 `audio_end` 即释放时刻；7 次中含 Case C 早期配置（`asr_partial_ms=600`）的 2782/3382ms 与 Case E 首轮 Piper 冷加载 1423ms。
- 与 P7 暂定合计目标 1.5–2.0s 对照：**p95 与 duplex 仍高于目标**；PTT p50 在目标内、p95 偏高。延迟来源：ASR 收尾（detect→committed 墙钟 p50 764ms/p95 3024ms，含 600ms partial 旧配置样本；当前默认 1500ms 下 D 会话约 0.6–1.2s）+ 首句 LLM/TTS 启动（agent_turn_start→首音频 p50 990ms/p95 1992.6ms）+ VAD 尾静默（duplex ~300ms）。
- `tools/p7_latency_report.py` 的 `*_after_speech_end_event_ms` / `first_audio_after_speech_end_event_ms` 用 `event_t_ms`（音频采样时钟）与墙钟事件相减；duplex 采样时钟/墙钟漂移（本批可达约 1.6s 瞬态）会明显高估，**不能直接当墙钟延迟**（已在工具说明补充警告）。

## 3. 结论与仍缺（P7.2 正式门禁）

**已覆盖的真实设备证据**
- 真实设备采集/播放/PTT：桌面 Windows Chrome（真实麦克风/扬声器）与 Android/HarmonyOS Chrome 均通过；
  PTT 3–7 轮无串话/重复（Case C/D/F）。
- 真实设备 duplex + 静音房间 AEC 回环：2 次 `aec_result passed=true`（corr 0.0176/0.0113、echo_ratio
  0.0038/0.0102），通过后 `bargein_allowed=true`；持续非附和打断（有声 640ms）与短附和“嗯嗯/好的”
  不打断、不回复均验证（Case D `161649`/`e4b76b`）。
- 真实设备服务端 Piper 播放与位置对齐：`playback_position` 通过（0ms，n=2，停止回合按口径跳过）。
- 真实设备对齐复核：5 个会话 align 全部通过（C/D 为真实 VAD/ASR；E `--strict` 通过；F 含不适用项）。

**仍缺（不能宣称 P7.2 通过）**
1. **4090 Qwen3-4B（可选 P5 LoRA）+ 真实 VAD/ASR + 真实设备的组合端到端会话**：当前 4B 自动会话用
   stub VAD/ASR + 模拟客户端；真实设备会话的 LLM 是 stub。
2. **更多样本**：仅 5 会话/17 回合（<20 的约定内不作架构/门禁统计结论），需要真实 4B+真机的
   p50/p95 延迟拆账、打断响应、误打断率等 N 次样本。
3. **首音频合计延迟未达标（如实记录；墙钟口径）**：VAD 说完检测→首音频 p50 1844ms / p95 3074ms（n=17；
   PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默），
   高于 P7 暂定合计目标 1.5–2.0s（尤其 p95/duplex）；来源为 ASR 收尾（含 partial 队列/committed 转写）
   与首句 LLM/TTS 启动，不能只归因于 CPU ASR。需在 4090/GPU ASR + 4B + 真机或链路优化后复测并如实给数
   （不得改门禁口径掩盖）。`event_t_ms` 口径 p50 2588/p95 4254ms 受采样时钟漂移影响，不作墙钟结论。
4. 真实网络抖动/SSH 隧道/公网环境、WebRTC/Opus 未测。
5. iPhone Safari（Case G）由用户决定跳过（未测，不计通过）。
6. 4090 费用/时长未填 `reports/demo_budget.md`；真机上 P5 LoRA 未测。

## 4. 复现

```bash
PYTHONPATH=.cache/vendor:. python3 tools/p7_latency_report.py \
  --session .cache/p7/sessions/p7-20270102-151802-2ed4f2 \
  --session .cache/p7/sessions/p7-20270102-161649-697313 \
  --session .cache/p7/sessions/p7-20270102-162513-e4b76b \
  --session .cache/p7/sessions/p7-20270102-163910-e7e385 \
  --session .cache/p7/sessions/p7-20270102-165633-3ac309 \
  --metrics reports/p7_2_real_device_evidence_metrics.json

PYTHONPATH=.cache/vendor:. python3 tools/align_audio_timeline.py \
  --session .cache/p7/sessions/<session_id> [--strict]
```
