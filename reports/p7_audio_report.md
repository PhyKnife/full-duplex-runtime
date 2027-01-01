# P7.0 语音 I/O 最小闭环报告（无 GPU A 路径）

> 日期：2027-01-01；状态：**P7.0 已实现并冒烟通过**。
> 目标（docs/PLAN.md §3 P7 / docs/P7.md §7）：stub LLM + 浏览器 SpeechSynthesis + Silero VAD + faster-whisper base(CPU) + 桌面 Chrome，验证“能听”、统一时间轴、回放、全双工接口/取消路径；**不据此宣称语义质量或实时门禁达标**。

## 1. 交付物

| 类型 | 文件 |
|---|---|
| 时间轴 | `runtime/audio/timeline.py`（会话时钟、JSONL、seq/t_ms 单调、`log_hash` 可复算） |
| 适配器 | `runtime/audio/adapters.py`（VAD/ASR/LLM/TTS/Transport 接口 + stub + SileroVAD + FasterWhisperASR + StubLLM + StubTTS + 工厂） |
| 在线 IR | `runtime/audio/online_ir.py`（语义状态启发式、决策字段、合法动作/低置信度回退、`speak_without_requires_response` 安全护栏） |
| 全双工会话 | `runtime/audio/session.py`（ptt/duplex 同一状态机、用户/代理独立状态、取消路径、AEC 门控、浏览器/服务端 TTS 双路径、ASR 后台线程） |
| 服务端 | `runtime/audio/server.py`（FastAPI + WebSocket + 静态页 + ticker + 协议） |
| 浏览器客户端 | `web/p7/index.html`、`app.js`、`playback.js`、`capture-worklet.js`（getUserMedia + AudioWorklet 16k PCM16 40ms；SpeechSynthesis 可取消） |
| 对齐/回放 | `tools/align_audio_timeline.py`、`replay/audio_render.py` |
| 冒烟/脚本 | `tools/p7_smoke.py`、`scripts/setup_p7_env.sh`、`scripts/run_p7_demo.sh`、`scripts/run_p7_smoke.sh` |
| 测试 | `tests/test_audio_adapters.py`、`test_audio_timeline.py`、`test_audio_session.py` |
| 冒烟报告 | `reports/p7_smoke_stub_ptt.{md,json}`、`reports/p7_smoke_duplex_cancel.{md,json}`、`reports/p7_smoke_real.{md,json}` |

会话时间轴落在 `.cache/p7/sessions/<session_id>/timeline.jsonl`（不入库；含 `server.log`、`metrics.json`）。

## 2. 协议与实现要点

- 音频：16kHz mono PCM16，40ms/帧（640 samples/1280 bytes）；浏览器采集 AEC/NS/AGC 请求已开启。
- WebSocket 消息：`hello → session_start → session_ready`；二进制音频帧；`audio_end/ptt_up`；`playback_event(started/ended/stopped)`；`bargein/stop`；`session_end`。服务端下发 `vad/asr_partial/asr_committed/decision/llm_token/tts_text/agent_turn_start/agent_turn_end/bargein/tts_cancel/session_end/error`。
- **全双工优先**：`user_speaking` 与 `agent_speaking` 独立；代理说话期间采集/ASR 不停止；决策 tick 120ms 覆盖 listening/ready_to_speak/speaking；`--mode ptt|duplex` 同一状态机（ptt 仅输入模式）。
- **打断取消路径**：策略 `hold`（或客户端停止）→ 清空客户端播放队列（`bargein`/`tts_cancel`）+ 取消 LLM/TTS 流 + 记录 dropped（`llm_cancel`）+ `speaking→interrupted→yielding→listening`。
- **AEC 前置**：`duplex` 且 `--aec-ok` 才允许打断判定；否则 speaking 状态强制继续并在决策中记录 `suppressed_action` / `aec_gate=bargein_suppressed`；ptt 永不自动打断。P7.0 没有回环自动检查（那是 P7.1），这里只落门控与测试。
- **安全护栏**：用户不在说/不需要回应时拒绝 `speak`（回退规则策略，避免抢话）；同一用户话语不重复抢话（按 utterance 序号抑制）。
- **CPU ASR 不阻塞**：faster-whisper 转写在后台线程队列处理（`asr_async`），音频帧/VAD/ticker 保持实时；ASR 800ms preroll 覆盖 VAD 检测延迟。
- **ready 锚点**：VAD `speech_end` 检测时刻与 ASR `committed` 投递时刻更新 ready 窗口锚点，避免 CPU ASR 延迟吃掉接话窗口；声学边界仍用 `event_t_ms` 供对齐。
- **审计**：决策字段与 replay 同口径（`state_before/state_next/action/confidence/latency_budget/policy/ir_version/audio_ts_ms/semantic_state_hash`），另含 `policy_used/fallback_* /suppressed_action/audio_event_*`；会话 `log_hash` 覆盖全部记录可复算。

## 3. 验证结果（2027-01-01，本机 CPU）

### 3.1 单元测试

`PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .` → **107 tests OK**（新增音频相关 25 个）。

### 3.2 端到端冒烟（`RUN_REAL=1 bash scripts/run_p7_smoke.sh`）

| 场景 | 结果 | 耗时 | 时间轴记录 | 关键结果 |
|---|---|---|---|---|
| stub_ptt（stub VAD/ASR/LLM + 浏览器 TTS 协议 + ptt） | **通过** | 1.9s | 60 | committed “你好，请介绍一下你自己。” 10 词；speak 决策（SFT 头，conf 0.9995）；tts_text→playback started/ended→agent_turn_end completed；对齐：VAD/ASR 偏差 0ms、决策 tick 延迟 24ms、播放顺序通过 |
| duplex_cancel（duplex + AEC 通过 + 流式生成中客户端打断） | **通过** | 3.2s | 90 | committed “帮我订一下明天的会议。”；bargein/tts_cancel/llm_cancel/agent_turn_end cancelled；对齐：决策 tick 延迟 108ms、播放顺序通过 |
| real（Silero VAD + faster-whisper base + 样本音频） | **通过** | 14.2s | 387 | committed 28 词（“He hoped there would be stew … sauce.”）；partial 7 次；VAD 2 事件；speak 决策；tts_text “Okay.”→playback ended；对齐：VAD/ASR 词尾偏差 **296ms（>150ms 设计阈值，见限制）**、决策 tick 延迟 61ms、播放顺序通过 |

对应 log_hash：stub_ptt `aad0317e…`、duplex_cancel `5a2827be…`、real `96e9a729…`（完整 64 位见各自 metrics JSON）。`python3 -m replay.audio_render --session <dir> --summary` 可复核哈希与计数。

### 3.3 服务端 HTTP/静态检查

`P7_PORT=8123 bash scripts/run_p7_demo.sh` 启动后：`GET /health` 返回配置（mode/policy/asr/vad/tts）；`GET /`、`/p7/app.js`、`/p7/capture-worklet.js`、`/p7/playback.js` 均 200。

## 4. 对照 P7.0 验收清单

| 验收项（docs/P7.md §7） | 结果 |
|---|---|
| WS 服务 + Web 客户端 + getUserMedia/AudioWorklet 采集 + PCM16 上传 | 已实现；WS/协议/静态页已冒烟（浏览器麦克风需人工在桌面 Chrome 中确认，见限制） |
| VAD + faster-whisper partial/committed 词时间戳 | 通过（real 冒烟：7 次 partial、28 词时间戳） |
| 在线 IR/决策点（规则/SFT 策略）→ 日志 | 通过（stub 10 决策 / duplex 21 / real 87；字段校验通过） |
| 浏览器 TTS 播放 | 通过（协议层 started/ended；真实扬声器需人工确认） |
| `timeline.jsonl` 落盘（frame/vad/asr/decision/playback 等） | 通过（三类场景记录齐全、log_hash 可复算） |
| 基础回放渲染 | `replay/audio_render.py`（文本时间线 + 哈希校验 + 摘要） |
| 全双工接口/取消路径（P7 约定 §1.2） | 适配器接口 + duplex 取消冒烟 + AEC 门控 + 单测覆盖 |

## 5. 限制与未达标项（如实记录）

1. **未做真实桌面 Chrome 人工麦克风/扬声器测试**：本环境无图形浏览器与麦克风；已验证协议、静态资源与脚本化 WebSocket 客户端。需用户在桌面 Chrome 打开 `http://127.0.0.1:8000/` 做一次人工确认（P7.1）。
2. **真实 VAD/ASR 词尾偏差 296ms > 150ms 设计阈值**：Silero 未尾 + faster-whisper word timestamps 偏差；本次不做阈值放宽或口径修改，留 P7.1 处理（如 VAD hangover/尾静音校准、使用 ASR segment 边界或更长 preroll 后复测）。因此 `tools/align_audio_timeline.py` 在 P7.0 仅作诊断报数，**严格对齐门禁属 P7.1**。
3. **浏览器 SpeechSynthesis 无精确播放位置**：`playback_position`（≤100ms）记“不适用”；P7.1 服务端流式 TTS（PCM chunk + 客户端 position）后再校。
4. **SFT 头的中文打断短语**：离线探针显示 speaking 状态下中文短打断（“等等”“不对”）仍判 `speak`，英文 “wait a moment please” 判 `hold`；P7.1 需结合声学/增量 ASR 特征重训或阈值回退。当前取消路径由客户端停止按钮与（英文/其他触发 hold 的）策略 hold 两条路径覆盖。
5. **AEC 回环检查未自动化**：P7.0 仅有 `--aec-ok` 门控与 ptt 默认；回环测试、连接 Android/iPhone 属 P7.1。
6. **CPU faster-whisper 延迟**：base 模型 partial 转写约 0.5–1s 量级，已用后台线程避免阻塞 tick 与采集；实时性与 GPU 上 4B 的延迟门槛不在 P7.0 结论范围。
7. **未实现真实 LLM**（`--llm qwen3-0.6b/4b` 明确报“P7.1/P7.2 实现”）、未实现服务端本地流式 TTS、未做多会话并发/长时间稳定性压测。
8. 样本音频来自 HF `Narsil/asr_dummy`，仅放 `.cache/p7/samples/`（不入库）；Silero/faster-whisper 模型亦在 `.cache/models/`，不入库。

## 6. 复现

```bash
# 1) 依赖 + 模型/样本（首次；可 P7_SKIP_MODELS=1 只装依赖）
bash scripts/setup_p7_env.sh
# 2) 冒烟（stub PTT + duplex 取消；RUN_REAL=1 追加 Silero + faster-whisper）
RUN_REAL=1 bash scripts/run_p7_smoke.sh
# 3) 单测
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
# 4) 启动服务端（桌面 Chrome 打开 http://127.0.0.1:8000/）
bash scripts/run_p7_demo.sh
# 真实组件示例
P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=en bash scripts/run_p7_demo.sh
# 5) 对齐与回放（对某个会话目录）
python3 tools/align_audio_timeline.py --session .cache/p7/sessions/<session_id>
python3 -m replay.audio_render --session .cache/p7/sessions/<session_id>
```

## 7. 下一步（P7.1）

浏览器连续采集/自动 VAD + 真实麦克风人工验收；AEC 回环检查（失败→仅 ptt）；服务端流式 TTS（可取消、位置上报）；真实 SFT 头打断验证与必要重训；150ms 对齐门禁达标；Android Chrome `adb reverse` 适配；之后再开 4090 做 4B（含 P5 LoRA）与 P7.2 门禁。
