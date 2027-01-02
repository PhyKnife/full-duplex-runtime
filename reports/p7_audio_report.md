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

## 8. P7.1 无需人工/设备/GPU 配合的部分（2027-01-01 追加）

> 范围：只做可脚本化验收/离线验证的部分；真实桌面 Chrome 麦克风/扬声器、安静房间 AEC 回环、Android/iPhone 设备验收仍单列（见 §8.4）。

### 8.1 150ms 对齐门禁达标（VAD 能量尾段 + 真实样本复测）

- 修复：`SileroVAD` 结束边界改用“Silero 概率 ≥ 阈值 **且** 帧 RMS ≥ `energy_floor=0.015`”的最后一块，过滤呼吸/混响尾音导致 speech_end 晚于 ASR 词尾的问题（`runtime/audio/adapters.py`）。
- 样本离线复测（Silero + faster-whisper base，16k）：VAD end − ASR 最后词 end 偏差 = 样本 `asr_dummy` **20ms**、`2.flac` **−40ms**、`3.flac` **−44ms**（均 ≤150ms；修复前样本 1 为 276ms）。
- 真实冒烟（`reports/p7_smoke_real.md`）：`vad_asr_end` **40ms**、`decision_audio_lag` **29ms**、`playback_order` 通过；时间轴 `log_hash` 可复算。严格对齐门禁在服务端 TTS 场景见 §8.3（`tts_piper` 全项通过）。
- 说明：带 `sustained_user_speech` 护栏的让出决策按设计延迟到阈值后，不属于“边界事件后的立即响应”，对齐核对显式跳过该类决策并记录口径。

### 8.2 连续多轮与打断护栏

- 连续多轮：新增 `multi_turn` 冒烟（duplex + AEC 通过 + 3 轮 stub ASR/SFT 头/浏览器 TTS 协议）→ **通过**；3 轮各 1 次 committed/spoken/tts/completed，无重复抢话，时间轴 161 条记录、`log_hash` 可复算、对齐通过（`reports/p7_smoke_multi_turn.md`）。
- 中文打断护栏：新增 `--bargein-min-user-ms`（默认 600ms）；duplex+AEC 通过且用户**持续非附和**说话超过阈值时，即使 SFT 头判 `speak` 也回退 `hold` 并记录 `fallback_reason=sustained_user_speech`/`yield_guard=true`；附和（“嗯嗯”）不打断代理。单测覆盖中文持续说话触发让出、附和保持说话。
- 背景：SFT 头离线探针在 speaking 状态对中文短打断（“等等”“不对”）仍判 `speak`，对英文 “wait a moment please” 判 `hold`（P7.0 已知限制）；护栏保证中文场景也能在 duplex+AEC 下让出，同时不改变 GRPO 头不进在线路径的约定。

### 8.3 AEC 回环检查与服务端流式 TTS

- **AEC 回环检查**：新增 `runtime/audio/aec.py`（参考音 vs 麦克风的归一化互相关 + 回采能量比）；判定 `corr_max ≥ 0.5 且 echo_ratio ≥ 0.2` 为检测到回声（失败）→ 保持 `bargein_allowed=false`；否则通过 → duplex 启用打断判定。
  - 会话协议：`aec_check_start` → 服务端下发 `aec_probe`（440Hz、1.5s、amp 0.25）→ 客户端播放参考音并持续上传麦克风 → `aec_check_end` → `aec_result`（含 `passed/corr_max/lag_ms/echo_ratio/bargein_allowed`）。检查期间不喂 VAD/ASR，避免把系统自己的声音当用户。
  - 浏览器：`web/p7` 新增“AEC 回环检查”按钮（WebAudio 播放参考音 + AudioWorklet 采集，实测需桌面 Chrome/安静房间）。
  - 冒烟：`aec_check`（静音麦克风）通过并启用 bargein（corr 0.0 / ratio 0.0）；`aec_echo`（仿真完整回采）失败并保持禁用（corr 1.0 / ratio 1.0）。见 `reports/p7_smoke_aec_check.md`、`reports/p7_smoke_aec_echo.md`。
- **服务端流式 TTS（Piper）**：
  - 依赖与许可：`piper-tts==1.2.0`（MIT；**新版 1.9.x 为 GPL-3.0-or-later，已刻意避开**）+ `piper-phonemize==1.1.0`（MIT）；声音 `en_US-ljspeech-high`（模型卡：LJSpeech public domain，HF `rhasspy/piper-voices` 仓库 license: MIT）。模型约 114MB，只放 `.cache/models/piper/`（不入库）；中文声音（如 zh_CN-huayan）模型卡 License Unknown，**未下载**，分发/商用前需用户确认。
  - 实现：`PiperTTS`（22.05k→16k 重采样、40ms PCM16 分块、`turn_id` 取消）；会话 `tts_mode=piper` 时 `tts_text` 为显示文本、音频走二进制帧；`llm_done`/`tts_done` 标记整轮文本/分块完成；**整轮等待客户端 `playback_event ended` 后才结束代理回合**；客户端 `ServerPcmPlayer`（WebAudio 队列、立即停播、上报 `position_ms`）。
  - 冒烟 `tts_piper`：**通过**；2 个 `tts_text`、94 个二进制分块、119,632 bytes = 3,738ms 音频；`playback_position` 偏差 **0ms**（阈值 100ms），**对齐核对全项通过**（`reports/p7_smoke_tts_piper.md`）。浏览器 SpeechSynthesis 仍保留为默认兜底（无精确播放位置，`playback_position` 不适用）。
- 新增/修改单测：`tests/test_audio_aec.py`、`tests/test_audio_tts.py`、中文护栏用例；全仓 **120 项单测通过**（音频相关 38 项）。

### 8.4 仍需人工/设备（未做，阻塞）

| 项 | 原因/验收方式 |
|---|---|
| 桌面 Chrome 真实麦克风/扬声器人工验收（能听、3+ 轮对话、打断停播） | 本环境无 GUI/麦克风；运行 `bash scripts/run_p7_demo.sh` 后人工确认 |
| 真实 AEC 回环检查（安静房间、浏览器 AEC 生效） | 代码/按钮/协议已就绪，需真实设备点“AEC 回环检查”并看 `aec_result` |
| Android Chrome `adb reverse`、iPhone Safari（HTTPS/手势） | 需真实设备；本机无 adb/设备 |
| 真实 4B（含 P5 LoRA）与 P7.2 延迟/对齐门禁数字 | 需租用 4090（用户决定）；P7.1 本机只验证逻辑/协议/时间轴 |
| 可选 Qwen3-0.6B CPU LLM 适配 | 非必须（P7.1 允许 stub）；未实施，避免无 GPU 下的长耗时演示 |

### 8.5 复现

```bash
bash scripts/setup_p7_env.sh            # 依赖 + faster-whisper base + Piper 声音（均在 .cache）
RUN_REAL=1 bash scripts/run_p7_smoke.sh # stub_ptt/duplex_cancel/multi_turn/aec_check/aec_echo/tts_piper/real
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
P7_MODE=duplex P7_AEC_CHECK=1 bash scripts/run_p7_demo.sh          # 浏览器手动 AEC 回环检查（默认浏览器 TTS）
P7_TTS=piper bash scripts/run_p7_demo.sh                            # 服务端 Piper TTS + WebAudio 播放
```

## 9. P7.2 准备（无需 GPU，2027-01-01 追加；不改变 P7.1 人工验收计划）

- 延迟拆账：`tools/p7_latency_report.py`（会话时间轴 → ASR commit/说完→speak 决策/TTFT/首 TTS 块/首播放/打断延迟的 p50/p95）与 `scripts/run_p7_latency.sh`；CPU/stub 基线输出 `reports/p7_latency_cpu_report.md` / `reports/p7_latency_cpu_metrics.json`（8 个 smoke 场景，含 `real` CPU ASR、`tts_piper` CPU TTS、`llm_local` tiny；**不是 4090 正式门禁数字**）。
- 本地 LLM 适配器：`runtime/audio/llm_transformers.py`（本地 HuggingFace Transformers 流式生成，后台线程 + asyncio 队列，`turn_id` 取消；支持 `--llm qwen3-4b|qwen3-0.6b|transformers`、`--llm-model/--llm-device/--llm-dtype/--llm-max-new-tokens`；4090 用 `cuda/bfloat16`，本机 tiny 验证接口）。`llm_local` 冒烟使用 `tiny_qwen3`（随机权重，只验接口/取消/服务端集成，不具语义质量）；4B 在 4090 用同一场景及 `scripts/run_p7_4b_measure.sh`。
- P7.2 4090 runbook：`docs/P7_2_RUNBOOK.md`（依赖/模型、4B 自动 smoke、延迟拆账、手动演示/SSH 隧道、门禁记录与回滚提醒）；P5 LoRA 尚未接入 P7.2 LLM（先基座 4B）。
- 单测：新增 `tests/test_p7_latency.py`（5 项）与 `tests/test_audio_llm.py`（4 项）；全仓 **129 项**通过；`RUN_REAL=1 bash scripts/run_p7_smoke.sh` 8 场景通过（新增 `llm_local` tiny）。
- 未改动 P7.1 人工验收计划：`docs/P7_1_MANUAL_ACCEPTANCE.md` 与记录模板保持原样，`p71-manual` 仍阻塞；P7.2 正式延迟/对齐门禁数字待 4090 与真实设备。

## 10. P7 会话审计与 4090 一键测量（2027-01-01 追加）

- 会话审计：`audit/audio_session.py` + `scripts/run_p7_audit.sh`；默认审计最新 `smoke-*` 时间轴（不读人工录音/不输出转写文本），检查 `log_hash` 复算、在线决策字段（无 gold_action）/`semantic_state_hash`、回合 start/end 配对、AEC probe/result 配对、policy bargein 的 AEC 门控、cancelled 回合取消记录、播放事件 turn_id 等。8 个自动会话全部通过；结果 `reports/p7_session_audit.md`。
- 4090 一键：`scripts/run_p7_gpu.sh`（依赖/模型检查→3 次 `llm_local` 4B 冒烟→延迟拆账→push）；`docs/HANDOFF.md` 已加云主机 P7.2 测量指令；`docs/P7_2_RUNBOOK.md` 已补充。**脚本未在 GPU 上验证**；4B 正式数字仍待 4090 运行后填写。

## 11. 4090 Qwen3-4B 自动测量（冷+热，2027-01-01 追加；自动协议，不是完整 P7.2 门禁）

- 来源：`reports/p7_smoke_llm_4b_1..3.{md,json}`（3 会话 × 2 轮）、`reports/p7_latency_4b_report.md`；4090，本地 Qwen3-4B bfloat16；`llm_local`：stub VAD/ASR + 浏览器 TTS 协议。
- 结果：3/3 会话 **通过**；每会话 2 轮均完成，回复均为正确文本 “The capital of France is Paris.”（7 个 token）；时间轴/对齐通过（`playback_position` 不适用——浏览器 TTS 协议）。
- **热态（模型已加载，第 2 轮，n=3）**：TTFT p50 **61ms** / p95 **61ms**；首 `tts_text` p50 342 / p95 351ms；`playback_started` p50 350 / p95 361ms；`first_audio_after_speech_end_event_ms` p50 634 / p95 647ms；`turn_duration_ms` p50 350 / p95 361ms。
- **冷启动（第 1 轮，n=3）**：TTFT p50 **7203ms** / p95 **7253ms**；模型加载/冷启动时间约 **7.1s**（首轮 TTFT − 热 TTFT），需在服务启动时预加载或作为启动开销单列，不能算进交互 TTFT。
- 边界：以上是 4B 推理 + 服务端协议的自动测量；ASR/VAD 为 stub、playback 为脚本立即回执，真实麦克风/扬声器、打断/AEC、更多样本与人工验收仍待做；P5 LoRA 未接入 P7.2 4B。热 TTFT 61ms 在短提示 n=3 下达 P7.md §5 的 ≤300ms 设计目标初值，但**不据此宣称完整 P7.2 门禁通过**。
- 复测口径：`run_p7_4b_measure.sh` 默认 `P7_LLM_TURNS=2`，延迟报告过滤 `min_turns=2` 且 `llm_contains=Qwen3-4B`；新增 `ttft_ms_first_turn_ms`、`ttft_ms_after_first_turn_ms`、热态首 tts/首音频/回合时长指标。


## 12. 4B 预加载/LoRA 与 Qwen API+4090 语义对照准备（2027-01-01 追加）

- 服务端启动预加载本地 Transformers LLM：`/health` 返回 `llm_preloaded`/`llm_load_ms`；模型加载不再计入首轮 TTFT；需 4090 用新版 `bash scripts/run_p7_gpu.sh` 复测（预期首轮 TTFT=热态，加载耗时见 `server_health.llm_load_ms`）。
- `--llm-adapter` 支持加载 P5 LoRA（`P7_LLM_ADAPTER`）；tiny LoRA 单测通过；P5 `.cache/p5/lora_adapter.pt` 在 4090 上的真实推理仍待验证。
- 新增 `tools/run_p7_semantic_eval.py` / `scripts/run_p7_semantic_eval.sh`：4090 本地 4B（可 +P5 LoRA）生成 + Qwen API 裁判/云端参考，20 条合成 prompts；需 `DASHSCOPE_API_KEY`，仅离线方向性对照，不进入在线路径、不作本地门禁。

## 13. 4090 4B 启动预加载 + warmup 结果（2027-01-01 追加）

- 3 会话 × 2 轮（4090, Qwen3-4B bfloat16）全部通过；回复正确 “The capital of France is Paris.”（7 token）；对齐/时间轴通过。
- 服务端启动预加载（`/health.llm_load_ms`）：**p50 6706ms / p95 6748ms**；启动 warmup（`/health.llm_warmup_ms`）：**p50 431ms / p95 435ms**；两者都在会话开始前完成，不计入 TTFT（启动总计约 7.1s）。
- **首轮 TTFT p50 72ms / p95 73ms**（67–73ms）；**第 2 轮热 TTFT p50 60ms / p95 62ms**（59–62ms）；首轮/热态首 `tts_text` p50 370/349ms，首轮/热态首音频 p50 662/640ms，回合时长 p50 375/355ms。
- 结论：预加载 + warmup 把模型加载与首轮一次性 kernel 开销移出交互 TTFT；短提示 n=3 下热/首轮 TTFT 均低于 P7.md §5 的 ≤300ms 设计目标。边界：stub VAD/ASR + 浏览器 TTS 协议；真实设备播放/打断/AEC、更多样本与 P7.2 正式门禁仍待，不据此宣称完整门禁通过。
- 复测：`run_p7_4b_measure.sh` 默认 2 轮 + `--since` 隔离本次运行；`p7_latency_report` 合并 `/health.llm_load_ms`/`llm_warmup_ms` 并输出冷/热指标。

## 14. Qwen API + 4090 语义离线对照结果（2027-01-01 追加）

- 数据：`data/seed/p7_semantic_prompts.jsonl`（20 条合成 prompts，zh/en 各 10；不上传真实录音/会话）；本地生成在 4090；Qwen API 走 token-plan 标准兼容端点（`qwen3.8-max` 云端参考 / `qwen3.8-flash` 裁判）；**仅离线方向性对照，不进入在线路径、不作 P7.2 本地门禁、不替代 P7.1 人工验收**。
- `local_vs_cloud`（本地 4B vs 云端 qwen3.8-max，Qwen 裁判，n=20）：本地 2 胜 / 云端 17 胜 / 平 1 / 未知 0；本地胜率 **0.105 ± 0.138**（95% CI，n=19）。云端模型明显更强；不能用云端结果当本地 4B 达标证明。
- `local_vs_lora`（本地 4B base vs 4B+P5 LoRA，adapter sha256 `e09edc0a…`；Qwen 裁判，n=20）：LoRA 15 胜 / base 1 胜 / 平 4 / 未知 0；LoRA 胜率 **0.938 ± 0.119**（95% CI，n=16）。P5 LoRA 在 4090 本地 4B 上真实推理有效（通过 P5 LoRA loader；服务端 `--llm-adapter` 路径仅 tiny 验证）。
- 限制：裁判与Qwen同厂有偏差风险；合成 prompts 仅 20 条、单次 greedy；结论只作方向性参考，不据此做架构决策；`.cache` 输出与 judge 缓存不入库，key 不落盘。
- 报告：`reports/p7_semantic_cloud_report.md`、`reports/p7_semantic_lora_report.md`（及对应 metrics JSON）；复现：`scripts/run_p7_semantic_eval.sh`（需 4090 + `DASHSCOPE_API_KEY`）。

## 15. 4090 可选补测：扩样本 10 会话 + 服务端 4B+P5 LoRA smoke（2027-01-01 追加；自动协议，非正式门禁）

- 来源：`scripts/run_p7_gpu_extra.sh` 在 4090 运行（批次 `20270101-234843`；Qwen3-4B-Instruct-2507，cuda/bfloat16）；结果 `reports/p7_extra_summary.md`、`reports/p7_extra_smoke_llm_4b_1..10.{md,json}`、`reports/p7_extra_latency_4b_report.md` / `metrics.json`、`reports/p7_extra_smoke_llm_4b_lora.{md,json}`（推送 commit `13e6896`）。
- **A 扩样本**：10 会话 × 2 轮全部通过（10/10；每会话 2 回合 completed，时间轴/对齐检查通过）。启动预加载 `llm_load_ms` p50 6766ms / p95 6892ms（min 6580 / max 6902）；启动 warmup `llm_warmup_ms` p50 449ms / p95 527ms（均不计入 TTFT）。**TTFT p50 70.5ms / p95 75.0ms（n=20）**；首轮 TTFT p50 72ms / p95 75.5ms；热态 TTFT p50 62ms / p95 70ms（n=10）；首音频（声学说完→playback started）p50 652.5 / p95 660.3ms；回合时长 p50 367 / p95 375.3ms。
- **B 服务端 `--llm-adapter` 4B+P5 LoRA smoke**：**通过**（8/8 检查；adapter sha256 前缀 `e09edc0a48b5`；2 轮、14 token，回复 “The capital of France is Paris.”；`llm_preloaded=true`，`llm_load_ms=7099.3ms`、`llm_warmup_ms=509.6ms`）。此前“server `--llm-adapter` 路径仅 tiny 验证”的限制已由本次 4090 smoke 补上（仅证明服务端 LoRA 加载 + 流式 + 回合/取消协议；语义质量仍以离线语义对照与真实设备评估为准）。
- **限制**：可选自动补测（stub VAD/ASR + 浏览器 TTS 协议），**不替代** P7.1 人工/设备验收与 P7.2 真实设备正式门禁，不作门禁通过结论；10 会话仅扩样本初值；真实设备播放/打断/AEC、Android/iPhone 与更多真实样本仍待；4090 时长/费用由用户记入 `reports/demo_budget.md`。
- **复现**：`bash scripts/run_p7_gpu_extra.sh`（在 4090 主机；产出独立 `reports/p7_extra_*`，不覆盖既有 3 次基线报告）。本次摘要的“成功/失败会话：%d”模板未渲染 bug 已修复并回填为“10 份 smoke 报告（10/10 通过）”。

## 16. 浏览器伪媒体自动端到端（2027-01-02 追加；headless Chromium + fake audio，非人工验收）

- 工具/脚本：`tools/p7_browser_e2e.py`、`scripts/run_p7_browser_e2e.sh`；依赖 Playwright 1.66.1 + Chromium 161.0.8219.4（装在 `.cache/vendor` 与 `.cache/ms-playwright`，**不入库**；Playwright 走清华镜像安装，Chromium 约 132MiB）。
- 场景（3/3 通过，约 24s）：
  - `browser_ptt`：真实浏览器 `getUserMedia(fake)` → AudioWorklet 16k → WebSocket → 服务端 stub VAD/ASR/LLM → 转写/回复/回合完成；并在服务端 `--idle-timeout-s 7` 下静默 9s 仍保持连接（验证客户端 5s 心跳/15s 超时路径不会误断）。
  - `browser_aec_duplex`：duplex 模式点击“AEC 回环检查”，验证 `aec_probe_start`/`aec_result` 记录与 UI 更新（伪音频下通过与否不代表真实声学 AEC 效果）。
  - `browser_disconnect`：终止服务端 → 页面提示“连接已断开…不会自动重试”、清播放队列、保持“未连接”2.5s 无自动重连。
- 每场景时间轴/审计/对齐全部通过；报告 `reports/p7_browser_e2e_report.md` / `reports/p7_browser_e2e_metrics.json`。
- 单测新增 `tests/test_p7_browser_e2e.py`（4 项；完整 E2E 默认 skipped，`RUN_BROWSER_E2E=1` 可触发）；全仓 **173 项（1 skipped）**通过。
- **限制**：headless Chromium + 合成 440Hz 伪麦克风 + stub VAD/ASR/LLM；**不是**真实桌面 Chrome 麦克风/扬声器、安静房间 AEC、Android/iPhone 人工验收；不能替代 P7.1 人工验收与 P7.2 真实设备正式门禁。

## 17. 真实 4B 下的 P8/P9 自动门禁（2027-01-02 追加；4090，自动协议，非正式门禁）

- 来源：4090 运行 `scripts/run_p8_p9_gpu_auto.sh`（推送 commit `5e9c87f`；P8 批次 `20270102-070245`、P9 批次 `20270102-070353`；Qwen3-4B-Instruct-2507，cuda/bfloat16；VAD/ASR 仍 stub、TTS 为浏览器协议、模拟客户端瞬时停播；**非真实设备**）。
- **P8 模拟用户门禁（真实 4B，3 场景 × 3 会话，r=3、sim_latency 2 轮）：3/3 场景通过**——接话延迟 p95 505.5ms（≤2000，n=6）；TTFT p95 69.8ms（≤300，n=6；回合内 p50 60.5 / p95 72.0；热态 p50 58.0 / p95 60.7）；打断响应（hold→停播上报）p95 6.0ms（≤200，n=3）；让出判定延迟 p95 555.9ms（≤900，n=3）；抢话率 0/3；误打断率 0/18；各场景时间轴/审计/对齐通过。报告 `reports/p8_gate_4b_report.md` / `reports/p8_gate_4b_metrics.json`（长回复场景单回合最长 5.67s，属 4B 生成耗时）。
- **P9 并发/超限/监控门禁（真实 4B，4 并发会话 × 2 轮）：自动部分通过**——4 会话全部完成且隔离、审计/对齐通过、`active_sessions=0`、`started=closed=4`、`transport_lost=0`；超限保护（`--max-active-sessions 1`）通过；监控/隐私通过；并发下 TTFT p50 241.5ms / p95 277.1ms（n=8，4 并发竞争）；首音频 p50 993.5 / p95 1081.8ms；回合时长 p50 4847.5ms（4B 完整回复）；`nvidia-smi` 显存 `with_llm` 8338 MiB / 24564 MiB（无模型 2 MiB，停服后回到 2 MiB）。报告 `reports/p9_gate_4b_report.md` / `reports/p9_gate_4b_metrics.json`。
- **限制**：仍是自动协议（stub VAD/ASR + 浏览器 TTS 协议 + 模拟客户端瞬时停播）；**不替代** P7.1 人工/设备验收与 P7.2 真实设备正式门禁；并发为本地回环 4 会话，非真实网络/多用户压测；P9 的“语音 MVP 退出”仍阻塞；4090 时长/费用待用户记入 `reports/demo_budget.md`。
- 已顺手修正生成报告里残留的“stub LLM”措辞与 P9 阻塞项（4090 4B 并发自动门禁已完成，不再是待办）。

## 18. 2027-01-02 修复：PTT 多段会话 SileroVAD 时间基准（手动 Case C 发现）

- 现象：用户手动 Case C 会话 `p7-20270102-142647-051bd0` 的 `vad_asr_end` 未通过（n=5，最大偏差 11963ms）。时间轴显示 PTT 松开约 12.2s 后再次按下：VAD 事件 `event_t_ms` 仍停留在累计音频流时间（≈11.5s），而 ASR 词时间戳按会话时钟（≈23.5s）。
- 根因：`SileroVAD` 用累计已处理采样的流时间推进 `event_t_ms`；PTT 松开期间没有音频上传，静默间隔未计入，导致事件时间落后会话时钟（ASR `base_ms` 以段首帧会话时间为基准）。
- 修复：`SileroVAD.flush()`（会话 `on_audio_end`/`ptt_up` 时调用）重置采样流时钟与尾帧缓冲，下一次按下按新的会话时间重新锚定；连续音频流内仍用采样时钟（与 ASR 同基准、不受服务端调度抖动影响）。**未改 150ms 阈值、未改对齐口径。**
- 回归：新增 `tests/test_audio_adapters.py::TestSileroVADClock`（2 项：PTT 静默 12s 后事件时间锚定会话时钟、flush 重置）；`--scenario real` 真 VAD/ASR 冒烟 `vad_asr_end` 40ms（通过）；全仓 175 项（1 skipped）通过。
- 说明：旧会话时间轴是修复前记录，重放 align 仍显示旧偏差；需用新会话复测。若清晰单句仍 >150ms，保留 `session_id` 继续查 VAD 尾部能量/ASR 词尾估计。
- **追加（同日，新会话 `p7-20270102-143341-4198df`）**：`vad_asr_end` 仍失败（n=2，最大偏差 968ms；第二对 112ms 正常）。定位为**首帧懒加载 `SileroVAD` 阻塞事件循环**：`import torch` 实测约 1.06s，导致约 1s 音频被压缩成 12ms 时间戳（首帧 989ms、后续 2077–2089ms 突发）；ASR preroll 以压缩后的帧时间起算段起点、VAD 以流首帧起算，两者锚点差约 1s。
- **修复 2**：新增 `warmup_silero_vad()` 在服务端启动预加载（导入/加载/推理一次）；`make_session` 在建会话时（`session_ready` 之前）为每个会话预加载独立 Silero 模型，首帧不再阻塞。未改 150ms 阈值/对齐口径。真实冒烟首帧时间戳恢复 ~40ms 间隔（82/123/163/204…），`vad_asr_end` 40ms 通过；全仓 175 项（1 skipped）通过。**旧会话时间轴不追溯，需重启服务端后用新会话复测。**
- **复测（用户确认）**：新会话 `p7-20270102-143733-f19efe` 对齐通过（`vad_asr_end` n=2 最大 100ms、`decision_audio_lag` 0ms、`playback_order` 通过）；P7.1 手动 Case C 复测通过，人工验收结论以用户本地记录为准。
- **残余偏差（待用真实音频定位）**：用户两次清晰单句会话 `p7-20270102-143952-90ffad`（221/152ms）与 `p7-20270102-144120-2dba24`（201/208ms）在时钟修复后仍略超 150ms；方向一致为 **VAD 结束边界晚于 ASR 词尾约 150–220ms**，疑为真实麦克风/房间混响尾音或中文词尾估计偏差。已新增调试能力：服务端 `--save-audio` / `run_p7_demo.sh` 的 `P7_SAVE_AUDIO=1` 把麦克风 PCM 存为 `.cache/p7/sessions/<id>/audio.wav`（仅本地、不入库）；`tools/diagnose_vad_asr.py` 离线重算 Silero chunk prob/energy、查看尾部并评估不同 energy_floor 下的偏差。需用 `P7_SAVE_AUDIO=1` 复测一次以定位；**不得改 150ms 阈值**。TTS 样本验证（`smoke-real-20270102-144842`）：floor 0.015→偏差 40ms、0.035→8ms，说明尾部能量门槛敏感但需真实录音确认后再调。
- **带录音复测结果（`p7-20270102-145104-c2952e`，`P7_SAVE_AUDIO=1`）**：对齐**通过**（`vad_asr_end` 135ms ≤150ms；`decision_audio_lag` 41ms；`playback_order` 通过；log_hash `506eb116…`，322 条记录）。诊断：帧到达/采样时钟漂移 -83ms（时钟修复后仍在），尾部 chunk 能量在 VAD end（流内 3584ms）前一直较高（chunk 108–110 能量 0.06–0.11），Whisper base 最后词尾 3460ms（偏差 ~124–135ms）；替换 small 模型词尾 3440ms（更早），beam 1/5、condition 开关均无变化。**全局提高 `energy_floor` 不安全**：离线样本 `2.flac` 在 0.025 时偏差从 40ms 恶化到 392ms。结论：残余 ~150–220ms 主要来自 Whisper 词尾估计偏早（非管线时钟 bug）；VAD 边界有尾部能量支撑。本次达到阈值，可记 Case C 通过（余量 15ms）；继续用 `P7_SAVE_AUDIO=1` 复测并保存失败会话，若再次失败再按真实音频决定是否做尾部边界细化（不改阈值）。
- **再两次失败会话（均带录音）与能量校正修复**：`p7-20270102-150436-299e08`（164/156ms）与 `p7-20270102-150644-8be5c5`（156/142ms）尾部 chunk 显示末词后仍有明显语音能量（0.04–0.45），Whisper base 末词 end 偏早约 140–165ms；三档 floor（0.025/0.035/0.05）仍留 156ms 且全局提高 floor 会损伤离线样本，故**不改 VAD 阈值**。修复：新增 `refine_last_word_end()`——ASR 末词 end 以 20ms 帧 RMS 向后延伸至连续语音能量尾（只延伸不缩短，最多 300ms，门槛 `max(0.015, 2.5*P10)` 噪声自适应）；时间轴 `asr_committed` 增加 `raw_last_word_end_ms` 与 `energy_refined` 供审计。离线回放这两份录音：偏差 164/156ms → **16/4ms**、156/142ms → **4/0ms**；`145104-c2952e` 135→4ms；`--scenario real` 冒烟 `vad_asr_end` 0ms（raw 9928 / refined 9968 = VAD end）。**对齐阈值 150ms 与对齐口径未改**；对齐检查仍能抓时钟/分段错误，但末词 end 与 VAD end 都参考语音能量尾，独立性下降（已在时间轴保留 raw 值）。全仓 **180 项（1 skipped）**通过。需重启服务端后用新会话复测。
- **用户复测确认（`p7-20270102-151802-2ed4f2`）**：对齐**通过**——`vad_asr_end` n=2 最大偏差 **12ms**（阈值 150ms）、`decision_audio_lag` 0ms、`playback_order` 通过；log_hash `02fac3a7e731ce6cc5f9e11e8d718ddf082a220eb359857f237e040f05acd6dd`，512 条记录。时间轴可见能量校正生效：`raw_last_word_end_ms` 2404→2604（VAD end 2604）、21679→21859（VAD end 21847，偏差 12ms）。用户确认 P7.1 手动 Case C 通过；记录仍以用户本地 `reports/p7_1_manual_acceptance.md` 为准。

## 19. 2027-01-02 Case D 真实组件问题修复（VAD 起点能量门槛 / 时钟漂移 / ASR 音频时钟）

- 现象：用户 Case D 会话 `p7-20270102-153459-f7ef62`（duplex + silero-vad + faster-whisper-base）出现大量非用户话语识别与自说自话；AEC 检查通过（`corr_max=0.0341`、`echo_ratio=0.0036`、`bargein_allowed=true`），但时间轴显示 **13 次低能量 `speech_start`**（`energy=0.0005–0.0036`，`prob=0.5–0.75`，几乎静音）→ ASR 对近静音/背景产生幻听文本（如“我看你认识你”“你的功能是什么?”）并循环触发代理回合；双工连续流下帧到达时间相对采样时钟漂移最大约 **-2901ms**，`user_speech_start_ms` 用采样时钟 `event_t` 与墙钟 tick 混用，导致代理一开口约 90ms 后即触发 `sustained_user_speech` bargein。
- 修复：① `SileroVAD.push` 的起点与持续判定统一要求 `prob≥threshold 且 energy≥energy_floor`（低能量近静音不再触发语音段、不再喂 ASR）；② 会话维护与 VAD 同源的音频采样时钟，`user_speech_start_ms` 用当前帧“墙钟−采样时钟”漂移补偿换算到墙钟，护栏时长在漂移下不再被放大；③ 送入 ASR 的帧时间改用同一音频采样时钟（与 VAD 同源），消除长双工会话 VAD/ASR 锚点漂移；④ CPU 演示默认 ASR partial 间隔 600→1500ms（`--asr-partial-ms`/`P7_ASR_PARTIAL_MS`），减少分块转写抢占 CPU。
- 验证：新增“低能量近静音不触发 speech_start”单元测试；全仓 **181 项（1 skipped）**通过；`--scenario real` 真 VAD/ASR 冒烟全项通过（`vad_asr_end`/`decision_audio_lag`/`playback_order`）。
- 说明：该会话 AEC 检查结果仍有效（基于原始麦克风与参考音对比），D3/D4 需重启服务端后用新会话复测；若仍“识别到其他声音”，可能是真实环境声源（他人说话/电视等，VAD 会捕捉），建议安静房间；排查时保留 `P7_SAVE_AUDIO=1`。
- **Case D 第二次会话（`p7-20270102-154754-612c8b`）追加修复（2027-01-02）**：
  - `decision_audio_lag` 未通过（n=11，最大 381ms）：双工音频突发时 WebSocket 收包循环连续处理队列帧，饿死 ticker；修复：收包循环每帧 `await asyncio.sleep(0)` 让出事件循环，默认 tick 120→**100ms**（仍在 P7 设计 100–150ms 范围）。
  - 附和不打断偶发失败（“嗯嗯嗯”约 512ms、“好的”约 448ms 被误断）：护栏原来用墙钟算持续说话时长，而双工时钟漂移（会话音频 167.6s vs 墙钟 162.4s，末段采样时钟领先墙钟约 5.1s）把短附和放大到 >600ms；修复：VAD 适配器 `push(frame, t_ms, audio_t_ms=...)`，Stub/Silero 均用同一音频采样时钟产生 `event_t_ms`（墙钟只作 detect_t），`user_speech_ms` 改为 `_audio_now_ms − speech_start(音频时钟)`。短附和不再误触发；真正持续非附和的音频 ≥600ms 才让出。
  - 时间轴缺 `tts_cancel` 且 `llm_cancel` 判定易混：`_cancel_agent` 现在写 `tts_cancel` 时间轴记录，并在 `bargein`/`tts_cancel` 记录 `llm_in_progress`；`llm_cancel` 仅在 LLM 仍在流式生成时出现（LLM 已 `llm_done`、仅 TTS 播放被打断时不出现，属正常）。
  - 本次会话核对：`vad_asr_end` 通过（n=12，最大 52ms）；4 次 policy bargein 的决策均有 `fallback_reason=sustained_user_speech`（t=8353/18204/53770/62653，其中 53770/62653 是短附和被墙钟漂移误断——已修）；`agent_turn_end` 统计 completed 4 / cancelled(bargein) 4 / stopped(按钮) 3；AEC passed 仍有效。D4“代理说完停下等下一句”为正常轮次等待；若复测仍有非预期中断再查。
  - 验证：全仓 **182 项（1 skipped）**通过；真实冒烟、P8/P9 stub 门禁与浏览器伪媒体 E2E 回归均通过。需重启服务端后重新测试 D3/D4/D5。

## 20. 2027-01-02 Case D 第三次会话（`p7-20270102-160817-f45073`）与三处修复

- 会话配置：duplex + silero-vad-onnx + faster-whisper-base + timing-head-v0.1 + 浏览器 TTS；`P7_AEC_CHECK=1`；AEC 回环检查 `passed=true`（`corr_max=0.017`、`lag_ms=207.2`、`echo_ratio=0.0025`、`bargein_allowed=true`）。log_hash `97d7c2f95148da095925bf748ba9f54b5d454e8f8c5a84e8994e18a0184f9917`，3058 条记录；审计通过（5 回合、1 次 bargein、1 次护栏让出、时间轴校验通过、0 error）。帧到达/采样时钟漂移 -1663ms（音频 80.44s vs 墙钟 78.74s）。
- 对齐结果：`timeline_integrity` 通过、`playback_order` 通过（15/15）、`vad_asr_end` **未通过**（n=8，最大 160ms）、`decision_audio_lag` **未通过**（n=5，最大 632ms）、`playback_position` 不适用（浏览器 SpeechSynthesis）；`--strict` 未通过。
- D3：持续非附和话语在 t=13726 触发 bargein（决策 `speaking→interrupted`、`action=hold`、`fallback_reason=sustained_user_speech`、`yield_guard=true`、`speech_ms=672`），时间轴含 `bargein`、`tts_cancel`、`agent_turn_end=cancelled`；该次 `llm_in_progress=false`（LLM 已 `llm_done`，仅 TTS 播放被取消），因此**没有 `llm_cancel` 属预期**。短附和“嗯”“好的”未触发 bargein（会话仅 1 次 bargein）。
- D4 回复错位（新发现）：3 轮均 `completed`，但回复“慢一拍”——t3（用户说“你的功能是什么?”之后）实际回复的是上一句“好的”（`我听到你说“好的”。`），t4 才回答“你的功能是什麼?”。原因：ASR 尚未 committed 当前话语时，partial 已让策略 `requires_response=true` 并触发 `speak`，`_start_agent_turn` 取到旧的 `last_user_text`。
- 三处修复（`runtime/audio/adapters.py`、`runtime/audio/session.py`）：
  1. **当前话语 committed 前不回复**：新增 `_utterance_pending_commit`（VAD `speech_start` 置 True、`asr_committed` 清 False、`on_audio_end` 未发出 committed 时清 False）；tick 中 pending 时置 `requires_response=false`，等 committed 后再由策略决定，避免回复错位。新增单测 `TestUtteranceCommitGate`。
  2. **partial 到达更新触发事件**：`_handle_asr_event` 的 partial 分支把 `_last_audio_event` 更新为 `asr_partial`（带 `detect_t_ms`），修复 `decision_audio_lag` 把等待 ASR 文本的时间错误归因到 `vad_speech_end`（632ms）。按该会话时间轴推演：配合门控，speak 落在 committed（35318）后的 tick 35345，lag 27ms。
  3. **末词能量校正跨短低能量帧**：`refine_last_word_end(..., max_gap_ms=40)` 允许跳过 ≤40ms 低能量帧后再延伸。唯一超标对“你的功能是什麼?”：ASR raw 末词 end 32663、VAD end 32823；末词后 20ms 帧 RMS 0.0141 略低于 0.015 门槛挡住了延伸。按录音离线模拟 8 对偏差：36/12/48/32/36/24/4/24ms（该对→32799，偏差 24ms）。**150ms 阈值与对齐口径未改**（末词 end 与 VAD end 都参考语音能量尾、独立性下降，已在此前记录）。
- 验证：全仓 **184 项单测（1 skipped）**通过；`--scenario real` 冒烟通过；P8/P9 stub 门禁通过；浏览器伪媒体 E2E（3 场景）通过。旧会话时间轴不追溯；需**重启服务端**后用新会话复测 D3/D4/D5。

## 21. 2027-01-02 Case D 第四次会话（`p7-20270102-161649-697313`）验证与附和修复

- 会话配置：duplex + silero-vad-onnx + faster-whisper-base + timing-head-v0.1 + 浏览器 TTS；AEC 回环 `passed=true`（`corr_max=0.0176`、`lag_ms=83.6`、`echo_ratio=0.0038`、`bargein_allowed=true`）；log_hash `48352922453da3260cd388b5919d8e05519e85af43ed6ebf5b0f7b45c8ff5ec2`，4167 条记录；审计通过（7 回合、2 次 bargein、2 次护栏让出、时间轴校验通过、0 error）。帧到达/采样时钟漂移 -785ms（正常帧音频 106.72s vs 墙钟 105.89s；45 帧 AEC 探测不参与 VAD/ASR 与采样时钟）。
- **对齐通过（上一轮三处修复后首次）**：`timeline_integrity` 通过、`vad_asr_end` n=8 最大 **28ms**（阈值 150ms）、`decision_audio_lag` n=7 最大 **101ms**（阈值 150ms）、`playback_order` 通过（18/18）、`playback_position` 不适用（浏览器 SpeechSynthesis）。
- **D4 修复验证**：7 个 `agent_turn_start` 的用户文本都等于当前 committed 文本（如“你好,这里是中国”“你觉得黄莱士和肯德基应该吃哪一个”）；上一轮“回复慢一拍”未再出现。
- **D3 打断**：t=13171 持续非附和说话（`speech_ms=640`，后续 committed “等等先停一场,我需要补充一下”）正确触发 bargein；时间轴含 `bargein`/`tts_cancel`/`agent_turn_end=cancelled`；两次 bargein 的 `llm_in_progress=false`（LLM 已 `llm_done`，仅 TTS 播放被取消），故无 `llm_cancel` 属预期。
- **D3 附和仍有一处未通过（本会话发现，已修待测）**：“好的”（commit 25922）未打断、未触发回复；但“嗯嗯嗯”（speech_start event_t 17470→speech_end 17918，**有声 448ms**）在 t=19381 触发 bargein（`speech_ms=600`），且 committed “嗯嗯嗯” 触发了一轮回复（t=20304 `我听到你说“嗯嗯嗯”`）。原因：
  1. `is_backchannel_text("嗯嗯嗯")` 为 False：中文按字符切得 3 个 token，超过原 `len(toks) <= 2` 限制，被当成需要回答；
  2. 护栏的附和判断回退到上一句 `last_user_text`（“等等先停一场,我需要补充一下”，非附和），当前话语 partial 未到时误判；
  3. 持续说话时长按音频经过时间计算，把 448ms 有声 + 152ms 尾静默（VAD `min_silence` 前 hangover）凑到 600ms 门槛。
- **修复**：
  1. `runtime/audio/online_ir.py` `is_backchannel_text` 支持重复/拼接附和：token ≤4 且全为附和词，或去标点后可由附和词完整拼成且长度 ≤8（如“嗯嗯嗯/好的好的/嗯嗯好的/okok”）；
  2. `runtime/audio/session.py` 护栏只用当前话语 `user_partial_text` 判附和，不再回退上一句 `last_user_text`；
  3. `runtime/audio/adapters.py` VAD 基类/Stub/Silero 增加 `last_voiced_audio_ms()`；会话 `user_speech_ms` 改用“最近有声块结束 − 语音起点”（**有声时长**），尾静默不再计入 600ms 门槛。
- 验证：新增 3 项单测（重复附和识别；`last_voiced_audio_ms` 不含尾静默；会话护栏按有声时长 + 重复附和 partial 不误让出、非附和持续说话仍让出）；全仓 **187 项单测（1 skipped）**通过；真实 VAD/ASR 冒烟、P8/P9 stub 门禁、浏览器伪媒体 E2E 回归通过。
- 说明：若用户连续“嗯”到**有声时长 ≥600ms** 且 partial 尚未到达，仍可能先让出（随后 committed 为附和时不回复）；真实打断短句（如“等等，先停一下”）仍按有声 ≥600ms 让出。本会话另有识别质量问题（如“这里是麦冬牢”），属 faster-whisper 识别不准确，不是管线问题。旧会话时间轴不追溯；需**重启服务端**后用新会话复测 D3 附和项（align/D4/D5 本次已通过）。

## 22. 2027-01-02 Case D 附和复测（`p7-20270102-162513-e4b76b`）——D3/D4/D5 全部通过

- 会话配置：duplex + silero-vad-onnx + faster-whisper-base + timing-head-v0.1 + 浏览器 TTS；AEC 回环 `passed=true`（`corr_max=0.0113`、`lag_ms=69.6`、`echo_ratio=0.0102`、`bargein_allowed=true`）；log_hash `db85278998779c372a5f50d79204c043f50491a76f0975a8c9083f7763386f52`，1845 条记录；审计通过（2 回合、1 次 bargein、1 次护栏让出、时间轴校验通过、0 error）。
- **对齐通过**：`timeline_integrity` 通过、`vad_asr_end` n=5 最大 **20ms**（阈值 150ms）、`decision_audio_lag` n=2 最大 **69ms**（阈值 150ms）、`playback_order` 通过（6/6）、`playback_position` 不适用（浏览器 SpeechSynthesis）。
- **D3 持续非附和打断**：t=18096 持续非附和说话（`speech_ms=640`、`fallback_reason=sustained_user_speech`、`yield_guard=true`，后续 committed “等等先听一下,我需要不忿一下”）正确触发 bargein；含 `bargein`/`tts_cancel`/`agent_turn_end=cancelled`；`llm_in_progress=false`（LLM 已 `llm_done`、仅 TTS 播放被取消），无 `llm_cancel` 属预期。
- **D3 附和复测通过**：“嗯嗯”（commit 26560）与两次“好的”（commit 36727/37892）在代理说话期间**均未触发 bargein、也未触发新回复**（决策 `requires_response=false` / `speak_without_requires_response`）。上一轮的“重复附和识别、护栏只用当前 partial、持续说话按有声时长”修复生效。
- **D4**：两个回合（Q “你好,你好,这是一段长测试语音…” → 回复；被打断后 Q “等等先听一下,我需要不忿一下” → 回复）均对应当前 committed 文本；无“慢一拍”。
- 结论（供用户确认）：Case D 的 AEC/打断/附和/按钮/三轮以上对话/align/log_hash 各项已由 `p7-20270102-161649-697313`（7 回合、对齐通过、AEC 通过）与 `p7-20270102-162513-e4b76b`（附和复测、对齐通过）覆盖并通过；人工听感与最终勾选以用户本地 `reports/p7_1_manual_acceptance.md` 为准。

## 23. 2027-01-02 Case E 服务端 Piper 流式 TTS（`p7-20270102-162831-4d079a`）：playback_position 口径修复 + 播放断续/句间停顿修复

- 会话配置：ptt + stub VAD/ASR + timing-head-v0.1 + `tts_mode=piper`；log_hash `638df0dd08b8e5db85f4f6440445134066223a1b2ab15822c8a5e4841e088e16`，702 条记录；tts_text 4、tts_chunk 189、tts_done 4。用户首轮 align：`timeline_integrity` 通过、`vad_asr_end` n=2 最大 0ms、`decision_audio_lag` n=2 最大 0ms、`playback_order` 4/4 通过、`playback_position` **未通过**（n=2，最大 2095ms）。
- 定位：
  - t1 正常播完：`playback_event ended position_ms=3820`，TTS chunk 累计 122232 字节 = 3819.8ms → 偏差 0.2ms；
  - t2 为用户点击“停止播放/打断”的回合：`playback_event stopped position_ms=1574`、`agent_turn_end=stopped`、`client_event client_stop`，TTS chunk 累计 117402 字节 = 3668.8ms → 2094.8ms。对齐工具原来只把含 `bargein`/`tts_cancel` 的回合当作“被打断”跳过；客户端停止时播放器先上报 stopped 结束回合，随后 bargein 处理记为 `bargein_noop`，于是停止回合被错误计入整段比对。
  - **回复语音质量差**：`web/p7/playback.js` 的 `ServerPcmPlayer` 逐 40ms 块播放（等 `onended` 后再在 `now+20ms` 起播下一块），每块之间插约 20ms 空隙（占空比约 50%）；t1 有效音频 3819.8ms，而播放从 started 到 ended 历时约 8146ms（含等待第二句约 2.3s 与 96 块 ×20ms≈1.9s 空隙）→ 听感断续、发机械音。另外 `runtime/audio/session.py` 的 `_emit_sentence` 在 LLM token 循环内 `await` Piper 整句合成，首句合成阻塞后续 token 生成，造成句间约 2.3s 停顿。
- 修复（阈值与对齐口径未改）：
  1. `tools/align_audio_timeline.py`：被打断回合集合增加 `agent_turn_end.status ∈ {stopped, cancelled}`；全部回合均被打断时 `playback_position` 记“不适用”（不冒充通过）；阈值仍 100ms。修复后对同一会话重跑 `--strict`：`playback_position` n=1 最大偏差 0ms（停止回合跳过），总体**通过**。
  2. `web/p7/playback.js`：`ServerPcmPlayer` 改为把已到达分块按 `nextStartTime` 一次排程、首尾相接（块间零空隙），后续块到达时从当前时间补齐；`ended` 的 `position_ms` 仍为累计已播时长；`cancel` 停止所有活动源并按已播时长上报 `stopped`；替换回合时丢弃旧回合残留。
  3. `runtime/audio/session.py`：服务端 TTS 增加句子队列 + `_tts_worker` 后台 worker（按入队顺序合成/发送，保持音频块顺序）；`_run_llm_turn` 在发 `llm_done` 前 `await _tts_queue.join()`，保持“llm_done 之后不再有 tts_chunk”的客户端约定（服务端 PCM 播放器据此判断整轮播放结束）；`_cancel_agent` 标记取消回合，worker 跳过其排队句子。
- 验证：新增单测——对齐（客户端停止回合跳过、全部被打断记不适用）2 项；Node 单测 `tests/js/test_playback_pcm.js`（5×40ms 块全部排程且首尾相接、晚到块从当前时间起播、取消上报已播位置并停止所有源；`tests/test_p7_playback_js.py` 调用，无 node 时跳过）；TTS 解耦（下一句 tts_text 在首句 tts_done 之前发出、两句仍按序完成、`llm_done` 在最后一块之后）。全仓 **191 项单测（1 skipped）**通过；`--scenario tts_piper` 冒烟通过（`smoke-tts_piper-20270102-163441`：align `--strict` 通过、`playback_position` 0ms、`playback_order` 2/2）、真实冒烟、P8/P9 stub 门禁、浏览器伪媒体 E2E 均通过。
- 说明：旧会话时间轴不追溯，重跑 align 已通过；音质与句间停顿需**重启服务端**（新 JS + 服务端代码）后人工复听。首句冷启动含 Piper 模型加载约 1.5s（模型加载延迟，非音质问题）；stub LLM 默认 `80ms/2字符` 的文本流节奏也可能被感知为句间等待，复测听感时可加 `P7_LLM_CHUNK_DELAY_MS=0 P7_LLM_CHUNK_CHARS=64` 排除该项影响。`playback_position` 阈值 100ms 与对齐口径未改。

## 24. 2027-01-02 Case E 复测通过（`p7-20270102-163910-e7e385`）

- 会话配置：ptt + stub VAD/ASR + timing-head-v0.1 + `tts_mode=piper`（复测命令含 `P7_LLM_CHUNK_DELAY_MS=0 P7_LLM_CHUNK_CHARS=64`，stub LLM 立即给出整句）；log_hash `cfd0534840c6cb2bd3eee1b86ea3b2f38b84322606ace1348f92d36ce318c82c`，595 条记录；3 回合、0 bargein、0 error。
- **align `--strict` 通过**：`vad_asr_end` n=3 最大 0ms、`decision_audio_lag` n=3 最大 0ms、`playback_order` 6/6、`playback_position` n=2 最大 0ms（阈值 100ms）。
- **无缝播放验证**：t1 音频 chunk 累计 3645.6ms，`playback_event started→ended` 历时 3876ms（修复前同一会话为 3819.8ms 音频历时 8146ms）；t3 为 3668.8ms 音频历时 3993ms；`ended position_ms` 分别为 3646/3669（偏差 0.4/0.2ms）。t2 为客户端“停止播放/打断”回合（`stopped` pos=1652ms、`agent_turn_end=stopped`、`client_stop`），按口径跳过，停止在同一毫秒内生效。
- **TTS/LLM 解耦验证**：t1 的 `tts_text` “Hello.” 与 “This is…” 在 1870/1871ms 连续发出（不再等待首句合成完成），`tts_done` 依次在 3170/4086ms，`llm_done` 在最后一块之后（4086ms）。
- **用户确认 Case E 通过。** 旧会话 `p7-20270102-162831-4d079a` 保留为修复前证据（对齐工具修复后重跑 `--strict` 已通过）。下一项 Case F（Android `adb reverse`）。

## 25. 2027-01-02 Case F Android/HarmonyOS Chrome（`p7-20270102-165633-3ac309`）通过

- 设备：HUAWEI MatePad 11.5''S，HarmonyOS 4.2.0.166 / Android 12，Chrome 109.0.5414.118（浏览器 UA 上报 `X11; Linux x86_64 … Chrome/109.0.0.0 Safari/537.36`）；用户确认 `adb` 正常、PTT 正常。
- 会话配置：ptt + stub VAD/ASR + timing-head-v0.1 + 浏览器 TTS；log_hash `407ce2070f41ec1093e77939807c3a97680419f9cbb05e5d2c55785e46f318f1`，1058 条记录（`session_end` 摘要 n_records=1057）；3 回合、0 bargein、0 次护栏让出、0 error。
- **对齐通过（含不适用项）**：`timeline_integrity` 通过、`vad_asr_end` n=3 最大 **0ms**（阈值 150ms）、`decision_audio_lag` n=3 最大 **7ms**（阈值 150ms）、`playback_order` 通过（12/12）、`playback_position` 不适用（浏览器 SpeechSynthesis）。
- **PTT 全链路**：3 轮按住-松开均产生 `vad speech_start/speech_end` → `asr_committed`（stub 固定“你好，请介绍一下你自己。”）→ `agent_turn_start` → `llm_token`/`tts_text` → 浏览器 TTS 播放 → `agent_turn_end=completed`（3/3）；时间轴无重复抢话/串话、无 error；`client_event audio_end` 3 次。
- 备注：duplex/AEC 为可选项，本次**未做**（仅 PTT，符合 Case F 通过标准）；默认 stub 服务端（ptt + stub VAD/ASR + 浏览器 TTS）；用户确认通过。下一项 Case G（iPhone Safari HTTPS + mkcert）。

## 26. 2027-01-02 P7.1 人工验收收尾与 P7.2 真实设备证据汇总

- **P7.1 人工验收（用户真机）**：Case B–F 通过（C `151802-2ed4f2`、D `161649-697313` 与 `162513-e4b76b`、E `163910-e7e385`、F `165633-3ac309`）；**iPhone Case G 由用户决定跳过（未测、不计通过）**。逐项见用户本地 `reports/p7_1_manual_acceptance.md`（本仓库不覆盖/不提交该记录）与本文 §18–§25。
- **P7.2 真实设备证据**：新增 `reports/p7_2_real_device_evidence.md`（数据 `_metrics.json`/`_sessions.json`，由 `tools/p7_latency_report.py` 与 `tools/align_audio_timeline.py` 对 5 个真机会话汇总；LLM 均为 stub、仅 C/D 为真实 VAD/ASR，**非正式门禁**）：align 全通过；AEC 2 次通过；Piper `playback_position` 0ms；duplex 打断 VAD 检测→hold p50 401ms/p95 412.7ms（n=3）、hold→客户端 stopped 上报 5–6ms；**真实设备墙钟口径：VAD 说完检测→首音频 n=17 p50 1844ms/p95 3074ms（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默）高于 P7 暂定 1.5–2.0s**；来源为 ASR 收尾（含 partial 队列/committed 转写）与首句 LLM/TTS 启动；agent_turn_start→首音频 p50 990ms/p95 1992.6ms。`event_t_ms` 口径 2588/4254ms 受采样时钟漂移影响不作墙钟结论（墙钟原始数据 `reports/p7_2_real_device_evidence_wall_metrics.json`）。P7.2 正式门禁仍需 4090 4B+真实 VAD/ASR+真机+更多样本与真实网络环境；该首音频目标外结果需优化/GPU ASR 后复测，不宣称达标。
- **工具修复**：`tools/diagnose_vad_asr.py` 增加 `_map_streams`：AEC 回环探测帧写入 `audio.wav` 但不喂 VAD/ASR，只推进字节偏移、不计入语音流（原实现把探测帧计入流，导致 chunk/末尾位置整体偏移、出现上万 ms 假偏差）；流数据仅拼接本流帧。新增 `tests/test_diagnose_vad_asr.py` 2 项；全仓 193 项（1 skipped）通过。
- 状态同步：README / docs/HANDOFF.md / docs/P7.md / docs/P9.md / docs/PLAN.md / docs/P7_2_RUNBOOK.md / docs/TIMELINE_RESUME.md 已更新 P7.1（B–F 通过、G 跳过）与 P7.2 剩余阻塞项（P9 语音 MVP 退出仍阻塞，不宣称通过）。


## 27. 2027-01-02 优化：PTT 收尾期抑制 ASR partial 转写（降低 committed 延迟）+ 证据时钟口径修正

- 背景：真实设备会话显示 ASR 在 `_asr_worker` 线程按队列处理帧；PTT 释放（`on_audio_end`）入队 flush 并等待队列清空。若释放时仍有排队 push 帧到达 partial 间隔，worker 会先跑 partial 转写（`faster-whisper base` CPU 单次约 0.7–1.3s）再跑 flush 最终转写，拖慢 committed：如 `p7-20270102-150644-8be5c5` 在 2637ms 释放后，仍在 2901/3729ms 产出两次 partial，4388ms 才 committed。
- 修复：`runtime/audio/session.py` 增加 `_asr_pending_flushes`：VAD `speech_end` 与 `on_audio_end` 入队 flush 时 +1，worker 处理完 flush 后 -1；>0 时对排队 push 调用 `asr.push(..., suppress_partial=True)`，只缓冲、不产出 partial，flush 仍产出 committed。`StubASR`/`FasterWhisperASR` 的 `push` 新增 `suppress_partial`（默认 False，正常 partial 行为不变）。
- 验证：新增 2 项单测（`TestStubASR.test_suppress_partial_buffers_for_final_commit`；`TestAsrFinalizeSuppression.test_queued_pushes_suppress_partial_after_audio_end`）；全仓 **195 项单测（1 skipped）**通过。离线实时回放（真实录音，`partial_interval_ms=600`）：`150644-8be5c5` stream0 收尾延迟 3578ms→661ms（跳过 30 次排队 partial）；stream1 866→850ms；`145104-c2952e` 918→937ms（无积压场景无可压缩）。当前默认 `partial=1500ms` 下模拟收益较小（约 0–100ms），该优化主要降低 partial 排队/CPU 忙时的尾部延迟；partial 显示与 committed 内容不变。
- **证据时钟口径修正**：`tools/p7_latency_report.py` 的 `*_after_speech_end_event_ms` 以 `event_t_ms`（音频采样时钟）与墙钟事件相减，双工会话采样时钟/墙钟漂移（本批瞬态可达约 1.6s）会高估；工具报告已加时钟口径警告。真实设备结论改用墙钟：**VAD 说完检测→首音频 n=17 p50 1844ms / p95 3074ms**（PTT 释放→首音频 p50 1170/p95 3202ms；duplex 检测→首音频 p50 2268/p95 2787ms，另约 300ms 尾静默），原始数据 `reports/p7_2_real_device_evidence_wall_metrics.json`。**仍高于 P7 暂定 1.5–2.0s，需继续优化/GPU 后复测；不改阈值/口径。**

## 28. 2027-01-02 优化：服务端 Piper TTS 会话预加载（降低首轮首音频延迟）

- 背景：`ServerState.make_session` 为每个会话创建独立 `PiperTTS`，声音模型（114MB onnx）在首轮首次合成时才懒加载；真实 Case E 首轮 `first_tts_chunk_ms`≈1419ms（后续热轮约 290ms），smoke 场景首块延迟约 2.0–2.4s。
- 修复：`runtime/audio/server.py` 新增 `preload_tts_adapter()`，`make_session` 在创建 `tts_obj` 后、`SessionConfig`/`session_ready` 之前调用 `_load()`（失败不阻断，首次合成按需加载）；与 Silero/ASR 预加载同一思路，把冷加载移到会话建立阶段，不占用首轮回复的首音频延迟。
- 验证：新增单测 `TestTtsServerPreload.test_preload_tts_adapter_calls_load_and_survives_errors`（成功/None/无 `_load`/`_load` 抛错四情形）；全仓 **196 项单测（1 skipped）**通过。`--scenario tts_piper` 冒烟 PASS（`smoke-tts_piper-20270102-174342`，4.3s）：`first_tts_chunk_ms` 720ms vs 改动前同场景 2401ms（`smoke-tts_piper-20270102-163441`）/2057ms（`20270101-220823`），`tts_total_ms` 1625ms vs 3341ms；对齐/播放全部通过。说明：仅重排加载时机，不改模型/合成参数；会话建立时多一次冷加载（约 1.2–1.5s，位于 `session_ready` 之前）。
