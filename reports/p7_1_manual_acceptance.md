# P7.1 人工验收记录（待填写）

> 状态：**待人工/设备验收**（p71-manual）。操作人：待填；日期：待填。
> 手册：`docs/P7_1_MANUAL_ACCEPTANCE.md`；自动部分结果：`reports/p7_audio_report.md` §8。
> 规则：失败如实记录；录音/时间轴只留 `.cache/p7/sessions/`（不入库）；不贴凭据；不绕过 AEC/不改阈值。

## 0. 环境与预检

| 项 | 值 |
|---|---|
| 主机/系统 | 待填（WSL2/Windows/Linux 等） |
| 桌面浏览器/版本 | 待填（Chrome/Edge + 版本） |
| 麦克风/扬声器 | 待填（外放/耳机、设备名） |
| 自动预检 `unittest` | 待填（预期 120 OK） |
| 自动预检 `RUN_REAL=1 bash scripts/run_p7_smoke.sh` | 待填（预期 7 场景 PASS） |

## 1. Case B：桌面 Chrome PTT + stub

| 项 | 结果 |
|---|---|
| 启动命令 | 待填（预期 `bash scripts/run_p7_demo.sh`） |
| 麦克风权限/VAD 触发 | 待填（通过/失败） |
| partial→committed 词时间戳 | 待填 |
| 决策日志字段（state/action/confidence/policy/latency_budget/version） | 待填 |
| 浏览器 TTS 有声 | 待填 |
| session_id / log_hash | 待填 |
| align 结果 | 待填（预期：通过（含不适用项）；playback_position 不适用） |
| 备注 | 待填 |

## 2. Case C：桌面 Chrome PTT + Silero + faster-whisper base

| 项 | 结果 |
|---|---|
| 启动命令/环境变量 | 待填（预期 `P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=zh bash scripts/run_p7_demo.sh`） |
| 识别文本（中文/英文）是否合理 | 待填 |
| 词时间戳 | 待填 |
| `vad_asr_end` 最大偏差（阈值 150ms） | 待填（ms） |
| `decision_audio_lag` | 待填（ms） |
| session_id / log_hash | 待填 |
| align 总体 | 待填 |
| 备注/问题 | 待填 |

## 3. Case D：桌面 Chrome duplex + AEC 回环 + 3+ 轮 + 打断

| 项 | 结果 |
|---|---|
| 启动命令/环境变量 | 待填（预期 `P7_MODE=duplex P7_AEC_CHECK=1 bash scripts/run_p7_demo.sh`） |
| D1 连接后模式/AEC 初始状态 | 待填（duplex / 待检查 / bargein 禁用） |
| D2 AEC 参考音可听到 | 待填（是/否） |
| D2 `aec_result`：passed / corr_max / lag_ms / echo_ratio / bargein_allowed | 待填 |
| D2 判定（通过/失败并回退 ptt） | 待填 |
| D3 持续非附和说话是否立即停播并取消生成 | 待填（是/否；记录观察停播延迟） |
| D3 决策备注是否含 `sustained_user_speech` | 待填 |
| D3 时间轴含 bargein/tts_cancel/llm_cancel/agent_turn_end=cancelled | 待填 |
| D3 附和“嗯嗯”是否不打断 | 待填（是/否） |
| D3 按钮“停止播放/打断”取消 | 待填（是/否） |
| D4 3 轮连续对话（committed/speak/tts/turn_end 各 3 次左右） | 待填 |
| D5 session_id / log_hash | 待填 |
| D5 align 结果 | 待填（浏览器 TTS 时 playback_position 不适用） |
| 备注/问题 | 待填 |

## 4. Case E：服务端 Piper 流式 TTS

| 项 | 结果 |
|---|---|
| 启动命令/环境变量 | 待填（预期 `P7_TTS=piper P7_STUB_ASR_PHRASE="Hello, please introduce yourself." P7_LLM_REPLY="Hello. This is a local streaming text to speech test." bash scripts/run_p7_demo.sh`） |
| 浏览器是否播放服务端 PCM（非 SpeechSynthesis） | 待填 |
| 是否可听到英文回复 | 待填 |
| 播放中“停止播放/打断”是否立即停 | 待填 |
| `playback_position` 偏差（阈值 100ms） | 待填（ms） |
| align `--strict` 结果 | 待填（预期：通过） |
| session_id / log_hash | 待填 |
| 备注/问题 | 待填 |

## 5. Case F：Android Chrome（`adb reverse`）

| 项 | 结果 |
|---|---|
| 设备/系统/Chrome 版本 | 待填 |
| adb 执行环境与命令 | 待填（`adb reverse tcp:8000 tcp:8000`） |
| 手机访问地址 | `http://localhost:8000/` |
| PTT 全链路 | 待填（通过/失败） |
| 可选 duplex/AEC 结果 | 待填 |
| session_id / log_hash | 待填 |
| 清理 `adb reverse --remove tcp:8000` | 待填 |
| 备注/问题 | 待填 |

## 6. Case G：iPhone Safari（HTTPS + 手势）

| 项 | 结果 |
|---|---|
| 设备/iOS/Safari 版本 | 待填 |
| 证书/信任方式（mkcert/临时隧道） | 待填（不记录私钥） |
| 启动命令（P7_SSL_KEYFILE/P7_SSL_CERTFILE/P7_TTS） | 待填 |
| 点“连接并开始”后麦克风权限 | 待填 |
| PTT 全链路 | 待填（通过/失败/阻塞） |
| 若用服务端 TTS：播放是否正常 | 待填 |
| 若阻塞：具体原因 | 待填（记录为阻塞，不阻塞桌面/Android） |
| session_id / log_hash | 待填 |

## 7. 失败与处理记录

| 时间 | Case | 现象 | 证据/日志位置 | 处理/回退 | 结果 |
|---|---|---|---|---|---|
| 待填 | | | | | |

## 8. 结论

- [ ] B 桌面 PTT stub：通过
- [ ] C 桌面 PTT 真实组件：通过
- [ ] D duplex/AEC/打断/3+ 轮：通过（或 AEC 失败并记录回退 ptt）
- [ ] E Piper 服务端 TTS：通过（或明确记录使用浏览器 TTS 兜底）
- [ ] F Android Chrome：已测（通过/记录阻塞）
- [ ] G iPhone Safari：已测（通过/记录阻塞）
- [ ] 所有会话 log_hash 可复算；align 无“未通过”（浏览器 TTS 的 playback_position 不适用除外）

总体判定：待填（P7.1 人工验收 通过 / 部分阻塞 / 未通过）。
后续提交：待填（commit / 文档更新）。
