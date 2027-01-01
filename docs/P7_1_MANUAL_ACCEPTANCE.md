# P7.1 人工/设备验收手册

> 适用：P7.1 自动部分已完成（2027-01-01）后，剩余**需要真实麦克风/扬声器/浏览器/手机**的验收项。
> 关联：`docs/P7.md` §7、`reports/p7_audio_report.md` §8、Timeline 任务 `p71-manual`。
> 原则：**先自动预检 → 桌面 Chrome → Android → iPhone**；失败如实记录、不回改阈值；录音/时间轴只留在 `.cache/`（不入库）；不贴任何凭据；端口只在本机/局域网/隧道内，用完关闭；所有会话记录 `session_id` 与 `log_hash`。

## 0. 验收目标与判定

| 编号 | 场景 | 目标 | 是否阻塞 P7.1 退出 |
|---|---|---|---|
| A | 自动预检（无需人工） | 7 个冒烟场景 + 120 项单测全过 | 是（先过再做人工） |
| B | 桌面 Chrome，ptt + stub 组件 | 麦克风采集、转写、决策日志、浏览器 TTS、时间轴/回放全链路可见 | 是 |
| C | 桌面 Chrome，ptt + Silero VAD + faster-whisper base（CPU） | 真实识别 partial→committed、词时间戳、`vad_asr_end ≤150ms` | 是 |
| D | 桌面 Chrome，duplex + AEC 回环检查 + 3+ 轮 + 打断 | 回环检查有结论；通过后持续说话能打断、附和不打断、3+ 轮不重复抢话 | 是（AEC 失败可如实回退 ptt 并记录） |
| E | 服务端 Piper 流式 TTS（`P7_TTS=piper`） | 服务端 PCM 分块播放、可取消、`playback_position` 通过、`--strict` 对齐全过 | 推荐（可记录用浏览器 TTS 兜底） |
| F | Android Chrome（`adb reverse`） | 同一套 PTT 流程在手机可用；可选 duplex/AEC | 次优先（桌面通过后做） |
| G | iPhone Safari（HTTPS + 手势） | 若可行则通过；阻塞则记录原因并降级 ptt | 最后（不阻塞桌面/Android） |

**总判定**：B、C、D 通过（D 的 AEC 失败须有记录并回退 ptt），E 通过或明确记录使用浏览器 SpeechSynthesis 兜底，F 有结果，G 通过或记录阻塞原因；且每个会话 `log_hash` 可复算、`align_audio_timeline.py` 无“未通过”（浏览器 TTS 的 `playback_position` 不适用是预期）。结果填到 `reports/p7_1_manual_acceptance.md`。

## 1. 前置准备

### 1.1 运行环境

- 工作区：`/home/frankli/dsh-workspace`（WSL2 Ubuntu 22.04）。**建议用 Windows 侧 Chrome/Edge 打开 `http://localhost:8000/`**：浏览器在 Windows 上负责麦克风/扬声器/浏览器 AEC，服务端在 WSL 里做 VAD/ASR/TTS，WSL2 通常会自动把 WSL 的 localhost:8000 转发到 Windows localhost。
- 备选：Linux 桌面 Chrome（需系统有麦克风/扬声器；无音频设备时只能做 stub 协议验证，不能做 B–E 的真实人工验收）。
- 浏览器：桌面 Chrome/Edge 最新版；Android Chrome；iPhone Safari（需 HTTPS）。
- 音频设备：**带麦克风和扬声器**；D 的 AEC 回环检查必须用**外放扬声器**（用耳机回声天然很小，会假通过），音量正常偏小、环境安静。
- 关闭其它占用麦克风/扬声器的程序；Chrome 站点权限里允许麦克风；不要在公网暴露端口。

### 1.2 安装依赖/模型（一次性）

```bash
cd /home/frankli/dsh-workspace
bash scripts/setup_p7_env.sh
```

期望：依赖已装在 `.cache/vendor`（含 `piper-tts==1.2.0`/`piper-phonemize`）；faster-whisper base 模型在 `.cache/models/faster-whisper/`；Piper 声音在 `.cache/models/piper/en_US-ljspeech-high/`（约 114MB）；样本 `.cache/p7/samples/asr_dummy.flac`。这些都不入库。
许可提醒：`piper-tts==1.2.0` MIT、`piper-phonemize` MIT、`en_US-ljspeech-high` 为 LJSpeech public domain；**中文 Piper 声音（如 zh_CN-huayan）模型卡 License Unknown，未下载**，不要自行用于验收/分发，除非先确认许可。

### 1.3 自动预检（必须全过）

```bash
PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .
RUN_REAL=1 bash scripts/run_p7_smoke.sh
```

期望：单测 `Ran 120 tests ... OK`；冒烟 7 个场景（`stub_ptt`、`duplex_cancel`、`multi_turn`、`aec_check`、`aec_echo`、`tts_piper`、`real`）全部 PASS。若预检失败，先修好再做人工验收。

### 1.4 检查端口与 WSL→Windows 可达性

```bash
ss -ltnp | grep ':8000' || true
```

- 8000 被占用：换端口 `P7_PORT=8010 bash scripts/run_p7_demo.sh`，浏览器打开 `http://127.0.0.1:8010/`。
- Windows 浏览器打不开 WSL 的 localhost：先确认 WSL 里 `curl -s http://127.0.0.1:8000/health` 正常；若 Windows 侧不通，用管理员 PowerShell 做端口转发（用完后删除）：

```powershell
$wsl = (wsl hostname -I).Trim().Split()[0]
netsh interface portproxy add v4tov4 listenport=8000 listenaddress=127.0.0.1 connectport=8000 connectaddress=$wsl
# 用完清理：
# netsh interface portproxy delete v4tov4 listenport=8000 listenaddress=127.0.0.1
```

## 2. 会话产物与通用核对命令

每次会话在 `.cache/p7/sessions/<session_id>/` 下生成：

- `timeline.jsonl`（含 `session_start ... session_end`，`log_hash` 覆盖全部记录）
- `metrics.json`（记录类型计数 + `log_hash`）
- `server.log`

`<session_id>` 显示在页面顶部“已连接 <id>”药丸里；点“结束会话”后会显示 `log_hash` 片段。核对命令（把 `<id>` 换成实际目录）：

```bash
PYTHONPATH=.cache/vendor:. python3 tools/align_audio_timeline.py \
  --session .cache/p7/sessions/<id>
PYTHONPATH=.cache/vendor:. python3 -m replay.audio_render \
  --session .cache/p7/sessions/<id> --summary
PYTHONPATH=.cache/vendor:. python3 -m replay.audio_render \
  --session .cache/p7/sessions/<id> | less
```

- 浏览器 SpeechSynthesis 模式：`playback_position` 显示“不适用”（浏览器没有精确播放位置），总体应为“通过（含不适用项）”。
- 服务端 Piper TTS 模式：`playback_position` 应通过，`--strict` 应返回“通过”。

## 3. Case B：桌面 Chrome，ptt + stub 组件（全链路可见性）

```bash
cd /home/frankli/dsh-workspace
bash scripts/run_p7_demo.sh
```

浏览器打开 `http://127.0.0.1:8000/`。

1. 点“连接并开始”，允许 Chrome 麦克风权限。期望：药丸显示“已连接 <session_id>”“模式 ptt”“策略 timing-head-v0.1”“AEC 待检查”。
2. **按住**“按住说话（或按住空格）”，说一句中文或英文（例如“你好，请介绍一下你自己。”）约 1–2 秒，松开（或松开空格）。
3. 期望看到：
   - VAD：`speech_start` → `speech_end`；
   - 转写：partial 逐字出现 → committed 行出现文本与词时间戳（stub ASR 的文本固定为脚本短语 `你好，请介绍一下你自己。`，**不反映你的真实发音**；这里只验采集/VAD/流程）；
   - 决策表：出现 `state_before→state_next`、`action`、`confidence`、`policy`（SFT 头 `timing-head-v0.1`，低置信度/非法动作会回退规则）、备注列（回退/AEC 抑制等）；
   - 助手回复：`agent_turn_start`、`llm_token` 流式显示、`tts_text` 后由浏览器 SpeechSynthesis **能听到声音**，播放状态从播放中回到空闲，回合 `completed`。
4. 点“结束会话”；记录 `session_id` 与界面显示的 `log_hash`。
5. 跑 §2 的核对命令。期望：`timeline_integrity/vad_asr_end/decision_audio_lag/playback_order` 通过，`playback_position` 不适用，总体“通过（含不适用项）”；`timeline` 含 frame/vad/asr/decision/tts/playback/agent_turn 记录。

判定：B 通过需要“麦克风权限、VAD 触发、committed 词时间戳、决策字段、TTS 有声、时间轴与 log_hash 核对、align 无未通过”。

## 4. Case C：桌面 Chrome，ptt + 真实 VAD/ASR（CPU）

```bash
P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=zh bash scripts/run_p7_demo.sh
# 英文可把 P7_ASR_LANGUAGE 换成 en；留空为自动检测
```

1. 连接后按住说话，说 1–2 句清晰中文/英文（1–3 秒），松开；**等待**（base CPU 的 partial/commit 可能 1–数秒），不要立刻重复按。
2. 期望：partial 文本逐步出现（可能延迟）；松开后 committed 文本与你的话大致一致（允许少量识别错误），词时间戳出现；决策表出现 speak（或回退说明）；回复 TTS 有声。
3. 结束会话；跑核对命令。期望 `vad_asr_end` 通过（阈值 150ms；记录本次最大偏差，例如 40ms）；`decision_audio_lag` 通过；`playback_order` 通过。若 `vad_asr_end` 失败：记录偏差、音源/环境，复查 `server.log`，不要改 150ms 阈值。
4. 常见问题：
   - 没触发 VAD：靠近麦克风、提高音量、说长一点；可临时 `P7_VAD_THRESHOLD=0.4`（记录改动）。
   - ASR 太慢/无结果：base CPU 较慢属预期；确认 `.cache/models/faster-whisper` 已下载；看 `server.log`；中英混合可分别用 `zh`/`en` 试。
   - 没有 TTS 声音（Linux 桌面 Chrome 可能缺 speech-dispatcher 声音）：用 `P7_TTS=piper`（英文声音）或改用 Windows Chrome。

## 5. Case D：桌面 Chrome，duplex + AEC 回环检查 + 3+ 轮 + 打断

```bash
P7_MODE=duplex P7_AEC_CHECK=1 bash scripts/run_p7_demo.sh
# 真实 VAD/ASR 可选：P7_MODE=duplex P7_AEC_CHECK=1 P7_VAD=silero P7_ASR=faster-whisper P7_ASR_LANGUAGE=zh bash scripts/run_p7_demo.sh
```

**外放扬声器、安静房间、正常音量**；用耳机测 AEC 会假通过，不作为验收。

### D1 连接与初始状态

点“连接并开始”后：模式必须显示 `duplex`；AEC 药丸显示“待检查”；此时服务端 `bargein_allowed=false`（打断判定禁用，日志里会说明）；即使你说话，代理正在说话时也不会自动被你的声音打断。

### D2 AEC 回环检查

1. 点页面“**AEC 回环检查**”。浏览器会播放一段约 1.5 秒的 440Hz 参考音（应能听到），同时上传麦克风；**检查期间不要说话**。
2. 约 2 秒后日志出现 `aec_probe`、`aec_result`（含 `passed/corr_max/lag_ms/echo_ratio/bargein_allowed`）。
3. 判定：
   - **通过**：AEC 药丸“通过”，`bargein_allowed=true`，可进入 D3；
   - **未通过**：日志/药丸显示未通过（检测到系统回声；`corr_max ≥ 0.5 且 echo_ratio ≥ 0.2`），打断保持禁用；换更安静环境/调整音量后重试；仍失败则**记录结果并保持 ptt**（不得手动加 `--aec-ok` 绕过）；
   - 若听不到参考音：先查系统输出音量/Chrome 站点声音/`AudioContext` 是否被阻塞，修好再判定，否则本项无效。
4. 记录本次 `corr_max`、`lag_ms`、`echo_ratio`、`passed`、是否启用打断。

### D3 打断与附和行为

先在 AEC 通过后（否则自动打断被禁用，只测按钮）：

1. 让用户说一句能触发回复的话（例如“请介绍一下你自己，多说一点。”）。等待代理开始说话（浏览器 TTS 或 `P7_TTS=piper` 播放中）。
2. 在代理说话期间，持续说非附和内容（例如“**等等，先停一下，我需要补充一下**”）约 0.6 秒以上。期望：
   - 播放**立即停止**；
   - 决策表出现 `speaking→interrupted action=hold`，备注 `sustained_user_speech`（或 SFT 头直接 hold/yield）；
   - 事件日志/时间轴有 `bargein`、`tts_cancel`、`llm_cancel`（`dropped_chars` 记录未完成文本）、`agent_turn_end cancelled`；状态随后 `interrupted→yielding→listening`；
   - 不应自动重新回答同一句（同 utterance 抑制）。
3. 附和测试：在代理说话期间说“**嗯嗯**”或“好的”（短附和）。期望：**不打断**，代理继续说完；决策表不应出现 `sustained_user_speech`/`bargein`。
4. 按钮测试：在代理说话期间点“**停止播放 / 打断**”。期望：播放立即停、生成取消、日志 `bargein source=client`；点完不应立刻重复回答同一句。
5. 若 AEC 未通过，跳过自动打断测试，只测按钮取消；记录“已回退 ptt/仅按钮取消”。

### D4 3+ 轮连续对话

在 duplex 模式（AEC 通过）下，等代理每轮说完后再说下一句，共做 3 轮（可说“第一个问题：…”“第二个问题：…”“第三个问题：…”）。期望：每轮都有 committed → speak → TTS 播放 → agent_turn_end completed；3 轮不串话、不重复抢话；时间轴中 `asr_committed`、`agent_turn_start`、`agent_turn_end` 各 3 次左右（无自动重复）。

### D5 结束与核对

点“结束会话”；跑 §2 核对命令。期望对齐无“未通过”（浏览器 TTS 时 `playback_position` 不适用；若用 `P7_TTS=piper`，`--strict` 应通过）；检查时间轴里有 `bargein`、`llm_cancel`、`tts_cancel`、`decision` 的 `fallback_reason=sustained_user_speech`、`state_update` 的 interrupted/yielding/listening。

## 6. Case E：服务端 Piper 流式 TTS（英文声音）

```bash
P7_TTS=piper \
P7_STUB_ASR_PHRASE="Hello, please introduce yourself." \
P7_LLM_REPLY="Hello. This is a local streaming text to speech test." \
bash scripts/run_p7_demo.sh
```

1. 连接后按住说话（stub ASR 固定输出英文短语），松开；期望：助手回复英文文本由 **服务端 Piper 合成**，通过 WebAudio 队列播放（应能听到，**不是**浏览器 SpeechSynthesis）；播放状态显示“服务端 TTS”；日志出现 `tts_chunk`、`tts_done`、`llm_done`、`playback_event`。
2. 说话期间/播放期间点“停止播放 / 打断”：音频队列立即清空，日志 `bargein/tts_cancel/llm_cancel/agent_turn_end cancelled`。
3. 结束会话；跑核对命令，并试 `--strict`：
   ```bash
   PYTHONPATH=.cache/vendor:. python3 tools/align_audio_timeline.py \
     --session .cache/p7/sessions/<id> --strict
   ```
   期望“通过”，`playback_position` 有数值且偏差 ≤100ms（自动冒烟场景 `tts_piper` 实测 0ms）。
4. 限制：默认声音是英文 LJSpeech；中文文本会发音不佳；中文服务端 TTS 需先选许可可接受的中文声音（当前未下载）。duplex/AEC 场景可同样叠加 `P7_MODE=duplex P7_AEC_CHECK=1 P7_TTS=piper` 测试。

## 7. Case F：Android Chrome（`adb reverse`）

前置：Android 手机 + USB 调试 + Chrome；adb 已安装（Windows 或 WSL）。服务运行在 WSL `127.0.0.1:8000`；先确保**Windows 侧** `http://localhost:8000/health` 可达（见 §1.4），因为 `adb reverse` 通常由 Windows 的 adb 执行，手机 localhost:8000 会转到 Windows localhost:8000。

1. `adb devices` 能看到已授权设备。
2. 执行反向转发（Windows 或 WSL 上 adb 均可，按实际环境）：
   ```bash
   adb reverse tcp:8000 tcp:8000
   adb reverse --list
   ```
3. 手机 Chrome 打开 `http://localhost:8000/`（**必须 localhost** 才是安全上下文；不要用 `http://<LAN IP>:8000`，那会没有 getUserMedia）。
4. 重复 Case B（ptt）；可选让手机在同一 Wi-Fi/转发的会话里做 duplex + AEC 回环（手机外放；记录 AEC 结果）。测试 3 轮左右，授权麦克风；观察移动端布局是否可用。
5. 结束：手机点“结束会话”；清理 `adb reverse --remove tcp:8000`。记录 session_id/log_hash 与任何异常。
6. 若 Windows 的 adb 无法把端口转进 WSL：可在 Windows 上用 §1.4 的 `netsh portproxy` 把 Windows localhost:8000 转到 WSL，再 `adb reverse`；或改在能访问设备的机器上运行服务。不要直接把服务用 HTTP 暴露到局域网给手机（非安全上下文，getUserMedia 会被拒）。

## 8. Case G：iPhone Safari（HTTPS + 用户手势，最后做）

iPhone 上 `getUserMedia`/AudioContext 需要 **HTTPS + 用户手势**。当前服务端已支持 TLS 参数；`run_p7_demo.sh` 用 `P7_SSL_KEYFILE`/`P7_SSL_CERTFILE` 传入（两者必须成对）。只在受信局域网/临时隧道内使用，用完关闭并删除证书/隧道。

1. 生成证书（mkcert；若本机没有 mkcert 先按其官方方式安装）：
   ```bash
   mkcert -install
   # 把 <HOST_IP> 换成 iPhone 能访问到的地址（Windows/局域网 IP，或端口转发后的主机 IP）
   mkcert <HOST_IP> localhost 127.0.0.1
   # 生成例如 <HOST_IP>+2.pem（证书）与 <HOST_IP>+2-key.pem（私钥）
   mkcert -CAROOT  # 找到 rootCA.pem
   ```
2. 启动 HTTPS 服务（绑定可达地址；WSL2 若需从手机访问，先用 `netsh interface portproxy` 把 Windows 侧地址转到 WSL，并放行防火墙，仅受信网络）：
   ```bash
   P7_HOST=0.0.0.0 P7_PORT=8443 \
   P7_SSL_KEYFILE=/path/to/<HOST_IP>+2-key.pem \
   P7_SSL_CERTFILE=/path/to/<HOST_IP>+2.pem \
   bash scripts/run_p7_demo.sh
   ```
3. 把 `rootCA.pem` 传到 iPhone（AirDrop/邮件/本地文件）→ 安装描述文件 → **设置 > 通用 > 关于本机 > 证书信任设置** 里对 mkcert 根证书开启完全信任。
4. iPhone Safari 打开 `https://<HOST_IP>:8443/`，点“连接并开始”（这就是用户手势），允许麦克风。
5. 先做 PTT（Case B 的等价项）；若要做 duplex/AEC，点“AEC 回环检查”。iOS 上 SpeechSynthesis 与麦克风可能冲突/不响：可改用服务端 TTS：
   ```bash
   P7_TTS=piper P7_HOST=0.0.0.0 P7_PORT=8443 P7_SSL_KEYFILE=... P7_SSL_CERTFILE=... bash scripts/run_p7_demo.sh
   ```
   服务端 PCM 走 WebAudio，避免 SpeechSynthesis 抢占音频；若仍阻塞，记录错误并保持 PTT（docs/P7.md：iPhone 阻塞不阻塞桌面/Android 验收）。
6. 清理：停止服务；删除临时隧道/端口转发；按需移除 iPhone 上的描述文件/信任；不要把证书私钥/录音入库或外传。

## 9. 结果记录（填 `reports/p7_1_manual_acceptance.md`）

每个 Case 记录：操作人/日期、设备与浏览器版本、启动命令/环境变量、期望、实际、`pass/fail/blocked`、`session_id`、`log_hash`、align 摘要（最大偏差/阈值）、问题与截图位置。失败时附：

- 页面日志/决策表最后几行；
- `.cache/p7/sessions/<id>/server.log` 尾部（不要贴任何凭据）；
- 你听到/看到的现象与时间；
- 对齐检查报告（`--report` 输出或屏幕内容）。

**不要**把 `.cache` 下的录音/时间轴/模型提交入库；**不要**改阈值/绕过 AEC 来“让它过”；失败按 `docs/ROLLBACK.md` 处理并记录。

## 10. 常见失败与处理

| 现象 | 检查/处理 |
|---|---|
| 点连接无麦克风权限/失败 | 必须 `http://localhost` 或 HTTPS；Chrome 站点设置里允许麦克风；重开页面 |
| 浏览器 TTS 没声音 | 系统无声/缺语音包；Windows Chrome 用系统语音；Linux 用 `P7_TTS=piper` |
| 服务端 TTS 没声音 | 确认 `P7_TTS=piper`、播放状态“服务端 TTS”；点页面后 AudioContext 应恢复；查 Chrome 控制台/`server.log`；确认 `.cache/models/piper/...onnx` 存在 |
| 说话没反应 | 检查 VAD 药丸/麦克风输入；`P7_VAD=silero` 时提高音量；可改 `P7_VAD_THRESHOLD=0.4` 并记录 |
| ASR 慢/识别差 | CPU base 模型预期延迟；改用 `P7_ASR_LANGUAGE=zh/en`；安静环境；等 committed；查 `server.log` |
| AEC 检查失败 | 外放扬声器、安静房间、音量适中（不要耳机测）；重试；仍失败保持 ptt，记录 corr/ratio，不要加 `--aec-ok` 绕过 |
| AEC 通过但打断不触发 | 必须 duplex + AEC 通过；持续非附和说话 >600ms；看决策备注是否 `sustained_user_speech`；也可点“停止播放/打断”验证取消 |
| 代理重复回答同一句 | 记录 session/log_hash；检查决策表/时间轴；属 bug，提 issue，不要手工改状态 |
| 找不到 timeline | 看“已连接 <id>”药丸；`.cache/p7/sessions/<id>/`；会话需正常结束或断开 WS 后由服务端收尾 |
| 端口被占 | `P7_PORT=8010` 换端口；`ss -ltnp | grep 8000` 查占用 |
| Windows 打不开 localhost | §1.4 的 WSL→Windows 端口转发；确认 Windows 侧 `curl http://localhost:8000/health` |
| Android 打不开/无麦克风 | 必须手机 `http://localhost:8000/` + `adb reverse`；Windows→WSL 转发；不要用 LAN IP HTTP |
| iPhone 无法 getUserMedia | 检查 HTTPS 证书信任 + 是否点击了“连接并开始”（用户手势）；iPhone 最后做，阻塞可记录并降级 ptt |

## 11. 完成后

1. 填写 `reports/p7_1_manual_acceptance.md` 并附证据；
2. 更新 `docs/P7.md` §7 状态、`docs/TIMELINE_RESUME.md`、`reports/p7_audio_report.md`（追加人工验收结果）；
3. 在 Timeline 中把 `p71-manual` 标记完成（或记录阻塞项）；
4. 按里程碑 commit + push（只提交报告/文档改动；`.cache` 不入库）。
