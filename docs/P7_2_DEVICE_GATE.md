# P7.2 正式门禁执行清单：4090 + 真机（2027-01-02，给操作人）

> 目标：补齐 P7.2 仍缺的 **4090 Qwen3-4B + 真实 VAD/ASR + 真机（Windows Chrome 真实麦克风/外放）** 门禁；收集 session/log_hash、AEC、align、墙钟延迟与人工听感。
> 范围/口径不变：P7.1 人工验收 A–F 已通过（iPhone G 由用户决定跳过）；**阈值不因本次结果修改**：align `vad_asr_end` ≤150ms、`decision_audio_lag` ≤150ms、`playback_position` ≤100ms（Piper 服务端 TTS；浏览器 TTS 不适用）、P8 门禁打断响应（hold→停播上报）≤200ms、让出判定 ≤900ms、接话 ≤2000ms、TTFT ≤300ms；P7 首音频暂定合计目标 ≤1.5–2.0s。
> 未达标/异常如实记录，**不宣称通过**；不贴凭据/私钥；模型/录音/`.cache` 不入库；不改 `docs/P7_1_MANUAL_ACCEPTANCE.md`。
> 配套工具：`tools/p7_2_device_evidence.py`（汇总组件/AEC/align/审计/墙钟指标）、`tools/align_audio_timeline.py`、`tools/p7_latency_report.py`、`reports/demo_budget.md`（费用/时长）。

## 0. 新 GPU 镜像：一键准备 + 启动（推荐，2027-01-02）

换用**新 GPU 镜像/新租用实例**时，用 `scripts/run_p7_2_device_gate_gpu.sh` 一次完成：拉代码 → `scripts/setup_gpu_env.sh`（torch/CUDA）→ `P7_DEPS=full P7_ASR_MODEL=small bash scripts/setup_p7_env.sh`（P7 语音依赖 + faster-whisper small）→ 缺失时 `scripts/download_model.sh` 下载 Qwen3-4B → 检查 `nvidia-smi`/torch CUDA/4B/ASR/Piper 模型 → 启动服务（Qwen3-4B cuda/bfloat16 + Silero VAD + faster-whisper + `P7_POLICY=sft`；ptt 或 duplex+AEC）→ 等 `/health` 的 `llm_preloaded=true` 并打印健康摘要、SSH 隧道与证据回收命令。

```bash
# 全新实例（还没有仓库）：
git clone https://github.com/PhyKnife/full-duplex-runtime.git /root/full-duplex-runtime
cd /root/full-duplex-runtime
bash scripts/run_p7_2_device_gate_gpu.sh check    # 只准备/检查环境与模型，不启动服务
bash scripts/run_p7_2_device_gate_gpu.sh ptt      # 阶段 A：真机 PTT（默认）
bash scripts/run_p7_2_device_gate_gpu.sh duplex   # 阶段 B：真机 duplex + AEC
P7_TTS=piper bash scripts/run_p7_2_device_gate_gpu.sh ptt   # 服务端 Piper PCM（可选）
```

可调环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `P7_GATE_SKIP_SETUP` | `0` | `1`=跳过 git pull/GPU+P7 依赖/模型下载（已准备好的镜像） |
| `P7_GATE_PULL` | `1` | `0`=不 git pull |
| `P7_GATE_SKIP_GPU_ENV` | `0` | `1`=跳过 `scripts/setup_gpu_env.sh` |
| `P7_AUTO_DOWNLOAD` | `1` | `0`=4B 缺失时不自动下载（直接报错） |
| `P7_TTS` | `browser` | `browser` 或 `piper`（Piper 需声音模型，缺失会报错并提示） |
| `P7_ASR_MODEL` | `small` | faster-whisper 模型；缺失会报错并提示下载命令 |
| `P7_ASR_DEVICE` | `cuda`（门禁脚本默认；server 默认 `cpu`） | faster-whisper 设备。4090 上 GPU 显著降低 ASR 收尾/首音频延迟；预检失败会报错，可显式 `cpu` 回退但很慢 |
| `P7_ASR_COMPUTE_TYPE` | `int8_float16`（cuda）/`int8`（cpu） | faster-whisper 计算类型 |
| `P7_PORT` | `8000` | 监听 `127.0.0.1:PORT`（仅本机，不公网暴露） |
| `P7_LLM_MODEL` | `.cache/models/Qwen3-4B-Instruct-2507` | 4B 模型目录 |
| `P7_LLM_MAX_NEW_TOKENS` | `96` | 最大生成 token 数 |
| `P7_GATE_SETUP_TIMEOUT_S` | `7200` | 单步准备（torch/P7 依赖/模型下载）超时秒数（`0`=不限时），超时会明确报错退出 |

服务日志写到 `.cache/p7/gate/p7_2_gate_<phase>_<时间>.log`；脚本在前台 `wait`，**Ctrl-C 停止服务**（trap 清理）。
`check` 模式只做环境/模型检查并退出（不启动服务）；若已手动装好依赖/模型（见下方 §0 手动命令），可用 `P7_GATE_SKIP_SETUP=1` 直接跳过准备。
模型/依赖/录音只在 `.cache`，**不入库**；本脚本不替代正式门禁，真机操作与回传仍按本文件 §1–§6 执行。

**安装 torch 看起来“卡住”怎么办（2027-01-02 补充）**：`setup_gpu_env.sh` 会安装与驱动匹配的 CUDA torch（4090 典型 `torch==2.6.0+cu124`）及 nvidia-* 依赖，下载约 **1–3GB、通常数分钟**（慢网络下可能 10 分钟以上）。现在已移除 `--quiet`（pip 会显示下载进度），并在安装前打印提示；单步默认 7200s 超时（`P7_GATE_SETUP_TIMEOUT_S`，`0`=不限时），不会无限等待；超时只中止当前进程，已下载内容保留。
- **4B 模型约 8GB**（`download_model.sh`），慢链路可能 30 分钟以上；超时/中断后分片保留在 `.cache/models/Qwen3-4B-Instruct-2507/.cache/huggingface/download/`（含 `.incomplete`），重跑脚本会按 `Range` 断点续传，不要删目录重下。进度条已到 `7.35/8.06GB` 之类时更应直接重跑续传。
- **`config.json` 存在 ≠ 模型完整**（HF 会先落盘小文件）：用 `MODEL_DIR="$PWD/.cache/models/Qwen3-4B-Instruct-2507" bash scripts/download_model.sh --check` 查看（检查 `config.json`、index 引用的全部分片存在、逐分片解析 safetensors 头并核对文件长度 ≥ 头声明的数据长度、tokenizer 文件存在；残留 `.incomplete` 只告警、不判失败）。**不要用 index 的 `metadata.total_size` 当文件字节数**：官方 Qwen3-4B-Instruct-2507 的 `total_size`=8,045,591,552，而 3 个分片文件实际大小之和=8,044,982,000（相差 609,552 字节），2027-01-02 曾因此把完整模型误报为 `权重未下完: 8044982000 / 8045591552`。该模型应为 3 个分片（3.96GB+3.99GB+99.6MB ≈8.06GB）+ index + config + tokenizer；`--check` 会打印具体缺哪个分片/截断字节数，门禁失败消息也给出该诊断命令。门禁脚本已改用该检查，不完整会自动续传而不是误报“已存在”。
- **新镜像缺 `numpy` 等基础运行时依赖**（2027-01-02 实测：`silero_vad` 实例化时报 `No module named 'numpy'`）：`setup_p7_env.sh` 现在会显式补齐 `numpy/pyyaml/tqdm/huggingface_hub/safetensors/packaging/requests`（语音包仍是 `--no-deps` 安装，只补运行依赖、不触发 torch 重装），并在 `transformers` 导入失败且有 torch 时清理旧 `tokenizers` 并重装 `transformers`；`setup_gpu_env.sh` 在**系统自带 CUDA torch 而跳过 torch 安装**时也会另装 `transformers`（按自身依赖解析）与 `accelerate`（`--no-deps`，避免 pip 重复装 torch）；`check` 阶段会预检 `numpy/transformers/silero_vad/faster_whisper`，缺失时直接报错并提示补齐。
- **`tokenizers` 版本冲突**（2027-01-02 实测：`transformers` ImportError `tokenizers>=0.23.1,<0.24.0 ... found tokenizers==1.0.1`）：原因是脚本曾无版本约束安装 `tokenizers` 拉到 1.x。现已改为**不单独无约束安装 `tokenizers`**，统一由 `transformers` 的依赖约束解析；重装前会清理 `.cache/vendor` 里不兼容的旧 `tokenizers`（避免残留 1.x 覆盖新装 0.23.x）。`faster-whisper` 的 `tokenizers<1` 约束与 transformers 的 `0.23.x` 区间相容。
- **新镜像无 `curl` / Piper 不可用**（2027-01-02 实测）：`setup_p7_env.sh` 下载冒烟样本与 Piper 声音模型时优先 `curl`，无 `curl` 时改用 `python3 urllib` 回退（不再报 `curl: command not found`）。`piper-phonemize==1.1.0` 只有部分 Python 版本的 wheel（例如 cp310；Python 3.12+ 没有），所以新镜像上 `P7_TTS=piper` 可能装不上；这只是**警告**，默认 `P7_TTS=browser` 的 P7.2 真机门禁与自动测量不受影响。若显式 `P7_TTS=piper`，门禁 `check` 会预检 `import piper` 并提前报错（需换 Python 3.10/3.11 环境，或改用浏览器 TTS）。
- **本机访问 `127.0.0.1:8000` 超时（云平台远程隧道）**（2027-01-02 实测：4090 上 `ss` 显示 `127.0.0.1:8000` LISTEN，但本机 curl 超时 0 字节）：门禁默认只绑 `127.0.0.1`，云平台隧道/端口映射代理通常从实例外部连，需改用（a）平台 SSH 信息在本机做端口转发：`ssh -N -L 8000:127.0.0.1:8000 -p <SSH端口> <user>@<平台SSH地址>`，或（b）给门禁加 `P7_GATE_BIND_HOST=0.0.0.0`（可配 `P7_PORT=<平台映射端口>`）重跑 `ptt`；注意页面/WS 无鉴权，只临时用于平台隧道，测完立刻 Ctrl-C 并关隧道。**平台对外端口固定为 8080 时**：`P7_GATE_BIND_HOST=0.0.0.0 P7_PORT=8080 P7_GATE_SETUP_TIMEOUT_S=0 bash scripts/run_p7_2_device_gate_gpu.sh ptt`（4090 上 `ss -tlnp | grep :8080` 应显示 `0.0.0.0:8080`；平台隧道远端端口填 8080；浏览器用平台给出的地址，WebSocket 走同源 `/ws`，要求平台隧道支持 WS 升级）。若平台隧道不支持 WebSocket，退回 SSH 转发：`ssh -N -L 8000:127.0.0.1:8080 -p <SSH端口> <user>@<平台SSH地址>` 后访问 `http://127.0.0.1:8000/`。
- **识别/首音频很慢（ASR 跑在 CPU）**（2027-01-02 实测）：`runtime/audio/server.py` 原先把 faster-whisper 硬编码为 `device="cpu"`，即使 4090 也没用 GPU；导致 `asr_commit_after_speech_end_detect_ms` p50 1.6–1.8s / p95 3.3s、首音频墙钟 p50 2.5s+（PTT/duplex 都超暂定 1.5–2.0s）。现已新增 `--asr-device`（server 默认仍 `cpu` 保持兼容）；**门禁脚本默认 `P7_ASR_DEVICE=cuda` + `P7_ASR_COMPUTE_TYPE=int8_float16`**，`run_p7_demo.sh` 传递这两个参数并把 `.cache/vendor/nvidia/*/lib` 加入 `LD_LIBRARY_PATH`（ctranslate2 找 cuBLAS/cuDNN）；`check` 会做 faster-whisper 设备预检（拿不到 GPU 会明确报错，可显式 `P7_ASR_DEVICE=cpu` 回退但慢）。`/health` 新增 `asr_device`/`asr_compute_type`。**2027-01-02 的 PTT/duplex 两次会话是 CPU ASR 的结果，需用 GPU ASR 重跑后再更新延迟数字；对齐违规（首句 1500ms、asr_empty）仍需另行定位。**
- 另开终端确认是否在下载：`ps aux | grep pip`；`du -sh /tmp/pip-* ~/.cache/pip`（下载中会增长）；安装完成后再看 `du -sh .cache/vendor`。超过约 30 分钟仍无进展，按网络问题处理（Ctrl-C 后换镜像/代理）。
- 镜像已有可用 CUDA torch（`python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 输出 True）：直接 `P7_GATE_SKIP_GPU_ENV=1 bash scripts/run_p7_2_device_gate_gpu.sh check` 跳过安装。
- 网络慢/不可达：Python 依赖设 `PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/`；torch 轮子设 `TORCH_INDEX_URL`（验证可用示例：`https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/`，按驱动 CUDA 换 `cu126`/`cu128` 等路径；只设 `TORCH_INDEX_URL` 时会按驱动自动补 `TORCH_SPEC`），或配置代理后重跑；也可 `TORCH_SPEC=torch==...` 覆盖 wheel 版本。
- 无 GPU 的本机：脚本在**任何安装/清理前**就会报错退出（避免误删本地 `.cache/vendor` 的 torch）。

## 0. 4090 准备（一次性）

```bash
cd /root/full-duplex-runtime
git pull
bash scripts/setup_p7_env.sh                       # 完整依赖（Piper/ASR 等）
P7_ASR_MODEL=small bash scripts/setup_p7_env.sh    # 推荐 4090 用 small（已存在则可跳过）
nvidia-smi
ls .cache/models/Qwen3-4B-Instruct-2507/config.json
ls .cache/models/piper/en_US-ljspeech-high/en_US-ljspeech-high.onnx   # 仅 Piper 需要
```

- [ ] 确认 GPU/依赖/模型就绪；[ ] 记下开始时间（结束后填 `reports/demo_budget.md`）。
- 可选：`bash scripts/run_p7_gpu.sh` 先跑 4B 自动测量确认接口（stub VAD/ASR；**不替代真机门禁**）。

## 1. 阶段 A：真机 PTT + 4B（真实 VAD/ASR）

**4090 启动（SSH 终端 1）**——先用浏览器 TTS：

```bash
P7_LLM=qwen3-4b \
P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 \
P7_LLM_DEVICE=cuda P7_LLM_DTYPE=bfloat16 P7_LLM_MAX_NEW_TOKENS=96 \
P7_VAD=silero P7_ASR=faster-whisper P7_ASR_MODEL=small P7_ASR_LANGUAGE=zh \
P7_TTS=browser P7_MODE=ptt \
bash scripts/run_p7_demo.sh
```

可选再跑一次 Piper：把 `P7_TTS=browser` 换成 `P7_TTS=piper`（服务端 PCM 播放；`playback_position` 应通过 `--strict`）。
用 `curl -s http://127.0.0.1:8000/health` 确认 `llm_preloaded`/`llm_load_ms`（模型加载在启动时，不等同首轮回复）；先等 warmup/首轮就绪。

**Windows 本机建隧道（SSH 终端 2）**：

```powershell
ssh -N -L 8000:127.0.0.1:8000 <user>@<4090 公网 IP>
```

**Windows Chrome 打开 `http://127.0.0.1:8000/`**：

1. 点“连接并开始”，允许 Chrome 麦克风；确认识别/回复链路；记录页面 `session_id`。
2. 真机麦克风+外放扬声器，**安静房间**，做 **3 轮 PTT**：每轮按住“按住说话”→说 1–2 句中文（1–3 秒）→松开→**等回复/播放完成**（4B 可能需数秒）→下一轮。
3. 看回复内容是否合理（4B 语义）；浏览器 TTS 是否有声（若无声、或要测服务端 PCM，用上面的 Piper 重启）。
4. 点“结束会话”，记下 `log_hash`。
5. （样本量允许时）重复 2–3 个会话；每个会话都要记 `session_id/log_hash`。

**4090 收集（SSH 终端 1，服务端可保持运行或停止后）**：

```bash
cd /root/full-duplex-runtime
PYTHONPATH=.cache/vendor:. python3 tools/align_audio_timeline.py --session .cache/p7/sessions/<session_id>
# 若本次 tts=piper，加 --strict 应通过；浏览器 TTS 通常非 strict（playback_position 不适用）
PYTHONPATH=.cache/vendor:. python3 tools/p7_2_device_evidence.py \
  --session .cache/p7/sessions/<sidA> --session .cache/p7/sessions/<sidB> \
  --metrics reports/p7_2_device_gate_metrics.json \
  --report reports/p7_2_device_gate_report.md --title "4090+真机 PTT"
```

## 2. 阶段 B：真机 duplex + AEC + 打断/附和/按钮（真实 VAD/ASR + 4B）

停止阶段 A 服务，**4090 重启**：

```bash
P7_LLM=qwen3-4b \
P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 \
P7_LLM_DEVICE=cuda P7_LLM_DTYPE=bfloat16 P7_LLM_MAX_NEW_TOKENS=96 \
P7_VAD=silero P7_ASR=faster-whisper P7_ASR_MODEL=small P7_ASR_LANGUAGE=zh \
P7_TTS=browser P7_MODE=duplex P7_AEC_CHECK=1 \
bash scripts/run_p7_demo.sh
```

（可选 `P7_TTS=piper`；隧道/浏览器同阶段 A。）

操作（真机外放；安静房间）：

- [ ] 点“连接并开始”→ 点“**AEC 回环检查**”，期间保持安静、参考音播放；记录界面 `passed / corr_max / lag_ms / echo_ratio / bargein_allowed`。若失败：如实记录并保持 PTT（不做自动打断）。
- [ ] 3+ 轮连续对话（每轮等代理说完；期望 `agent_turn_end=completed`、不串话/不重复抢话）。
- [ ] 代理说长回复时，说“**等等，先停一下，我需要补充一下**”持续 >0.6s：立即停播；时间轴出现 `bargein`、`tts_cancel`、`agent_turn_end=cancelled` 与 `fallback_reason=sustained_user_speech`（`llm_in_progress=false` 时无 `llm_cancel` 属正常）。
- [ ] 代理说话期间短说“**嗯嗯/好的**”：不应打断、不应另起一轮回复。
- [ ] 点“**停止播放/打断**”：立即停，回合 `stopped`。
- [ ] 点“结束会话”，记 `session_id` / `log_hash`。

收集（同阶段 A；duplex 浏览器 TTS 通常非 strict）：

```bash
PYTHONPATH=.cache/vendor:. python3 tools/align_audio_timeline.py --session .cache/p7/sessions/<duplex_sid>
PYTHONPATH=.cache/vendor:. python3 tools/p7_2_device_evidence.py \
  --session .cache/p7/sessions/<ptt_sid...> --session .cache/p7/sessions/<duplex_sid> \
  --metrics reports/p7_2_device_gate_metrics.json \
  --report reports/p7_2_device_gate_report.md --title "4090+真机 P7.2"
```

## 3. 更多样本（4090 自动扩 p50/p95，非真机；与真机分开标注）

```bash
P7_LLM_MODEL=/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 \
P7_RUNS=10 bash scripts/run_p7_4b_measure.sh     # 10 会话 × 2 轮 llm_local（stub VAD/ASR + 浏览器 TTS 协议）
```

- 已有（2027-01-01/02）10 会话×2 轮与 P8/P9 4B 自动门禁结果；如重跑请另起批次/日期，避免覆盖已有报告。
- **真机 P7.2 样本量建议**：PTT 真机 ≥2–3 会话（≥10 轮）+ duplex 真机 ≥1–2 会话（3+ 轮 + 打断/附和/按钮）；若汇报需要 p50/p95 且 ≥20 条，重复阶段 A/B 多组，并明确区分「真机+4B」/「4090 自动/stub」两类数字。
- 真机样本 + 自动样本都要在 P7.2 报告分开写，不得混算成正式门禁 p50/p95。

## 4. 结果回传（发给我）

- [ ] `session_id` / `log_hash`（阶段 A、B 全部会话）
- [ ] 设备/OS/Chrome 版本；网络方式（Wi-Fi / 手机热点 / 4G；若移动网络，附流量）
- [ ] AEC 结果（`passed/corr_max/lag_ms/echo_ratio/bargein_allowed`）
- [ ] align 结果（非 strict/strict；`vad_asr_end`、`decision_audio_lag`、`playback_order`、`playback_position`）
- [ ] `reports/p7_2_device_gate_metrics.json` / `.md`（工具生成；我可以据此更新 `reports/p7_audio_report.md`、PLAN §4、P7.2 结论）
- [ ] 人工听感/回复质量/打断与附和是否符合预期；任何异常/失败如实记录
- [ ] 4090 使用时长/费用写入 `reports/demo_budget.md`；**停止实例、关闭 SSH 隧道**
- 注意：不贴凭据/私钥；模型/录音/`.cache` 不入库；**不改 `docs/P7_1_MANUAL_ACCEPTANCE.md`**。

## 5. 判定口径（不修改）

| 项 | 口径 | 说明 |
|---|---|---|
| 对齐 | `vad_asr_end` ≤150ms；`decision_audio_lag` ≤150ms；`playback_order` 无违规；Piper `playback_position` ≤100ms | 浏览器 TTS `playback_position` 不适用→strict 未通过属口径 |
| 首音频 | 优先墙钟 `speech_end_detect_to_first_audio_ms` / `ptt_release_to_first_audio_ms`；对照 P7 暂定 1.5–2.0s | `event_t` 口径受音频采样时钟漂移影响，仅诊断 |
| 打断 | hold→客户端 stopped 上报 ≤200ms（P8 门禁）；让出判定 ≤900ms；接话 ≤2000ms；TTFT ≤300ms | 未达标如实记录，不改阈值 |
| 样本 | 真机与自动样本分开；<20 条不做统计/门禁结论 | 结果不替代 P7.1 人工验收记录 |
