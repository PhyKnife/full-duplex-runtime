# P9 公网部署与隐私合规自评清单（供人工评审；**不是评审结论**）

> 状态（2027-01-02）：**已跳过评审（用户决定）**：本项目按**实验用项目**推进，暂不做公网部署/生产发布，也不宣称合规通过；本文保留为将来公网部署前的评审清单（届时仍需完成人工评审）。本文只整理事实、自动检查结果与待评审问题，不构成法律意见。
> 配套：`audit/privacy_check.py`、`reports/p9_privacy_security_audit.md`、`reports/p9_gate_report.md`、`docs/P9.md`、`docs/ROLLBACK.md`、`tools/p7_cleanup_sessions.py`。

## 1. 范围与上线前提

- 本清单针对“语音 MVP 公网部署/隐私合规人工评审”。当前状态：服务端默认仅本机 `127.0.0.1`；P7.1 人工验收 B–F 于 2027-01-02 通过（iPhone G 由用户决定跳过，未测、不计通过）；P7.2 正式门禁（4090 Qwen3-4B + 真实 VAD/ASR + 真机 + 更多样本）未完成；**语音 MVP 退出仍阻塞**。
- 公网上线前必须：明确部署主体/联系人/用途与告知同意；加访问控制（当前无内置登录鉴权）、TLS、反向代理/限流；确定保留期与删除流程；完成本评审；重跑安全门禁与回归。

## 2. 数据清单（本地最小化）

| 数据 | 位置/形式 | 是否入库 | 是否含录音 | 备注 |
|---|---|---|---|---|
| `audio.wav` | `.cache/p7/sessions/<id>/audio.wav`（仅 `--save-audio`/`P7_SAVE_AUDIO=1` 时写出，**默认关闭**） | 否 | 是（原始麦克风 PCM） | 敏感度最高；调试用完应清理 |
| `timeline.jsonl` | `.cache/p7/sessions/<id>/timeline.jsonl` | 否 | 否（含 ASR 转写/代理回复文本/决策/AEC 统计） | 含会话文本，按个人信息对待；`log_hash` 可复算 |
| `metrics.json` | 同上 | 否 | 否 | 记录类型计数 + log_hash |
| `server.log` | `.cache/p7/sessions/<id>/server.log` | 否 | 否 | 调试日志 |
| `/metrics`、`/health` | HTTP JSON | — | 否 | 无转写/音频；仅计数/配置/耗时 |
| 启动配置/模型 | `.cache/models/...`、`.cache/vendor/` | 否 | 否 | 本地文件，不入库 |
| 离线语义评估缓存 | `.cache/p7/...` | 否 | 否 | 仅离线工具使用（Qwen API 需显式 key，不在在线路径） |

## 3. 采集、告知与同意

- 麦克风只在用户点击“连接并开始”并授权浏览器麦克风后采集；无自动启动/后台采集；不采集账号身份；`session_start.client` 记录浏览器 UA 与会话时间。
- 在线 VAD/ASR 需要采集音频；录音落盘仅调试开关开启时发生（默认关）。公网部署前建议：明示用途/保留期/删除方式并取得同意（同意文本、法律依据与留存期限待评审确定）。
- AEC/NS/AGC 依赖浏览器能力与用户授权；AEC 回环未通过不启用自动打断（保持 PTT）。

## 4. 传输与部署安全

- 默认 `--host 127.0.0.1`；远程/局域网需 HTTPS（`P7_SSL_KEYFILE/P7_SSL_CERTFILE`；mkcert 仅受信设备）与受控网络；不要直接 HTTP 暴露给手机/公网。
- 当前**无内置用户鉴权/授权/配额（除 `--max-active-sessions`）**：公网部署前需在反向代理/网关加认证、TLS、限流、访问审计；端口用完关闭；证书与私钥不入库。
- 客户端 5s 心跳/15s 超时断线停播；服务端 `--idle-timeout-s` 默认关闭；`transport_lost` 取消生成但保留时间轴（`log_hash` 可复算）。
- 在线路径无外部云 API：`runtime/audio/*` 与 `web/p7/*` 仅本地模型/浏览器能力；离线语义工具（`tools/run_p5_*`、`tools/run_p7_semantic_eval.py`）需显式 key 且不在在线路径。

## 5. 存储、保留与删除

- 所有会话产物在本地 `.cache/p7/sessions/<id>/`，`.gitignore` 覆盖 `.cache/`；`audit/privacy_check.py` 自动检查无音频/模型二进制/时间轴/凭据入库。
- 清理工具：`tools/p7_cleanup_sessions.py`（默认 **dry-run**；只处理 root 下直接子目录；拒绝符号链接/`..`；`--apply` 需 `--older-than-days` 或 `--session`）。本地 2027-01-02 现状：221 个会话/46.8MB，`--older-than-days 14` 匹配 0 个（仅数据量，不是保留期决策）：
  ```bash
  PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --older-than-days 14          # 查看计划
  PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --older-than-days 14 --apply  # 确认后删除
  PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --session <id> --apply
  ```
- **待评审确定**：保留期（建议录音默认不落盘；若开启尽快删除；时间轴/转录短期保留并设上限）、备份/导出、删除请求响应、日志级别与轮转。当前未实现自动过期/定时清理（工具为手动、需显式 `--apply`）。

## 6. `/metrics` 与审计

- `/metrics`/`/health` 只返回计数/配置/耗时，不含转写/音频/凭据；`/metrics` 无鉴权，公网部署前应仅内网/鉴权访问。
- 决策时间轴记录事件/置信度/动作/延迟/版本，可审计；人工验收记录 `reports/p7_1_manual_acceptance.md` 为用户本地文件，不提交。自动隐私审核见 `reports/p9_privacy_security_audit.md`（6 项，信息项不判失败）。

## 7. 第三方组件与模型许可（对外分发前复核）

| 组件 | 代码许可 | 模型/资产许可 | 状态 |
|---|---|---|---|
| Silero VAD | MIT | 模型随包（许可需复核） | 本地 `.cache`，不入库 |
| faster-whisper | MIT | Whisper 权重许可以模型卡为准（仓库不收录模型） | 同上 |
| Piper / piper-tts 1.2.0 | MIT；piper-phonemize 1.1.0 MIT | `en_US-ljspeech-high` 模型卡 LJSpeech public domain（HF 仓库 MIT）；中文声音许可 Unknown 未下载 | 不升 1.9.x（GPL-3.0-or-later） |
| Qwen3-4B（4090 可选） | 以模型卡为准 | 以模型卡为准（仓库不收录模型） | 对外分发/商用前复核 |
| 浏览器 SpeechSynthesis | 浏览器内置 | 由浏览器/OS 提供 | 兜底 |

> 注：以上为仓库当前记录，不构成法律意见；公网发布前应让评审人确认。

## 8. 待人工评审确认的问题（阻塞项）

1. 部署主体、用途、服务对象与合法处理依据；用户告知/同意文本与展示位置。
2. 保留期与删除 SLA（录音/时间轴/日志）；是否开启录音及更严格的开关/加密/水印。
3. 公网访问控制方案（认证/授权/限流/审计/防滥用）与网络边界；`/metrics`、`/health` 暴露范围。
4. 事件响应与联系人；数据主体访问/删除请求流程；是否涉及跨境/第三方处理者。
5. 模型/声音许可复核（含分发方式与商用范围）；端侧浏览器权限与隐私提示。
6. P7.2 正式门禁（4090 4B+真实 VAD/ASR+真机+更多样本）完成后再做最终上线评审；在此之前**不宣称语音 MVP 通过/合规通过**。
7. 真实网络抖动/丢包/WebRTC/Opus 评估（当前 WebSocket PCM16 仅本地/受信隧道；公网需评估带宽、抖动缓冲与降级）。

## 9. 复现/检查命令

```bash
bash scripts/run_p9_gate.sh
PYTHONPATH=.cache/vendor:. python3 -m audit.privacy_check \
  --report reports/p9_privacy_security_audit.md \
  --metrics reports/p9_privacy_security_audit.json
PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --older-than-days 14   # dry-run
```
