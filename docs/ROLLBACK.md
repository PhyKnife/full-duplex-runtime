# 回滚 SOP（P6）

> 原则：可回滚优先；每个回滚动作记录触发信号、时间、涉及 commit/tag、验证结果。任何回滚后都必须重跑测试与审计抽检，不得留下不可复现状态。
> 组件默认值：时机头默认 **SFT 特征头**`runtime/timing_head/weights_v0.1.json`；GRPO 头 `weights_grpo_v0.1.json` 保留但不启用；语义 decoder 基座不加载 LoRA（adapter 只在 `.cache/p5/`）；规则基线始终可用。

## 回滚清单

| # | 组件 | 当前默认 | 回滚动作 | 验证 |
|---|---|---|---|---|
| 1 | 时机策略 | SFT 特征头（`weights_v0.1.json`） | ① 回退到 **规则状态机** `RulePolicy`（`runtime/fsm/rule_fsm.py`，`allow_interrupt=false`，不确定→继续听）或 ② 不启用 GRPO 头、仍用 SFT 头 | `python3 -m replay.cli replay --ir data/derived/interactspeech_val.jsonl --out-log … --report …`（默认规则策略）；`bash scripts/run_p6_local.sh` 审计/门禁 |
| 2 | 置信度回退 | HeadPolicy 按 argmax；阈值回退见报告 | 误打断风险升高时开启阈值回退（低置信度→`fallback_action(state)`，即继续听/让出） | 阈值表见 `reports/interactspeech_val_comparison.md`、`reports/p4_grpo_report.md` |
| 3 | 语义 decoder | 基座 `Qwen3-4B-Instruct-2507`（无 adapter） | 不加载 LoRA adapter：`tools/run_p0_baseline.py` 不传 `--lora-adapter`；删除/忽略 `.cache/p5/lora_adapter.pt`（不入库） | `python3 tools/run_p0_baseline.py --compare reports/p0_base_baseline_metrics.json --report reports/p0_recheck.md --metrics reports/p0_recheck_metrics.json`（数值应回到基线） |
| 4 | 流式/KV | P2 缓存截断逻辑（`runtime/kv/cache_utils.py`） | 若回滚首 token 一致率异常/缓存错误：改用全量重算（放弃缓存复用），或关闭 chunked prefill（chunk 设为 >= prompt 长度） | `bash scripts/run_streaming_demo.sh` 对照 19/20 首 token、logits 差；`tests/test_kv_utils.py`、`tests/test_p2_helpers.py` |
| 5 | 事件 IR / schema | IR v0.1（`runtime/events/ir.py`、`schema/events/v0.1/`） | 回退到 tag `demo-v0.2`/`demo-v0.1` 的 IR 实现；改语义/枚举必须升版本 | `python3 -m replay.cli validate --ir data/seed/episodes.jsonl`；`tests/test_ir.py`、`test_schema.py` |
| 6 | 训练/蒸馏 | P5 pilot LoRA（adapter 存主机 `.cache`，不入库） | 不加载 adapter 即回退到基座；重训时用 `p5_lora_config.json` 的配置与 adapter sha256 对照 | `reports/p5_semantic_compare.md`（≥0.98×）；重跑 `bash scripts/run_p6_local.sh` |
| 7 | 多教师路由/加权 | 域路由 + 动态加权；冲突率>0.5 自动切断加权 | 已是内置回退：冲突率高 → 单教师；人工可强制单教师（改 `--primary-*` 或 `primary_by_domain`） | `reports/p5_compatibility_report.md` 的 `weighting_disabled` |
| 8 | 代码/发布 | main 分支 + tag `demo-v0.1`/`demo-v0.2` | `git revert <commit>`（不要强推历史）；紧急回退 `git checkout <tag>` | `python3 -m unittest discover -s tests -t .`；`bash scripts/run_p6_local.sh` |
| 9 | 语音闭环（P7.0/P7.1 自动部分） | `web/p7` + `runtime/audio` + 本地服务端（默认本机、**纯新增文件，未改 IR/FSM/时机头权重/数据**）；服务端 TTS 默认关闭（`--tts browser`），Piper 仅 `.cache` 模型 | ① 不启动 `scripts/run_p7_demo.sh` 即无语音链路；② `git revert <P7.0/P7.1 commit>` 或在旧 tag 工作；③ AEC 未通过/误打断：用 `--mode ptt` 且不加 `--aec-ok`/`--aec-check`（禁用打断判定），或降级 `--bargein-min-user-ms` 调大/停用持续说话护栏；④ 策略异常回退到 `--policy rule`；⑤ 服务端 TTS 异常：切回 `--tts browser`（SpeechSynthesis 兜底）或 `--tts stub` 测试；⑤b 本地 Transformers LLM（4B/tiny）异常或显存不足：回退 `--llm stub`（P7.1/P7.2 协议链路仍可验证）或换 CPU tiny 做接口测试；⑥ 回环/时间轴异常：停 TTS、清队列、会话重置为继续听，按 docs/P7.md §8 处理 | `PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .`；`RUN_REAL=1 bash scripts/run_p7_smoke.sh`；`python3 tools/align_audio_timeline.py --session <dir>`（P7.1 自动场景全过；浏览器模式 playback_position 不适用，需 `--tts piper` 或服务端 TTS 才校验）；`bash scripts/run_p6_local.sh` 确认 P1–P6 不回归 |
| 10 | P8/P9 工程与产品化（断线降级、模拟用户门禁、并发/监控/隐私审核） | `web/p7/app.js` 心跳+手动重连；`runtime/audio/session.py` `on_transport_lost`；`runtime/audio/server.py` `/metrics`、`--max-active-sessions`（默认 0=不限）、`--idle-timeout-s`（默认 0=关）；`audit/privacy_check.py`；文档/报告 | ① 断线/心跳异常或重连风暴：回退 `web/p7/app.js` 到上一 commit（P8 commit 之前无自动重试），服务端保留会话清理；② 并发超限行为异常（误拒绝/未拒绝）：`--max-active-sessions 0` 关闭上限（回退到 P7/P8 行为），并核查 `/metrics` 计数；③ 监控异常或告警误报：不依赖 `/metrics` 做断流判定，按 `docs/P7_1_MANUAL_ACCEPTANCE.md` 人工流程排查；④ 隐私/安全审核失败：**立即停止分发/演示**，修复后重跑 `bash scripts/run_p9_gate.sh`；⑤ 灰度逐级回退见 `docs/P9.md` §4（ptt/rule/browser TTS/stub LLM）；⑥ 代码回退：`git revert <P8/P9 commit>`，不改历史 | `PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .`（156+ 项）；`bash scripts/run_p8_gate.sh`（模拟用户门禁）；`bash scripts/run_p9_gate.sh`（并发/超限/监控/隐私）；`bash scripts/run_p6_local.sh` 确认 P1–P6 不回归 |

## 触发信号 → 动作（对照 docs/PLAN.md §5）

| 触发信号 | 动作 |
|---|---|
| 误打断率 > 1% 或 hold F1 < 0.90 | 强制回退“继续听”：阈值回退 / `RulePolicy` 兜底；若仍超门禁 → 只保留规则版 |
| 语义门禁 MMLU ratio < 0.98 或 GSM8K ratio < 0.98 | 不加载 LoRA adapter；或提高 `P5_KL_COEF`（默认 0.1）重训后重测 |
| KL 上升 / 语义下滑 | 提高 KL 权重或回滚 adapter / checkpoint |
| 多教师冲突率高（> 0.5） | 切断加权，改路由或单教师（已自动） |
| 时机流太重（延迟占比 > 10%）、或 4090 复测超预算 | 缩特征 / 换更小头 / 先回退规则基线 |
| 抢话 | 强制回退“继续听”；记录并补标 |
| 时间轴不统一（P7 后） | 停训/停评，统一时间基准后再继续 |
| 数据量 < 20 条 | 结论标记“无统计意义”，不据此做架构决策、不回滚其它组件 |
| 无 AEC / TTS 不可取消（P7–P9） | 不上线语音；先完成 AEC 与可取消 TTS |
| 服务端并发拒绝/异常（`sessions_rejected` 升高或 `active_sessions` 不归零，P9） | 检查 `--max-active-sessions` 与客户端重连行为；必要时设 0 关闭上限并重启；记录 `/metrics` 与日志，不自动无限重试 |
| 监控/隐私异常（`/metrics` 暴露转写/音频或隐私审核未通过，P9） | 立即停止演示/分发，按 `docs/P9.md` §3 修复并重跑 `bash scripts/run_p9_gate.sh`；涉及凭据泄露时立即轮换凭据（不在仓库/日志记录值） |
| 遇到未知阻塞 | 停止改动、报告错误与判断，不空转；保持仓库/报告可复现 |

## 回滚后验证（必须，全部通过才算完成）

```bash
python3 -m unittest discover -s tests -t .          # 全量单测
python3 -m replay.cli validate --ir data/seed/episodes.jsonl
bash scripts/run_p6_local.sh                       # 审计抽检 + 门禁报告
# 语义回滚时再跑 P0 对照（需 GPU）：bash scripts/run_p0_baseline.sh
```

- 判据：单测全绿；审计抽检全部通过（字段/哈希/确定性）；门禁报告无“未通过”项。
- 记录：在 `reports/demo_budget.md`（如涉及 GPU 费用）与对应报告里写清回滚原因、时间、commit/tag、验证结果。

## 回滚记录模板

| 时间（UTC+8） | 触发信号 | 回滚动作 | 涉及 commit/tag | 验证结果 | 操作人 |
|---|---|---|---|---|---|
| 待填 | | | | | |
