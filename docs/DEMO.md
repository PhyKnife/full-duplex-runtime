# Demo 说明（验证型 Demo，demo-v0.2）

> 目标：验证 H1 事件窗口可定义且训练/运行时同源、H2 时机决策可学且优于规则基线、H3 可审计可复现。
> 已完成部分：事件 IR、规则状态机、回放器、InteractSpeech 接入、特征时机头、**共享 Qwen3-4B 表征时机头**。
> 尚未做：实时语音链路、KV Cache 打断、GRPO、多教师蒸馏（不在 Demo 验收范围内）。

## 已完成

| 模块 | 位置 | 说明 |
|---|---|---|
| 事件 IR v0.1 | `runtime/events/ir.py`、`schema/events/v0.1/episode.schema.json` | 7 状态、5 动作、语义状态、延迟预算、版本号；校验器 + JSON Schema |
| 规则版状态机 | `runtime/fsm/rule_fsm.py` | 状态归一化与转移；默认不主动打断；不确定时继续听 |
| 回放引擎与 CLI | `replay/engine.py`、`replay/cli.py`、`replay/render.py` | validate / replay / show；逐条决策日志 + log_hash |
| 指标 | `eval/metrics.py` | accuracy、macro-F1、per-class、混淆矩阵、误打断统计、ECE |
| 公开数据集转换 | `tools/convert_interactspeech.py` | 1f/interactspeech → IR（59,020 条 → 47,209 train / 11,811 val episode） |
| 轻量特征时机头 | `runtime/timing_head/` | 56 维特征 + 逻辑回归 + 温度校准；`weights_v0.1.json` |
| 共享表征时机头 | `tools/extract_backbone_features.py`、`tools/train_backbone_head.py` | Qwen3-4B-Instruct-2507 最后一层 last-token hidden（2560 维）+ 15 维可观测时序特征；`weights_backbone_v0.1.npz` |
| 训练/对比脚本 | `tools/train_timing_head.py`、`tools/train_backbone_head.py` | 训练、校准、阈值回退、与规则基线对比 |
| 一键脚本 | `scripts/*.sh` | bootstrap / setup_gpu_env / setup_dsh / run_backbone_head / push_results 等 |
| 报告 | `reports/` | 见下 |

## 数据

- 公开数据集：`1f/interactspeech`（HF），text-and-timeline 发布；派生 IR 与原始数据均不入库（许可证未声明，见 `data/README.md`）。
- 冒烟数据：`data/seed/episodes.jsonl`（合成，4 条 episode，仅测管线）。

## 复现命令

```bash
# 冒烟
python3 -m unittest discover -s tests -t .
python3 -m replay.cli replay --ir data/seed/episodes.jsonl --out-log reports/replay_log.jsonl --report reports/demo_report.md
python3 -m replay.cli show --ir data/seed/episodes.jsonl --episode seed-zh-bargein-002 --policy rule

# 公开数据集（先按 data/README.md 下载并转换）
python3 -m replay.cli replay --ir data/derived/interactspeech_val.jsonl --out-log reports/interactspeech_val_rule_log.jsonl --report reports/interactspeech_val_rule_report.md
PYTHONPATH=.cache/vendor python3 tools/train_timing_head.py

# 共享 backbone 时机头（GPU；见 docs/RUN_ON_REMOTE.md）
bash scripts/run_backbone_head.sh      # 或 scripts/run_backbone_and_push.sh
```

## 结果 A：全量 val（95,858 决策点，特征时机头）

| 指标 | 规则基线 | 特征时机头 |
|---|---|---|
| 准确率 | 96.7% | 99.2% |
| macro-F1（有支持类） | 0.657 | 0.980 |
| hold (让出话轮) F1 | 0.000 | 0.955 |
| hold precision / recall | 0.000 / 0.000 | 0.914 / 0.999 |
| ECE（校准后） | — | 0.006（T=1.55） |

## 结果 B：共享表征子集对比（val 1000 episode / 8,754 决策点；训练 2000 episode / 17,205 决策点）

| 指标 | 规则基线 | 特征时机头 | 共享表征时机头 |
|---|---|---|---|
| 准确率 | 82.8% | 96.4% | **99.9%** |
| macro-F1 | 0.613 | 0.965 | **0.999** |
| hold F1 | 0.000 | 0.968 | **0.997** |
| hold precision / recall | 0 / 0 | 0.939 / 0.999 | **0.996 / 0.999** |
| ECE（校准后） | — | — | 0.0006（T=1.10） |

共享表征头只用可观测信息（state、文本、时序、partial text），不使用 requires_response / user_cue 等标注派生字段；在此口径下优于使用标注字段的特征头。

## 阈值与回退

阈值 τ 从 0 到 0.95 的结果见 `reports/interactspeech_val_comparison.md` 与 `reports/backbone_head_report.md`。全量 val 中 τ=0.90 时 macro-F1 0.986、hold precision 0.956、回退比例 0.6%；子集上基本不触发回退。

## 限制（结论只在此范围内成立）

- **子集偏差**：共享表征用的是文件顺序前 2000/1000 个 episode，hold 占比 17%（全量 val 为 3.3%），与全量指标不可直接比较。
- `user_partial_text` 取完整用户话轮前 5 词（近似 oracle 部分文本），真实系统需要增量 ASR。
- 数据集无 agent 主动附和样本，`backchannel` 类无支持；无 agent 打断 user 样本，`interrupt` 类无支持。
- 未使用音频/声学特征；未做 GRPO/蒸馏训练。
- 标签由 InteractSpeech 标注推导（非人工逐点标注）。
- 规则基线 100% 状态一致率，时机头 99.0%（其误判会改变后续状态）。

## 版本记录

- `demo-v0.1`：事件 IR + 规则状态机 + 回放器 + InteractSpeech 接入 + 特征时机头（f287c08）。
- `demo-v0.2`：加入共享 Qwen3-4B 表征时机头、对比报告、预算记录与脚本。

