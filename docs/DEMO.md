# Demo 说明（验证型 Demo，demo-v0.1）

> 目标：验证 H1 事件窗口可定义且训练/运行时同源、H2 时机决策可学且优于规则基线、H3 可审计可复现。
> 现阶段只做无 GPU 部分；共享 backbone 表征、实时语音链路等 GPU/工程部分待设备就绪后推进。

## 已完成

| 模块 | 位置 | 说明 |
|---|---|---|
| 事件 IR v0.1 | `runtime/events/ir.py`、`schema/events/v0.1/episode.schema.json` | 7 状态、5 动作、语义状态、延迟预算、版本号；校验器 + JSON Schema |
| 规则版状态机 | `runtime/fsm/rule_fsm.py` | 状态归一化与转移；默认不主动打断；不确定时继续听 |
| 回放引擎与 CLI | `replay/engine.py`、`replay/cli.py`、`replay/render.py` | validate / replay / show；逐条决策日志 + log_hash |
| 指标 | `eval/metrics.py` | accuracy、macro-F1、per-class、混淆矩阵、误打断统计、ECE |
| 公开数据集转换 | `tools/convert_interactspeech.py` | 1f/interactspeech → IR（59,020 条 → 47,209 train / 11,811 val episode） |
| 轻量时机头 | `runtime/timing_head/` | 56 维特征 + 多项式逻辑回归 + 温度校准；权重 `weights_v0.1.json` |
| 训练/对比脚本 | `tools/train_timing_head.py` | 训练、校准、阈值回退、与规则基线对比 |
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
```

## 结果（InteractSpeech val，95,858 决策点）

| 指标 | 规则基线 | 时机头 |
|---|---|---|
| 准确率 | 96.7% | 99.2% |
| macro-F1（有支持类） | 0.657 | 0.980 |
| hold (让出话轮) F1 | 0.000 | 0.955 |
| hold precision / recall | 0.000 / 0.000 | 0.914 / 0.999 |
| continue_listen F1 | 1.000 | 0.994 |
| speak F1 | 0.972 | 0.993 |
| 状态一致率 | 100.0% | 99.0% |
| ECE（校准后） | — | 0.006（T=1.55） |

结论：规则基线在“用户开口是附和还是打断”上无法区分（只会继续说话）；加入语义/时序特征的轻量时机头能学会让出话轮，H2 成立（在本数据与特征定义下）。

## 阈值与回退

不确定时回退（朗读：继续听/不抢话），阈值 τ 从 0 到 0.95 的结果见 `reports/interactspeech_val_comparison.md`。τ=0.90 时 macro-F1 0.986、hold precision 0.956、回退比例 0.6%。

## 限制（结论只在此范围内成立）

- `user_partial_text` 取完整用户话轮前 5 词（近似 oracle 部分文本），真实系统需要增量 ASR；
- 数据集无 agent 主动附和样本，`backchannel` 类无支持；无 agent 打断 user 样本，`interrupt` 类无支持；
- 未使用音频/声学特征；未使用共享 backbone 表征（需 GPU 基座）；
- 标签由 InteractSpeech 标注推导（非人工逐点标注）；
- 规则基线 100% 状态一致率，时机头 99.0%（其误判会改变后续状态）。

## 待 GPU/工程就绪

- 共享 backbone 表征的时机头（对比纯特征版）；
- 实时语音薄壳（VAD/ASR/TTS/AEC）；
- KV Cache 打断策略与延迟预算实测。
