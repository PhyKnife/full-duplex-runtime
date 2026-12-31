# 回放报告（rule-fsm-v0.1）

> 数据：1f/interactspeech；license：unspecified (HF 数据集卡未声明许可证；再分发前需确认)
> 说明：InteractSpeech source_record 转 IR；原文不含 agent 主动附和样本

## 概览

| 项 | 值 |
|---|---|
| episode 数 | 11811 |
| 决策点数 | 95858 |
| 准确率 | 96.7% |
| macro-F1（有支持类） | 0.657 |
| 状态一致率 | 95858/95858（100.0%） |
| 误打断率（FP/总决策） | 0.0%（FP=0） |
| 打断 precision / recall | 0.000 / 0.000 |

## 各类别指标

| 类别 | precision | recall | F1 | support |
|---|---|---|---|---|
| speak | 0.945 | 1.000 | 0.972 | 54033 |
| hold | 0.000 | 0.000 | 0.000 | 3136 |
| continue_listen | 1.000 | 1.000 | 1.000 | 38689 |
| interrupt | 0.000 | 0.000 | 0.000 | 0 |
| backchannel | 0.000 | 0.000 | 0.000 | 0 |

## 混淆矩阵（行=金标，列=预测）

| 金标 vs 预测 | speak | hold | continue_listen | interrupt | backchannel |
|---|---|---|---|---|---|
| speak | 54033 | 0 | 0 | 0 | 0 |
| hold | 3136 | 0 | 0 | 0 | 0 |
| continue_listen | 0 | 0 | 38689 | 0 | 0 |
| interrupt | 0 | 0 | 0 | 0 | 0 |
| backchannel | 0 | 0 | 0 | 0 | 0 |

## 可复现性

| episode | log_hash |
|---|---|
| is-8aba490ee12c | 50238b2ba0ea66bdf7dc5e9e156bc728831c41b7acdb8e76de2cbbe0577bad52 |
| is-16d645ae6d48 | 781965b845890a1ae2fbf1c821254217682971d9072cf8c5c59d87ef8a998d03 |
| is-5167729bf6b0 | 1efee93d1fade784cfadb493759c977ecdc6a827b86a131d172b89e650be5504 |
| is-8a8812c6f1c4 | 83ebc55c04946f4181b34d472d2f54115ca6b45ba87cc09551dda0138066aded |
| is-0db6c1131c45 | 236553aa2803ce3d3d35c135cf3d3c31dc57194b86020189c2afde4896c648c0 |
| is-cbf06a1ea7c5 | 9f785e196f7f443ba663019b83cf15d28b2352905b0c8ab372e98bddc0a54e5c |
| is-2e7d42dcd317 | b0c3cd4d7a002f6e1d62fd52108a7c3ef68c6dc2d0066363a72d2e4680aedbe6 |
| is-830ee5e14d4a | 094af708e0864f710a87add35b9281ebc4c3824955c4ce373b99ee3df9562eb2 |
| is-94b2b0d98b1a | 626418938698df953f3ec269259d49879b971796395c689b40cec7c490103acc |
| is-b5d799b7a02f | 860082379b1a7fc0db326745cfdc2aa42413cf8e3bb53856fd02d1c8e200373e |

> 共 11811 个 episode，仅展示前 10 个 hash；完整日志见回放日志文件。

## 假设判定

- H1（事件 IR 可定义、字段校验）：校验通过。
- H2（时机决策优于规则基线）：本报告为该策略的结果；与时机头对比见 reports/interactspeech_val_comparison.md。
- H3（可审计、可复现）：每次决策含事件时间、状态、置信度、动作、延迟预算、IR 版本；log_hash 可复算。
