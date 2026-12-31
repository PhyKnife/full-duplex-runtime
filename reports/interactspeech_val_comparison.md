# 时机头 vs 规则基线（InteractSpeech 验证集）

> 数据：1f/interactspeech（val split，11811 episode / 95858 决策点）。仅 CPU 训练。
> 标签由 InteractSpeech 标注推导；dataset 无 agent 主动附和样本；无音频特征。

## 模型与特征

- 模型：多项式逻辑回归（class_weight=balanced）+ 温度校准 T=1.55，56 维特征。
- 特征：state one-hot、user_cue、user_speaking、requires_response、时长/轮次、partial/上下文字数、打断词与哈希词袋。
- 训练集：379959 条决策点（90% fit / 10% calib，按 episode 哈希切分）。

## 总览

| 指标 | 规则基线 | 时机头 |
|---|---|---|
| 准确率 | 96.7% | 99.2% |
| macro-F1（有支持类） | 0.657 | 0.980 |
| speak F1 | 0.972 | 0.993 |
| hold F1 | 0.000 | 0.955 |
| continue_listen F1 | 1.000 | 0.994 |
| hold precision | 0.000 | 0.914 |
| hold recall | 0.000 | 0.999 |
| 误打断率 (FP/总) | 0.0% | 0.0% |
| 状态一致率 | 100.0% | 99.0% |
| ECE | 0.3480 | 0.0060 |

## 时机头各类别与混淆矩阵

| 类别 | precision | recall | F1 | support |
|---|---|---|---|---|
| speak | 1.000 | 0.986 | 0.993 | 54033 |
| hold | 0.914 | 0.999 | 0.955 | 3136 |
| continue_listen | 0.988 | 1.000 | 0.994 | 38689 |
| interrupt | 0.000 | 0.000 | 0.000 | 0 |
| backchannel | 0.000 | 0.000 | 0.000 | 0 |

| 金标 vs 预测 | speak | hold | continue_listen | interrupt | backchannel |
|---|---|---|---|---|---|
| speak | 53250 | 294 | 489 | 0 | 0 |
| hold | 2 | 3134 | 0 | 0 | 0 |
| continue_listen | 0 | 0 | 38689 | 0 | 0 |
| interrupt | 0 | 0 | 0 | 0 | 0 |
| backchannel | 0 | 0 | 0 | 0 | 0 |

## 校准

| 配置 | ECE |
|---|---|
| 温度 T=1（未校准） | 0.0068 |
| 温度 T=1.55（校准后） | 0.0060 |

## 阈值与回退（不确定时继续听）

| τ | 回退比例 | 准确率 | macro-F1 | hold precision | hold recall |
|---|---|---|---|---|---|
| 0.00 | 0.0% | 99.2% | 0.980 | 0.914 | 0.999 |
| 0.50 | 0.1% | 99.2% | 0.982 | 0.921 | 0.999 |
| 0.60 | 0.2% | 99.2% | 0.983 | 0.931 | 0.999 |
| 0.70 | 0.3% | 99.2% | 0.985 | 0.943 | 0.998 |
| 0.80 | 0.4% | 99.2% | 0.986 | 0.949 | 0.997 |
| 0.90 | 0.6% | 99.2% | 0.986 | 0.956 | 0.992 |
| 0.95 | 0.8% | 99.1% | 0.984 | 0.961 | 0.974 |

## 假设判定

- H1（事件 IR 同源、校验通过）：通过（val 全部 episode 通过校验；状态一致率见上）。
- H2（时机决策可学、优于规则基线）：改进：macro-F1 0.657 -> 0.980；hold recall 0.000 -> 0.999。
- H3（可审计、可复现）：回放日志含状态/动作/置信度/延迟预算/版本与 log_hash；见 reports/interactspeech_val_head_log.jsonl（不入库）。

## 限制

- user_partial_text 来自完整用户话轮前 5 词（近似 oracle 部分文本）；真实系统需要增量 ASR。
- 数据集没有 agent 主动附和样本，backchannel 类无支持；interrupt 类无支持。
- 未使用音频/声学特征；未使用共享 backbone 表征（需 GPU 基座）。
- 标签为从 InteractSpeech 标注推导，不是人工逐点标注。
