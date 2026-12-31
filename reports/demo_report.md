# 回放报告（rule-fsm-v0.1）

> 数据：synthetic-seed；license：CC0-1.0
> 说明：人工构造的管线冒烟数据，不用于任何结论

## 概览

| 项 | 值 |
|---|---|
| episode 数 | 4 |
| 决策点数 | 13 |
| 准确率 | 84.6% |
| macro-F1（有支持类） | 0.709 |
| 状态一致率 | 13/13（100.0%） |
| 误打断率（FP/总决策） | 0.0%（FP=0） |
| 打断 precision / recall | 0.000 / 0.000 |

## 各类别指标

| 类别 | precision | recall | F1 | support |
|---|---|---|---|---|
| speak | 0.750 | 1.000 | 0.857 | 3 |
| hold | 1.000 | 0.667 | 0.800 | 3 |
| continue_listen | 0.800 | 1.000 | 0.889 | 4 |
| interrupt | 0.000 | 0.000 | 0.000 | 1 |
| backchannel | 1.000 | 1.000 | 1.000 | 2 |

## 混淆矩阵（行=金标，列=预测）

| 金标 vs 预测 | speak | hold | continue_listen | interrupt | backchannel |
|---|---|---|---|---|---|
| speak | 3 | 0 | 0 | 0 | 0 |
| hold | 1 | 2 | 0 | 0 | 0 |
| continue_listen | 0 | 0 | 4 | 0 | 0 |
| interrupt | 0 | 0 | 1 | 0 | 0 |
| backchannel | 0 | 0 | 0 | 0 | 2 |

## 可复现性

| episode | log_hash |
|---|---|
| seed-zh-greeting-001 | 024bc071752e200db905677b7fa857b974df545720c81f774672aa666a3d7414 |
| seed-zh-bargein-002 | d48a66a4929cd358f14d2491a5b8588661155917c61d313216d7eac10bc455ad |
| seed-zh-noresponse-003 | 82e47350e8e7ec5e22f322ce6c996924c03036357f350403790297f7d76ef9fb |
| seed-zh-interrupt-004 | cafc01de391fd4c4240d6573c8f84ee8063d1d12346787cdc59ad5a086df05dd |

## 假设判定

- H1（事件 IR 可定义、字段校验）：校验通过。
- H2（时机决策优于规则基线）：本报告为该策略的结果；与时机头对比见 reports/interactspeech_val_comparison.md。
- H3（可审计、可复现）：每次决策含事件时间、状态、置信度、动作、延迟预算、IR 版本；log_hash 可复算。
