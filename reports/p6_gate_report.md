# P6 门禁报告（端到端门禁与审计闭环）

> 来源：P1–P5 已入库实测 + P6 审计抽检 + 本地延迟基准；生成时间（UTC）：2027-01-01T01:17:45Z
> 总体判定：**部分通过**（通过 8 / 部分通过 1 / 待测 1 / 未通过 0）

## 门禁表（对照 docs/PLAN.md §4）

| 维度 | 指标/门禁 | 实测 | 判定 | 来源 |
|---|---|---|---|---|
| 时机 | hold F1 ≥ 0.90 | SFT 头 0.9883 | 通过 | reports/p4_grpo_metrics.json (val none sft) |
| 时机 | macro-F1 ≥ 0.90 且优于规则基线 +0.10 | SFT 0.9959 vs 规则 0.6573 | 通过 | reports/p4_grpo_metrics.json |
| 安全 | 误打断率 ≤ 1% | 0.0% | 通过 | reports/p4_grpo_metrics.json |
| 延迟 | TTFT p95 ≤ 300 ms | 67.2 ms | 通过 | reports/p2_streaming_metrics.json |
| 延迟 | 打断响应 p95 ≤ 200 ms | p50 43.0 ms；p95 未记录 | 部分通过 | reports/p2_streaming_metrics.json（rollback_ttft_ms_p50） |
| 语义 | 相对 P0 基座 ≥ 0.98× | mmlu 68.8%→70.0%（ratio 1.0179）；gsm8k 92.0%→95.5%（ratio 1.0380） | 通过 | reports/p5_semantic_compare_metrics.json |
| 训练 | 组内非零奖励方差占比 ≥ 20% | P4 GRPO 25.3%（门禁 通过）；预检 SFT 0.3% | 通过 | reports/p4_grpo_metrics.json / p4_precheck_metrics.json |
| 统计 | 单次实验 ≥ 20 条；组大小 G ≥ 4 | val 95858 决策点；MMLU 14042；GSM8K 200；P5 数据 894 条；G=8 | 通过 | 各报告 metrics |
| 工程 | 时机头延迟占比 ≤ 10%（相对 TTFT） | 本地 CPU p50 0.0477 ms / p95 0.0787 ms；占 TTFT p50 0.119% / p95 0.117% | 通过 | 本地基准（featurize+线性头+softmax）；建议 4090 主机复测 |
| 工程 | KV 内存实测 | 未测（P2 未采集显存/KV 字节数） | 待测 | reports/p2_streaming_metrics.json |

## 时机头本地延迟基准

- n=2000 决策点；featurize+线性头+softmax：p50 0.0477 ms / p95 0.0787 ms（local CPU (WSL2); 建议在 4090 主机复测）
- 对照 P2（4090）：TTFT p50 40.19 ms / p95 67.24 ms → 占比 p50 0.119% / p95 0.117%

## P6 退出清单

| 项 | 状态 | 说明 |
|---|---|---|
| 端到端打断响应 | 部分通过 | 文本级 P2：TTFT p95 67.2 ms、打断回滚首 token p50 43.0 ms；音频端到端待 P7–P9 |
| 让步延迟 | 待测 | 缺少运行时埋点/音频链路，P7–P9 补测 |
| 抢话率 | 通过 | 文本回放 FP=0%（val 95,858 决策点）；端到端待 P7 |
| 语义退化 | 通过 | mmlu 68.8%→70.0%（ratio 1.0179）；gsm8k 92.0%→95.5%（ratio 1.0380）（P5 pilot，扩量后方可下正式结论） |
| 灾难性遗忘（对照 P0 基线） | 通过 | P0 基线已记录（MMLU 68.8% / GSM8K 92.0%）；P5 对照通过 |
| 审计链抽检 | 通过 | p6_audit_metrics all_pass=True（20 个 episode × 3 策略） |
| 发布门禁清单 | 通过 | 本报告 |
| 回滚 SOP | 通过 | docs/ROLLBACK.md |

## 未测项 / 待补测

- 打断响应 p95（需 P2 脚本记录 p95 或运行时埋点）
- KV 内存/时机头延迟主机复测（profiler）
- 语音端到端（VAD/ASR/TTS/AEC）→ P7–P9
- P5 扩量后重跑语义门禁与审计

## 限制

- 延迟来自单条串行 greedy 4090 朴素 HF 实现（P2），不含并发/调度；非优化后推理性能。
- 语义/遗忘为 P5 pilot（200 条）结论；扩量后才能作为正式发布依据。
- 语音端到端（打断响应、让步延迟、抢话率）尚未实现（P7–P9）。
- 时机头延迟为本地 CPU 基准，未在 4090 主机复测；KV 内存未采集。
