# P6 门禁报告（端到端门禁与审计闭环）

> 来源：P1–P5 已入库实测 + P6 审计抽检 + 本地延迟基准；生成时间（UTC）：2027-01-01T03:02:22Z
> 总体判定：**通过**（通过 10 / 部分通过 0 / 待测 0 / 未通过 0）

## 门禁表（对照 docs/PLAN.md §4）

| 维度 | 指标/门禁 | 实测 | 判定 | 来源 |
|---|---|---|---|---|
| 时机 | hold F1 ≥ 0.90 | SFT 头 0.9883 | 通过 | reports/p4_grpo_metrics.json (val none sft) |
| 时机 | macro-F1 ≥ 0.90 且优于规则基线 +0.10 | SFT 0.9959 vs 规则 0.6573 | 通过 | reports/p4_grpo_metrics.json |
| 安全 | 误打断率 ≤ 1% | 0.0% | 通过 | reports/p4_grpo_metrics.json |
| 延迟 | TTFT p95 ≤ 300 ms | 59.4 ms | 通过 | reports/p2_streaming_metrics.json |
| 延迟 | 打断响应 p95 ≤ 200 ms | p50 43.9 ms / p95 45.1 ms | 通过 | reports/p2_streaming_metrics.json（rollback_ttft_ms_p50/p95） |
| 语义 | 相对 P0 基座 ≥ 0.98× | mmlu 68.8%→68.7%（ratio 0.9981）；gsm8k 92.0%→95.5%（ratio 1.0380）；held-out 偏好 LoRA 胜率 0.820 ± 0.106（n=50，judge qwen3.8-flash） | 通过 | reports/p5_semantic_compare_metrics.json / p5_heldout_eval_metrics.json |
| 训练 | 组内非零奖励方差占比 ≥ 20% | P4 GRPO 25.3%（门禁 通过）；预检 SFT 0.3% | 通过 | reports/p4_grpo_metrics.json / p4_precheck_metrics.json |
| 统计 | 单次实验 ≥ 20 条；组大小 G ≥ 4 | val 95858 决策点；MMLU 14042；GSM8K 200；P5 数据 895 条；G=8 | 通过 | 各报告 metrics |
| 工程 | 时机头延迟占比 ≤ 10%（相对 TTFT） | 本地 CPU p50 0.0479 ms / p95 0.0625 ms；占 TTFT p50 0.117% / p95 0.105% | 通过 | audit.gate.timing_head_benchmark（本报告生成主机 CPU） |
| 工程 | KV 内存/显存有实测记录 | KV cache p50 40.0 MB（p95 45.8 MB）；CUDA 峰值 allocated 8319 MB / reserved 8609 MB | 通过 | reports/p2_streaming_metrics.json（kv_cache_mb_p50 / cuda_max_memory_*） |

## 时机头本地延迟基准

- n=2000 决策点；featurize+线性头+softmax：p50 0.0479 ms / p95 0.0625 ms（CPU: Linux-5.4.0-215-generic-x86_64-with-glibc2.39; 144 cores）
- 对照 P2（4090）：TTFT p50 41.08 ms / p95 59.40 ms → 占比 p50 0.117% / p95 0.105%

## P6 退出清单

| 项 | 状态 | 说明 |
|---|---|---|
| 端到端打断响应 | 部分通过 | 文本级 P2：TTFT p95 59.4 ms、打断回滚首 token p50 43.9 ms / p95 45.1 ms；音频端到端待 P7–P9 |
| 让步延迟 | 待测 | 缺少运行时埋点/音频链路，P7–P9 补测 |
| 抢话率 | 通过 | 文本回放 FP=0%（val 95858 决策点）；端到端待 P7 |
| 语义退化 | 通过 | mmlu 68.8%→68.7%（ratio 0.9981）；gsm8k 92.0%→95.5%（ratio 1.0380）（P5 895 条；held-out 偏好 LoRA 胜率 0.820 ± 0.106（n=50，judge qwen3.8-flash）） |
| 灾难性遗忘（对照 P0 基线） | 通过 | P0 基线已记录（MMLU 68.8% / GSM8K 92.0%）；P5 对照通过 |
| 审计链抽检 | 通过 | p6_audit_metrics all_pass=True（20 个 episode × 3 策略） |
| 发布门禁清单 | 通过 | 本报告 |
| 回滚 SOP | 通过 | docs/ROLLBACK.md |

## 未测项 / 待补测

- 语音端到端（VAD/ASR/TTS/AEC）→ P7–P9

## 限制

- 延迟来自单条串行 greedy 4090 朴素 HF 实现（P2 v3），不含并发/调度；非优化后推理性能。
- 语义/遗忘为 P5（895 条）结论；held-out 偏好 LoRA 胜率 0.820 ± 0.106（n=50，judge 与 Qwen 教师同厂，有偏差风险，仍需人工评测/更大样本）。
- 语音端到端（打断响应、让步延迟、抢话率）尚未实现（P7–P9）。
- 时机头延迟基准平台：CPU: Linux-5.4.0-215-generic-x86_64-with-glibc2.39; 144 cores；KV 内存/显存来自 P2 v3（kv_cache_mb_p50 / cuda_max_memory_*）。
