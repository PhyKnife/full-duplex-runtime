# P0 基座通用能力基线（灾难性遗忘监控）

> 口径见 docs/P0.md；suite=p0-base-capability-v1。用于 P5 蒸馏 / 后续 LoRA 微调后的语义退化对照。

## 环境

| 项 | 值 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507 + LoRA adapter（sha256 e09edc0a48b5897d…） |
| 设备 / dtype | cuda / bfloat16（NVIDIA GeForce RTX 4090） |
| torch / transformers | 2.6.0+cu124 / 5.27.1 |
| 时间（UTC） | 2027-01-01T02:36:47Z |
| seed | 0 |

## 结果

| 轴 | 数据 | n | 准确率 | 95% CI | 说明 |
|---|---|---|---|---|---|
| 知识（MMLU） | cais/mmlu test（MIT） | 14042 | 68.7% | ±0.77pp | 按学科 macro 71.8%；4 选 1 logprob |
| 数学（GSM8K） | openai/gsm8k test（MIT） | 200 | 95.5% | ±2.87pp | 0-shot CoT greedy，max_new=768；截断 1，抽数失败 0 |

- 数据文件 sha256：mmlu=74a41822ce7d3def；gsm8k=ee7b8da9e381df27（完整值见 metrics JSON）
- 样本量分辨力：CI 以实测 p 计算；MMLU 全量 n=14,042（p≈0.7 时约 ±0.8pp）；GSM8K n=200（p≈0.92 时约 ±3.8pp，粗筛；正式对照可 GSM8K_N=0 跑全量 1,319）。
- 判分模板：p0-mmlu-zero-shot-v1 / p0-gsm8k-zero-shot-cot-v1。

## 相对基线的语义门禁（≥ 0.98×）

| 轴 | 基线 | 当前 | ratio | 判定 |
|---|---|---|---|---|
| mmlu | 68.8% | 68.7% | 0.9981 | 通过 |
| gsm8k | 92.0% | 95.5% | 1.0380 | 通过 |

- 总体判定：**通过**

## 限制

- 0-shot、单一 prompt 模板；未用 lm-eval 等标准 harness，数值可与公开榜单不同，**只用同一脚本前后对照**。
- 只覆盖知识/数学两轴；未覆盖指令遵循、安全、中文、长上下文。
- 基座尚未微调；本基线不代表时机头或语音链路能力。
- 数据许可：MMLU / GSM8K 均为 MIT；原始 parquet 不入库（下载到 `.cache/p0_data/`）。

## 复现

```bash
bash scripts/run_p0_baseline.sh
bash scripts/push_results.sh
```
