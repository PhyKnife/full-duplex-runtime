# P0 基座通用能力基线（灾难性遗忘监控）

> 口径见 docs/P0.md；suite=p0-base-capability-v1。用于 P5 蒸馏 / 后续 LoRA 微调后的语义退化对照。

## 环境

| 项 | 值 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507 |
| 设备 / dtype | cuda / bfloat16（NVIDIA GeForce RTX 4090） |
| torch / transformers | 2.6.0+cu124 / 5.27.1 |
| 时间（UTC） | 2026-12-31T07:57:52Z |
| seed | 0 |

## 结果

| 轴 | 数据 | n | 准确率 | 95% CI | 说明 |
|---|---|---|---|---|---|
| 知识（MMLU） | cais/mmlu test（MIT） | 14042 | 68.8% | ±0.77pp | 按学科 macro 70.8%；4 选 1 logprob |
| 数学（GSM8K） | openai/gsm8k test（MIT） | 200 | 92.0% | ±3.76pp | 0-shot CoT greedy，max_new=768；截断 6，抽数失败 0 |

- 数据文件 sha256：mmlu=74a41822ce7d3def；gsm8k=ee7b8da9e381df27（完整值见 metrics JSON）
- 样本量分辨力：MMLU 全量 n=14,042（p≈0.7 时 CI≈±0.77pp）；GSM8K n=200（实测 p=0.92 时 CI≈±3.76pp，粗筛；正式对照可 GSM8K_N=0 跑全量 1,319）。
- 判分模板：p0-mmlu-zero-shot-v1 / p0-gsm8k-zero-shot-cot-v1。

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
