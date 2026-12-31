# P5 多教师蒸馏 pilot 汇总

> 流程：域路由 → 兼容性诊断 → 动态加权 → 语义 decoder LoRA（加权 CE + KL 锚定基座）→ P0 语义对照。
> pilot 只验证链路；200 条样本不足以对外声称“语义提升”。

## 兼容性诊断与动态加权

- 教师：DeepSeek=deepseek-chat；Qwen=qwen3.8-max；prompts=200；dataset=200

| 域 | n | 一致率 | 冲突率 | 平均相似度 | DS准确率 | Qwen准确率 | 主教师 | 加权 |
|---|---|---|---|---|---|---|---|---|
| dialogue | 100 | 0.060 | 0.940 | 0.163 | - | - | deepseek | 切断(单教师) |
| knowledge | 50 | 0.918 | 0.082 | 0.419 | 0.940 | 0.918 | qwen | 开 |
| math | 50 | 0.980 | 0.020 | 0.328 | 0.980 | 1.000 | qwen | 开 |

## LoRA 训练

- 基座：Qwen3-4B-Instruct-2507；adapter sha256=6f974e7041524414；LoRA 模块 252；参数 33030144
- 数据：{"path": "/root/full-duplex-runtime/.cache/p5/dataset.jsonl", "sha256": "633a0006912a756b443ec64fa321a4f34c417ce34c419e1f23f138469909f56b", "n_samples": 200, "n_examples_encoded": 200, "domains": {"dialogue": 100, "knowledge": 50, "math": 50}, "weight_mean": 1.0, "weight_min": 0.5050505050505051, "weight_max": 1.0525010934316914}
- 训练：epochs=2 steps=100 examples=200 ce_mean=0.8911 kl_mean=1.5898 elapsed=202.5s
- 超参：r=16 alpha=32.0 lr=0.0002 max_len=768 grad_accum=4 kl_coef=0.1

## 语义门禁对照（相对 P0 基座）

- adapter：/root/full-duplex-runtime/.cache/p5/lora_adapter.pt
| 轴 | 基线 | 当前 | ratio | 判定(≥0.98×) |
|---|---|---|---|---|
| mmlu | 68.8% | 69.8% | 1.0148 | 通过 |
| gsm8k | 92.0% | 94.5% | 1.0272 | 通过 |

- 总体判定：**通过**

## 时机不回归

- P5 未修改特征时机头/规则/事件 IR 代码与权重（`runtime/timing_head/weights_v0.1.json` 未动）；
  SFT 头 val hold F1 0.9883 / macro-F1 0.9959（见 `reports/p4_grpo_report.md`）作为对照；本 pilot 未重训时机头。

## 限制与回滚

- 200 条 pilot 仅验证链路；正式结论需扩量并预留 held-out。
- 对话域一致性是字符 3-gram 相似度代理，不是事实/语义正确性。
- adapter 保存在 `.cache/p5/lora_adapter.pt`（不入库）；基座权重未修改，回滚即不加载 adapter。
- API key 只在主机环境变量；本报告不含 key。
