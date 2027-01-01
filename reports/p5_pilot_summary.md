# P5 多教师蒸馏汇总

> 流程：域路由 → 兼容性诊断 → 动态加权 → 语义 decoder LoRA（加权 CE + KL 锚定基座）→ P0 语义对照。
> 当前数据规模：894 条 {"dialogue": 300, "knowledge": 295, "math": 299}；语义门禁通过，但尚无 held-out 语料与对话域语义评判，暂不对外声称“显著语义提升”。

## 兼容性诊断与动态加权

- 教师：deepseek 槽=DeepSeek-V4.1-Flash-1017-Event @ https://api.scnet.cn/api/llm/v1；qwen 槽=qwen3.8-max @ https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1；prompts=900；dataset=894

| 域 | n | 一致率 | 冲突率 | 平均相似度 | deepseek(DeepSeek-V4.1-Flash-1017-Event)准确率 | qwen(qwen3.8-max)准确率 | 主教师 | 加权 |
|---|---|---|---|---|---|---|---|---|
| dialogue | 300 | 0.121 | 0.879 | 0.206 | - | - | deepseek | 切断(单教师) |
| knowledge | 295 | 0.978 | 0.022 | 0.428 | 0.946 | 0.928 | qwen | 开 |
| math | 299 | 0.969 | 0.031 | 0.513 | 0.948 | 0.970 | qwen | 开 |

## LoRA 训练

- 基座：Qwen3-4B-Instruct-2507；adapter sha256=42a1d08484e04b2f；LoRA 模块 252；参数 33030144
- 数据：{"path": "/root/full-duplex-runtime/.cache/p5/dataset.jsonl", "sha256": "1302ae4a954eca84ccb650f67a6d5c105fa07b7c29b42beabe743581c995d08d", "n_samples": 894, "n_examples_encoded": 893, "domains": {"dialogue": 300, "knowledge": 295, "math": 299}, "weight_mean": 1.0000000000000002, "weight_min": 0.5068565996552562, "weight_max": 1.0152801358234296}
- 训练：epochs=2 steps=448 examples=893 ce_mean=0.8323 kl_mean=1.5319 elapsed=858.3s
- 超参：r=16 alpha=32.0 lr=0.0002 max_len=768 grad_accum=4 kl_coef=0.1

## 语义门禁对照（相对 P0 基座）

- adapter：/root/full-duplex-runtime/.cache/p5/lora_adapter.pt
| 轴 | 基线 | 当前 | ratio | 判定(≥0.98×) |
|---|---|---|---|---|
| mmlu | 68.8% | 70.0% | 1.0179 | 通过 |
| gsm8k | 92.0% | 95.5% | 1.0380 | 通过 |

- 总体判定：**通过**

## 时机不回归

- P5 未修改特征时机头/规则/事件 IR 代码与权重（`runtime/timing_head/weights_v0.1.json` 未动）；
  SFT 头 val hold F1 0.9883 / macro-F1 0.9959（见 `reports/p4_grpo_report.md`）作为对照；本 pilot 未重训时机头。

## 限制与回滚

- 当前 894 条训练数据、无 held-out 语料；P5 正式退出结论需补 held-out（以及更大的样本量）。
- 对话域一致性仍是字符 3-gram 相似度代理（冲突率一直较高 → 单教师回退），不是事实/语义正确性；需改语义相似度/LLM 裁判后再评。
- adapter 保存在 `.cache/p5/lora_adapter.pt`（不入库）；基座权重未修改，回滚即不加载 adapter。
- API key 只在主机环境变量；本报告不含 key。
