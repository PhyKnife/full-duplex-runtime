# P5 多教师蒸馏汇总

> 流程：域路由 → 兼容性诊断 → 动态加权 → 语义 decoder LoRA（加权 CE + KL 锚定基座）→ P0 语义对照 → held-out 偏好评估。
> 当前数据规模：895 条 {"dialogue": 300, "knowledge": 296, "math": 299}；语义门禁通过；held-out 偏好评估 LoRA 胜率 0.820 ± 0.106（n=50，judge qwen3.8-flash）。

## 兼容性诊断与动态加权

- 教师：deepseek 槽=DeepSeek-V4.1-Flash-1017-Event @ https://api.scnet.cn/api/llm/v1；qwen 槽=qwen3.8-max @ https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1；prompts=900；dataset=895

| 域 | n | 一致口径 | 一致率 | 冲突率 | 代理一致率 | 平均相似度 | deepseek(DeepSeek-V4.1-Flash-1017-Event)准确率 | qwen(qwen3.8-max)准确率 | 主教师 | 加权 |
|---|---|---|---|---|---|---|---|---|---|---|
| dialogue | 300 | judge | 0.706 | 0.294 | 0.120 | 0.205 | - | - | deepseek | 开 |
| knowledge | 296 | proxy | 0.975 | 0.025 | 0.975 | 0.426 | 0.943 | 0.925 | qwen | 开 |
| math | 299 | proxy | 0.966 | 0.034 | 0.966 | 0.513 | 0.945 | 0.970 | qwen | 开 |

- 语义裁判：qwen3.8-flash @ https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1；判定 299 对（失败 0）；一致率 0.706（冲突率 0.294）

## LoRA 训练

- 基座：Qwen3-4B-Instruct-2507；adapter sha256=e09edc0a48b5897d；LoRA 模块 252；参数 33030144
- 数据：{"path": "/root/full-duplex-runtime/.cache/p5/dataset.jsonl", "sha256": "2e100e8c53afc98c0308eba4561d20ce46c70038c48abed1a05b7c5c674192e0", "n_samples": 895, "n_examples_encoded": 894, "domains": {"dialogue": 300, "knowledge": 296, "math": 299}, "weight_mean": 1.0, "weight_min": 0.50770166645155, "weight_max": 1.7155631462446226}
- 训练：epochs=2 steps=448 examples=894 ce_mean=0.8399 kl_mean=1.5114 elapsed=867.8s
- 超参：r=16 alpha=32.0 lr=0.0002 max_len=768 grad_accum=4 kl_coef=0.1

## 对话域 held-out 偏好评估（base vs LoRA，LLM 裁判）

- n=50；裁判 qwen3.8-flash；LoRA 胜/负/平/未知 = 41/9/0/0；胜率（不含平）= 0.820 ± 0.106（95% CI）
- 平均字符数 base 346 / LoRA 398；样例与限制见 reports/p5_heldout_eval.md

## 语义门禁对照（相对 P0 基座）

- adapter：/root/full-duplex-runtime/.cache/p5/lora_adapter.pt
| 轴 | 基线 | 当前 | ratio | 判定(≥0.98×) |
|---|---|---|---|---|
| mmlu | 68.8% | 68.7% | 0.9981 | 通过 |
| gsm8k | 92.0% | 95.5% | 1.0380 | 通过 |

- 总体判定：**通过**

## 时机不回归

- P5 未修改特征时机头/规则/事件 IR 代码与权重（`runtime/timing_head/weights_v0.1.json` 未动）；
  SFT 头 val hold F1 0.9883 / macro-F1 0.9959（见 `reports/p4_grpo_report.md`）作为对照；本 pilot 未重训时机头。

## 限制与回滚

- 当前 895 条训练数据；held-out 评估见 p5_heldout_eval（同分布、n 较小）；P5 正式退出结论仍需人工评测/更大样本。
- 对话域一致性可用 LLM 语义裁判（judge）或字符 3-gram 代理；裁判与教师同厂，有偏差风险；详见 p5_compatibility_report.md。
- adapter 保存在 `.cache/p5/lora_adapter.pt`（不入库）；基座权重未修改，回滚即不加载 adapter。
- API key 只在主机环境变量；本报告不含 key。
