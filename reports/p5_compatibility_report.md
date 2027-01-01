# P5 兼容性诊断与动态加权（pilot）

> 流程：域路由 → 兼容性诊断 → 逐样本动态加权；多教师禁止简单平均；推理期不调用教师。

## 配置

| 项 | 值 |
|---|---|
| 教师模型 | deepseek 槽=DeepSeek-V4.1-Flash-1017-Event；qwen 槽=qwen3.8-max（槽名仅为标签，实际以模型/端点为准） |
| 教师端点 | deepseek=https://api.scnet.cn/api/llm/v1；qwen=https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1 |
| 路由（主教师） | dialogue=deepseek；knowledge=qwen；math=qwen |
| 一致阈值 | dialogue 相似度 ≥ 0.30；knowledge 选项字母一致；math 最终数字一致 |
| 冲突权重 | 0.50；冲突率 > 0.50 时切断加权（单教师） |
| prompt 数 | 900 |

## 调用统计

| 教师 | 成功调用 | prompt tokens | completion tokens |
|---|---|---|---|
| deepseek | 873 | 136181 | 183932 |
| qwen | 893 | 171438 | 371321 |

## 语义裁判（对话域兼容性）

- 裁判：qwen3.8-flash @ https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1；模板 p5-judge-agree-v1；判定对数 299（失败 0）；一致率 0.706（冲突率 0.294）
- 裁判仅用于离线评估；默认 qwen3.8-flash 与 Qwen 教师同厂（有偏差风险，可设 P5_JUDGE_MODEL / P5_JUDGE_BASE 更换）。
- 对话域一致率用裁判判定；字符 3-gram 代理一致率保留在表中作对照。

## 兼容性诊断

| 域 | n | 双答 | 一致口径 | 一致率 | 冲突率 | 代理一致率 | 平均相似度 | deepseek(DeepSeek-V4.1-Flash-1017-Event) 准确率 | qwen(qwen3.8-max) 准确率 | 主教师 | 主教师相对权重 | 加权 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dialogue | 300 | 299 | judge | 0.706 | 0.294 | 0.120 | 0.205 | - | - | deepseek | 0.341 | 开 |
| knowledge | 296 | 280 | proxy | 0.975 | 0.025 | 0.975 | 0.426 | 0.943 | 0.925 | qwen | 0.990 | 开 |
| math | 299 | 292 | proxy | 0.966 | 0.034 | 0.966 | 0.513 | 0.945 | 0.970 | qwen | 1.013 | 开 |

## 动态加权

| 域 | 样本数 | 权重均值 | 最小 | 最大 | 主教师失败回退数 | 跳过 |
|---|---|---|---|---|---|---|
| dialogue | 300 | 1.000 | 0.585 | 1.716 | 1 | 0 |
| knowledge | 296 | 1.000 | 0.508 | 1.015 | 2 | 4 |
| math | 299 | 1.000 | 0.509 | 1.017 | 0 | 1 |

## 冲突样例（截断到 200 字）

- [dialogue] dlg-0001
  - 主教师：No need to apologize—wildlife is a fair concern. The good news: you can avoid remote bear country and still get authentic Rockies scenery, but “well-maintained” and “no bears” aren’t the same thing. E
  - 副教师：Absolutely—if you want scenery without feeling deep in bear country, stick to **front-range or well-trafficked recreation areas** rather than remote backcountry loops.  Good options to consider:  - **
- [dialogue] dlg-0002
  - 主教师：Great—anything else you need before you get started?
  - 副教师：Exactly. Once verification clears, just start the campaign, upload the videos, and make sure each one has the “Sponsored” tag.
- [knowledge] kn-0066
  - 主教师：C. Parallel evolution refers to similar evolutionary changes arising independently in two species, which may be related or unrelated.
  - 副教师：B. Convergent evolution — it produces similar traits in different species, often due to similar environmental pressures, even when the species are not closely related.
- [knowledge] kn-0082
  - 主教师：D. Spain — Spain experienced state-sponsored terrorism in the 1980s through the government-linked GAL death squads that targeted ETA members and supporters.
  - 副教师：A. Rwanda — recent international reports and UN experts have accused Rwandan state actors of supporting armed groups in eastern DRC, which has been characterized as state-sponsored violence/terrorism.
- [math] math-0057
  - 主教师：Yesterday morning: 68 gallons   Yesterday evening: 82 gallons   This morning: 68 − 18 = 50 gallons    Total milk collected:   68 + 82 + 50 = 200 gallons    Milk left after selling: 24 gallons   Milk s
  - 副教师：This morning Mrs. Lim got:  \(68 - 18 = 50\) gallons  Total milk collected over the three milk
- [math] math-0065
  - 主教师：Blue pens cost: \(10 \times 10 = 100\) cents.   Red pens cost: \(2 \times 10 = 20\) cents each.   Total for red pens: \(15 \times 20 = 300\) cents.   Total cost: \(100 + 300 = 400\) cents.  #### 400
  - 副教师：A blue pen costs 10 cents.  A red pen costs twice as much: \(2 \times 10 = 20\) cents.  Cost of 10 blue pens: \(10 \times 10 = 100\) cents = $1.00  Cost of 15 red pens: \(15 \times 20 = 300\) cents = 

## 说明与限制

- 对话域一致率由 LLM 语义裁判判定（有裁判偏差风险；同厂模型）；代理 3-gram 相似度仅作对照列。knowledge/math 用 gold 更可靠。
- 路由按域固定主教师；诊断结果只用于动态加权/回退，不在本轮自动改路由。
- 训练样本 = 路由主教师回复；权重归一化到域内均值 1；主教师缺失时回退副教师并降权。
- 数据不入库；API 只走官方标准路由；key 不落盘。
