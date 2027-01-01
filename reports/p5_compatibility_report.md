# P5 兼容性诊断与动态加权（pilot）

> 流程：域路由 → 兼容性诊断 → 逐样本动态加权；多教师禁止简单平均；推理期不调用教师。

## 配置

| 项 | 值 |
|---|---|
| 教师模型 | DeepSeek=DeepSeek-V4.1-Flash-1017-Event；Qwen=qwen3.8-max |
| 路由（主教师） | dialogue=deepseek；knowledge=qwen；math=qwen |
| 一致阈值 | dialogue 相似度 ≥ 0.30；knowledge 选项字母一致；math 最终数字一致 |
| 冲突权重 | 0.50；冲突率 > 0.50 时切断加权（单教师） |
| prompt 数 | 900 |

## 调用统计

| 教师 | 成功调用 | prompt tokens | completion tokens |
|---|---|---|---|
| deepseek | 860 | 133904 | 178677 |
| qwen | 892 | 171039 | 368179 |

- 失败调用 50 次（重试后仍失败，已记录到 teacher_responses.jsonl 的 error 字段）。

## 兼容性诊断

| 域 | n | 双答 | 一致率 | 冲突率 | 平均相似度 | DeepSeek准确率 | Qwen准确率 | 主教师 | 主教师相对权重 | 加权 |
|---|---|---|---|---|---|---|---|---|---|---|
| dialogue | 300 | 298 | 0.121 | 0.879 | 0.206 | - | - | deepseek | 0.341 | 切断(单教师) |
| knowledge | 295 | 274 | 0.978 | 0.022 | 0.428 | 0.946 | 0.928 | qwen | 0.991 | 开 |
| math | 299 | 286 | 0.969 | 0.031 | 0.513 | 0.948 | 0.970 | qwen | 1.012 | 开 |

## 动态加权

| 域 | 样本数 | 权重均值 | 最小 | 最大 | 主教师失败回退数 | 跳过 |
|---|---|---|---|---|---|---|
| dialogue | 300 | 1.000 | 1.000 | 1.000 | 2 | 0 |
| knowledge | 295 | 1.000 | 0.507 | 1.014 | 2 | 5 |
| math | 299 | 1.000 | 0.508 | 1.015 | 0 | 1 |

## 冲突样例（截断到 200 字）

- [dialogue] dlg-0000
  - 主教师：Great—here’s the quick summary to jot down:  - Decorations: $30 - Gift: $50 - Backup fund: $20 - Total: $100  You’re all set.
  - 副教师：Sounds good—write down: **$30 decorations, $50 gift, $20 emergency fund**.
- [dialogue] dlg-0001
  - 主教师：No need to apologize—wildlife is a fair concern. The good news: you can avoid remote bear country and still get authentic Rockies scenery, but “well-maintained” and “no bears” aren’t the same thing. E
  - 副教师：Absolutely—if you want scenery without feeling deep in bear country, stick to **front-range or well-trafficked recreation areas** rather than remote backcountry loops.  Good options to consider:  - **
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

- 对话域“一致”用字符 3-gram Jaccard 相似度代理，不是语义/事实正确性判定；knowledge/math 用 gold 更可靠。
- 路由按域固定主教师；诊断结果只用于动态加权/回退，不在本轮自动改路由。
- 训练样本 = 路由主教师回复；权重归一化到域内均值 1；主教师缺失时回退副教师并降权。
- 数据不入库；API 只走官方标准路由；key 不落盘。
