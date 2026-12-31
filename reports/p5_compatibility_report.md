# P5 兼容性诊断与动态加权（pilot）

> 流程：域路由 → 兼容性诊断 → 逐样本动态加权；多教师禁止简单平均；推理期不调用教师。

## 配置

| 项 | 值 |
|---|---|
| 教师模型 | DeepSeek=deepseek-chat；Qwen=qwen3.8-max |
| 路由（主教师） | dialogue=deepseek；knowledge=qwen；math=qwen |
| 一致阈值 | dialogue 相似度 ≥ 0.30；knowledge 选项字母一致；math 最终数字一致 |
| 冲突权重 | 0.50；冲突率 > 0.50 时切断加权（单教师） |
| prompt 数 | 200 |

## 调用统计

| 教师 | 成功调用 | prompt tokens | completion tokens |
|---|---|---|---|
| deepseek | 200 | 27202 | 17489 |
| qwen | 199 | 39598 | 81726 |

- 失败调用 2 次（重试后仍失败，已记录到 teacher_responses.jsonl 的 error 字段）。

## 兼容性诊断

| 域 | n | 双答 | 一致率 | 冲突率 | 平均相似度 | DeepSeek准确率 | Qwen准确率 | 主教师 | 主教师相对权重 | 加权 |
|---|---|---|---|---|---|---|---|---|---|---|
| dialogue | 100 | 100 | 0.060 | 0.940 | 0.163 | - | - | deepseek | 0.280 | 切断(单教师) |
| knowledge | 50 | 49 | 0.918 | 0.082 | 0.419 | 0.940 | 0.918 | qwen | 0.988 | 开 |
| math | 50 | 50 | 0.980 | 0.020 | 0.328 | 0.980 | 1.000 | qwen | 1.010 | 开 |

## 动态加权

| 域 | 样本数 | 权重均值 | 最小 | 最大 | 主教师失败回退数 | 跳过 |
|---|---|---|---|---|---|---|
| dialogue | 100 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| knowledge | 50 | 1.000 | 0.526 | 1.053 | 1 | 0 |
| math | 50 | 1.000 | 0.505 | 1.010 | 0 | 0 |

## 冲突样例（截断到 200 字）

- [dialogue] dlg-0000
  - 主教师：Good call. Then look at designated multi-use trails near established areas—places like the trails around Banff or Canmore offer maintained paths and stunning views without deep backcountry exposure. B
  - 副教师：Understood. If you want scenic but not overly remote, look for popular front-range or resort-area trail networks with regular traffic and clear signage—places like Banff/Lake Louise area trails, Color
- [dialogue] dlg-0001
  - 主教师：It is — but you don't have to do it all at once. A few practical ways to keep it manageable:  - **Start narrow**: Pick one job category or one city and build 5–10 landing pages for it. Prove it works 
  - 副教师：Yeah—job boards sound simple, but the hard part is the “two-sided marketplace” problem:  - employers won’t post if candidates aren’t there   - candidates won’t visit if there aren’t jobs    So it can 
- [knowledge] kn-0008
  - 主教师：B. The global growth rate was about 2% fifty years ago and about 1% in 2020, so it was roughly twice as high then as in 2020.
  - 副教师：A. The global population growth rate has declined substantially over recent decades—around 1970 it was roughly 2% per year, versus about 1% in 2020, making it about four times as high 50 years earlier
- [knowledge] kn-0030
  - 主教师：B  Scenario 1 is clearly morally wrong because imprisoning someone in a dungeon is generally unjust and abusive under ordinary U.S. moral standards. Scenario 2 is not clearly morally wrong; giving awa
  - 副教师：C. Scenario 1 (keeping a criminal in a castle dungeon) is not clearly morally wrong in the abstract—it could be lawful imprisonment. Scenario 2 is wrong: giving away the bike instead of helping the so
- [math] math-0048
  - 主教师：There are 96 oranges total.  - Half were ripe: \(96 \div 2 = 48\) ripe oranges   - So there were also \(48\) unripe oranges    Eaten ripe oranges:   \[ \frac{1}{4} \times 48 = 12 \]  Eaten unripe oran
  - 副教师：Let's go step by step.  ---  **Step 1: Find the number of ripe and unripe oranges.**  Total oranges = 96   Half were ripe →   Ripe oranges = \( 96 \div 2 = 48 \)   Unripe oranges = \( 96 - 48 = 48 \) 

## 说明与限制

- 对话域“一致”用字符 3-gram Jaccard 相似度代理，不是语义/事实正确性判定；knowledge/math 用 gold 更可靠。
- 路由按域固定主教师；诊断结果只用于动态加权/回退，不在本轮自动改路由。
- 训练样本 = 路由主教师回复；权重归一化到域内均值 1；主教师缺失时回退副教师并降权。
- 数据不入库；API 只走官方标准路由；key 不落盘。
