# P2 流式解码与 KV Cache 打断实验

- 模型：/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507；GPU：NVIDIA GeForce RTX 4090；torch：2.6.0+cu124；dtype：bfloat16
- 样本：20 条 prompt（InteractSpeech val 中 state=ready_to_speak / gold=speak 的决策）；max_new_tokens=48；chunk_size=256

## 流式解码延迟（单条、greedy）

| 指标 | p50 | p95 |
|---|---|---|
| prompt tokens | 48 | 57 |
| prefill | 39.8 ms | 58.5 ms |
| TTFT（prefill + 首 token） | 39.9 ms | 58.9 ms |
| decode 每 token | 36.0 ms | 36.5 ms |

- 总吞吐（prefill+decode）：54.1 tokens/s

## 分块预填充（chunked prefill, chunk=256）

- chunked prefill p50：39.7 ms；相对整段 prefill 的耗时比：0.72×
- chunked 与整段的首 token 一致数：20/20

## 打断时 KV Cache 截断与恢复

- 提交边界（句末标点）保留 token 数 p50：22
- 回滚（截断 KV + 复用缓存 + 新增打断段）与全量重算的贪心 token 匹配率：240/320（75.0%）
- 回滚重生成耗时 p50：584.3 ms；全量重算基线 p50：580.8 ms；加速比（总耗时）：0.99×
- 保留策略：只保留到最后一个完整句子的已提交 token 的 KV；未完成的半句 token 从 KV 丢弃，其文本作为 dropped 记录不入缓存。

## 示例

- episode is-8aba490ee12c：用户：I think I'll just email my research report to the science journal now.
  - 已提交：That's a great step!
  - 丢弃： Before you send it, make sure your report follows the journal's submission guidelines—check the word count, formatting
  - 打断：I know, the department showcase is Friday, so I'll just make a poster.
  - 回滚后回复：   （用户正在计划提交研究报告，但突然决定改做海报展示
- episode is-16d645ae6d48：用户：These quantum fluid dynamics renders are lagging terribly today. Anyway, I need to book the main holo-deck for the hull stress testing.
  - 已提交：Got it—booking the main holo-deck for hull stress testing.
  - 丢弃： Just a quick note: if the quantum fluid dynamics renders are lag
  - 打断：等一下，我打断一下。
  - 回滚后回复：   用户说“These quantum fluid dynamics renders are lagging terribly today.”，
- episode is-5167729bf6b0：用户：Hey, I just got charged fifty bucks for two hours of parking and the sign was completely blank! Can I actually get that back?
  - 已提交：That sounds frustrating!
  - 丢弃： If the parking sign was completely blank, it likely means there was no visible fee or rate posted—which is a violation
  - 打断：等一下，我打断一下。
  - 回滚后回复：  If the sign was blank, it's likely the parking meter or attendant

## 说明与限制

- 单条串行、greedy 解码；不含并发与调度开销；4090 上的绝对延迟仅供参考。
- 打断文本取该 episode 里的第一个 user interruption（没有则用固定句），属于离线模拟，不是真实音频打断。
- 回滚一致性用贪心 token 匹配衡量；bfloat16 下重算与复用可能有极小数值差异，匹配率<100% 属正常。
- 不涵盖 chunked prefill 的流水线调度与带宽优化；不含语音链路（VAD/AEC/TTS）。
