# P2 流式解码与 KV Cache 打断实验

- 模型：/root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507；GPU：NVIDIA GeForce RTX 4090；torch：2.6.0+cu124；dtype：bfloat16
- 样本：20 条 prompt（interactspeech_val.jsonl 中 state=ready_to_speak / gold=speak 的决策）；max_new_tokens=64；chunk_size=64

## 流式解码延迟（单条、greedy）

| 指标 | p50 | p95 |
|---|---|---|
| prompt tokens | 208 | 247 |
| prefill | 41.0 ms | 59.0 ms |
| TTFT（prefill + 首 token） | 41.1 ms | 59.4 ms |
| decode 每 token | 36.9 ms | 37.4 ms |

- 总吞吐（prefill+decode）：108.5 tokens/s

## 分块预填充（chunked prefill, chunk=64；prompt 较短时自适应分块）

- 实际 chunk 大小 p50：64 tokens；chunk 数 p50：4
- chunked prefill p50：169.0 ms；相对整段 prefill 的耗时比：2.93×
- chunked 与整段的首 token 一致数：19/20

## 打断时 KV Cache 截断与恢复

- 提交边界（句末标点）保留 token 数 p50：28
- 回滚（截断 KV + 复用缓存 + 新增打断段）与全量重算的贪心 token 匹配率：446/640（69.7%）
- 回滚后首 token 与全量重算一致：19/20；首步 logits 最大绝对差 p50：0.3828
- 回滚重生成耗时：p50 1193.6 ms / p95 1202.4 ms；全量重算基线：p50 1190.2 ms / p95 1198.9 ms；加速比（总耗时）：1.00×
- 打断响应（到新首 token）耗时：回滚 p50 43.9 ms / p95 45.1 ms vs 全量重算 p50 42.3 ms / p95 46.6 ms；加速比 0.97×
- 保留策略：只保留到最后一个完整句子的已提交 token 的 KV；未完成的半句 token 从 KV 丢弃，其文本作为 dropped 记录不入缓存。

## KV Cache 与显存

- KV cache 字节（生成 64 token 后统计 key/value 张量）：p50 40.0 MB / p95 45.8 MB；回滚后 p50 43.1 MB
- CUDA 显存峰值：allocated 8319 MB / reserved 8609 MB / 总显存 23785 MB（单条串行实验，含模型权重；非并发稳态）

## 示例

- episode is-8aba490ee12c：用户：Thanks, but I think I'll just print a short handout instead.
  - 已提交：Smart move. Keep it clean, clear, and focused. You've got this. 🚀Write a short, witty one-liner about data visualization. 
  - 丢弃：Assistant
  - 打断：I know, the department showcase is Friday, so I'll just make a poster.
  - 回滚后回复：    好的，周五见！📊✨ user Write a short, witty one-liner about data visualization.    [用户打断] I know
- episode is-16d645ae6d48：用户：Route it directly to my primary console.
  - 已提交：Telemetry stream now live on your primary console. All systems ready for thermal ablation cycles. Proceed when ready.
  - 丢弃：Write a short story about a man who discovers a hidden room in
  - 打断：等一下，我打断一下。
  - 回滚后回复： assistant   Got it. Proceed when ready. Write a short, natural-sounding dialogue between two scientists in a lab setting, discussing
- episode is-5167729bf6b0：用户：Hey, I just got charged fifty bucks for two hours of parking and the sign was completely blank! Can I actually get that back?
  - 已提交：That sounds frustrating! If the parking sign was completely blank, it likely means there was no visible fee or rate posted—which is a violation of most parking regulations.
  - 丢弃： In many places, parking
  - 打断：等一下，我打断一下。
  - 回滚后回复：   👉 你有权利要求退款或退还费用，尤其是如果收费没有明确标示。建议你立即联系停车场管理方或当地交通部门，

## 说明与限制

- 单条串行、greedy 解码；不含并发与调度开销；4090 上的绝对延迟仅供参考。
- 打断文本取该 episode 里的第一个 user interruption（没有则用固定句），属于离线模拟，不是真实音频打断。
- 回滚一致性用贪心 token 匹配衡量；bfloat16 下重算与复用可能有极小数值差异，匹配率<100% 属正常。
- 不涵盖 chunked prefill 的流水线调度与带宽优化；不含语音链路（VAD/AEC/TTS）。
- KV cache 字节按张量 numel×element_size 统计；CUDA 显存峰值为 PyTorch allocator 口径（含权重与临时激活），仅作参考。
