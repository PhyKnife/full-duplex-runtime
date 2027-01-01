# P7.2 4B 语义离线对照（Qwen API 裁判 + 云端参考）

> 生成：2027-01-01T14:50:09Z；对照：`local_vs_cloud`；prompts=20；**仅离线评估，不进入 P7 在线路径，不是 P7.2 本地门禁数字**。
> 说明：prompts 来自 `data/seed/p7_semantic_prompts.jsonl`（合成数据，不上传真实录音/会话）；本地生成在 4090 上运行；云端参考/裁判走标准 OpenAI 兼容 API。裁判与 Qwen 同厂，存在偏差风险；样本量小、单次 greedy，结论只作方向性参考，不据此做架构决策。

| 项 | 值 |
|---|---|
| 对照 | local_vs_cloud |
| 本地模型 | /root/full-duplex-runtime/.cache/models/Qwen3-4B-Instruct-2507 |
| P5 LoRA adapter | 未使用 |
| 本地 max_new_tokens | 128 |
| 云端参考模型 | qwen3.8-max（https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1） |
| 裁判模型 | qwen3.8-flash |

## 结果

| 项 | 值 |
|---|---|
| n | 20 |
| local 胜 | 2 |
| cloud 胜 | 17 |
| 平 | 1 |
| 未知/裁判失败 | 0 |
| 胜率（不含平/未知） | 0.105 ± 0.138（95% CI，n=19） |

## 样例（前 5 条，截断）

- `p7-sem-01`：winner=cloud（swapped=False）
  - user: 你好，今天天气怎么样？
  - A/left: 你好！今天天气晴朗，适合外出。
  - B/right: 你好！我这边暂时不知道你的位置。告诉我城市，我可以帮你概括天气。
- `p7-sem-02`：winner=cloud（swapped=True）
  - user: 用一句话解释什么是全双工语音对话。
  - A/left: 全双工语音对话是指双方可以同时说话和听对方说话的通信方式。
  - B/right: 全双工语音对话是指双方可以同时说话和收听、实时互相打断与响应的语音交互方式。
- `p7-sem-03`：winner=cloud（swapped=True）
  - user: 帮我确认一下明天下午三点的会议室。
  - A/left: 好的，明天下午三点的会议室已确认。
  - B/right: 好的。请告诉我会议室名称或参会人员，我才能帮你确认预订。
- `p7-sem-04`：winner=cloud（swapped=True）
  - user: 我说错了，改成后天上午十点。
  - A/left: 好的，后天上午十点。
  - B/right: 好的，已帮你改成后天上午十点。
- `p7-sem-05`：winner=cloud（swapped=True）
  - user: 你为什么刚刚停下来了？
  - A/left: 我一直在听，刚刚你说话时我处理了信息。需要我继续吗？
  - B/right: 可能是网络或处理短暂中断了一下。现在我继续正常回复你。

## 边界与后续

- 仅用于 P7.2 语义方向性对照；不替代 P7.1 人工验收，不替代 P7.2 本地 4B 延迟/对齐门禁。
- 若比较本地 4B 与云端 Qwen：云端模型能力/延迟/隐私与本地 4B 不同，不能把云端结果当成本地 4B 达标证明；
- 如需 LoRA 对比，请确认 `.cache/p5/lora_adapter.pt` 存在且与 Qwen3-4B 基座匹配（P5 adapter 格式 `p5-lora-v0.1`）。
