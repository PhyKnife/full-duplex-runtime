# P5 held-out 对话偏好评估（base vs LoRA）

> 同一 held-out prompt 下 base 与 base+LoRA 各自贪心生成，LLM 裁判两两比较（A/B 顺序按 seed 随机化）；仅离线评估。

| 项 | 值 |
|---|---|
| held-out 数 | 50（从 InteractSpeech train 抽样，排除训练集 prompt 哈希） |
| 模型 / adapter | Qwen3-4B-Instruct-2507 + LoRA（sha256 e09edc0a48b5897d…） |
| 生成 | greedy，max_new_tokens=256，seed=42 |
| 裁判 | qwen3.8-flash @ https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1（模板 p5-judge-pair-v1） |
| LoRA 胜 / 负 / 平 / 未知 | 41 / 9 / 0 / 0 |
| 胜率（不含平/未知） | 0.820 ± 0.106（95% CI，n=50） |
| 平均长度（字符） | base 346 / LoRA 398 |
| 裁判失败调用 | 0 |

## 样例（前 5 条）

- ho-0000（winner=lora，swapped=False）
  - 用户：Oh, thank goodness. Do I need to book a slot for that?
  - base：No, it's usually done online during orientation—just log in to the student portal and follow the prompts. Easy! 😊
  - LoRA：It depends on the school, but usually you just show up during orientation week and sign up in person or through a simple online form. If they require booking, they’ll tell you—check the student center’s orientation schedule or ask the international office.
- ho-0001（winner=lora，swapped=True）
  - 用户：Okay, how do I even pick one?
  - base：Great question! Here’s how to pick a safe and simple crypto exchange:  1. **Start with a beginner-friendly platform**      Look for exchanges that are easy to use and have clear guides. Top picks for beginners:    - **Binance** – Huge selection, good for learning, but has a lot of features (you can 
  - LoRA：Great question. Here’s a simple checklist to pick a safe exchange:  1. **Start small** – Use a small account, like a demo or a tiny balance, before jumping in. 2. **Check the country** – Some exchanges are blocked or restricted in your region. Use a local exchange if possible. 3. **Look for a good s
- ho-0002（winner=lora，swapped=True）
  - 用户：That's great. How do I register for this Friday's session?
  - base：Just come along! No need to register—just show up on Friday at the usual spot (usually the library lounge or the student center). We’ll greet you and start chatting right away. 😊   If you’d like, you can bring a topic you’d like to talk about—like travel, hobbies, or your studies—and we’ll help you 
  - LoRA：I don’t have the exact registration details, but you should check the English Corner’s official page, social media, or contact the organizer directly. If you tell me the group’s name or where you found the post, I can help you find the registration link or instructions.
- ho-0003（winner=lora，swapped=True）
  - 用户：Okay, so I basically just shape it and bake it. Seems almost too easy.
  - base：Exactly! Shape it, set it, and bake it—no messy tools, no drying time, no fuss. It’s like sculpting with magic. 🎨🔥
  - LoRA：Yeah, it’s surprisingly easy—but there are a few things to keep in mind:  - **Shaping:** It’s soft and pliable when warm, so you can sculpt it freely. Cool it a bit before final details. - **Baking:** It needs a specific oven temp and time; overbaking makes it brittle, underbaking leaves it soft. - 
- ho-0004（winner=lora，swapped=False）
  - 用户：I need to decide right now for our hotel catering team building—ropes course or a cooking competition? I'm totally out of time to pitch this!
  - base：Quick pick: **Ropes course** — it builds teamwork, trust, and problem-solving under pressure, which is *exactly* what a catering team needs. Plus, it’s more energizing and less food-related stress! 🏃‍♂️💪  If you *really* want to go cooking, just say the word — I’ve got a recipe for a team-building m
  - LoRA：Go with the **cooking competition**—it’s faster to pitch, fits a team-building agenda, and you can make it a fun, low-cost “catering team” challenge. If you want ropes course, you’d need a longer pitch and more logistics.

## 限制

- 裁判与 Qwen 教师同厂（有偏差风险）；可用 P5_JUDGE_MODEL / P5_JUDGE_BASE 换裁判，结果会变。
- held-out n=50，单次生成（greedy）；仅能作为方向性证据，不能替代人工评测/更大样本。
- held-out 来自同一数据集 train 分布，不等于真实线上分布；不含音频/实时链路。
