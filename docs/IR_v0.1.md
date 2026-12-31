# 事件 IR v0.1

> 训练与运行时共用本定义（同源窗口）。代码实现：`runtime/events/ir.py`；JSON Schema：`schema/events/v0.1/episode.schema.json`。

## 目的

把全双工对话拆成可复现的时间线：谁在什么时间说话、何时出现决策点、决策点应该采取什么动作、对应的语义状态与延迟预算是什么。

## 顶层字段

| 字段 | 必填 | 说明 |
|---|---|---|
| ir_version | 是 | 固定 `0.1`；不兼容改动必须升版本 |
| episode_id | 是 | episode 唯一标识 |
| source | 是 | 数据来源（dataset、license、url、note） |
| language | 否 | 语言代码 |
| latency_budget | 是 | 延迟预算（见下） |
| events | 是 | 事件边界列表 |
| decision_points | 是 | 决策点列表 |

## 延迟预算 latency_budget

| 字段 | 含义 |
|---|---|
| first_token_ms | 首 token 延迟上限 |
| interrupt_response_ms | 被打断时的响应上限 |
| yield_ms | 让步延迟上限 |

所有值均为正整数毫秒；决策点可用 `latency_budget` 覆盖 episode 级预算。

## 事件 events

| 字段 | 说明 |
|---|---|
| event_id | 事件唯一标识 |
| actor | `user` 或 `agent` |
| kind | `speech` / `backchannel` / `interruption` |
| t_start_ms, t_end_ms | 毫秒时间边界，满足 `0 <= start < end` |
| text | 可选文本 |

用户说话区间由 actor=user 的事件合并得到（见 `user_speech_intervals`）。

## 状态 state_before（7 种）

| 状态 | 含义 |
|---|---|
| silence | 静默：无人说话、也不在接话窗口内 |
| listening | 监听：用户在说话 |
| ready_to_speak | 准备说：用户刚说完，处于接话窗口内 |
| speaking | 说话：代理正在说话 |
| interrupted | 被打断：代理说话时用户抢占 |
| yielding | 让步：代理让出话轮 |
| backchannel | 附和：代理发出短反馈 |

## 时机动作 gold_action（5 种）

| 动作 | 含义 |
|---|---|
| speak | 说：开始话轮 |
| hold | 不说：保持沉默；被打断时表示让出话轮 |
| continue_listen | 继续听：用户仍在说，不做动作、不打断 |
| interrupt | 打断：抢用户的话轮 |
| backchannel | 附和：短反馈（嗯嗯、对、好的） |

## 语义状态 semantic_state

| 字段 | 必填 | 说明 |
|---|---|---|
| turn_index | 否 | 当前轮次 |
| user_speaking | 是 | 用户是否正在说话 |
| user_speech_ms | 是 | 用户当前这段说话的累计时长 |
| silence_ms | 是 | 距用户最近一次停止说话的时长（不说话时为 0） |
| requires_response | 是 | 语义上是否需要代理回应 |
| user_cue | 否 | none / pause / backchannel_cue / long_monologue |
| last_user_text, last_agent_text | 否 | 语义上下文文本 |
| user_partial_text | 否 | 用户当前话轮的部分转录（用于区分附和/打断等语义信号） |

## 状态转移（规则版 v0.1，同源）

实现在 `runtime/fsm/rule_fsm.py`，被回放、训练（生成事件窗口）与运行时共用。

- 进入决策点前归一化（可多步）：用户在说话时 `silence/ready_to_speak → listening`；用户说完且在接话窗口内 → `ready_to_speak`；超出窗口 → `silence`；代理还在说话 → 保持 `speaking`（用户开口不等于自动打断）；代理说话结束 → `listening/ready_to_speak/silence`；`interrupted → yielding → listening`。
- 用户开口（附和或打断）时，决策点在 `speaking` 状态：时机头判断 `speak`（继续说话，例如用户只是附和）还是 `hold`（让出话轮，用户打断）。`hold` 进入 `interrupted` → `yielding` → `listening`。
- 附和与打断不能只靠“用户是否在说话”区分，需要语义/声学信号；IR 提供 `user_partial_text` 等字段。
- 规则默认 `allow_interrupt = false`：不主动打断用户；面对用户打断时规则只会继续 `speak`（这是基线的主要缺口）。
- 附和受最短用户说话时长与冷却时间约束。

## 校验与回放

```
python3 -m replay.cli validate --ir data/seed/episodes.jsonl
python3 -m replay.cli replay --ir data/seed/episodes.jsonl --out-log reports/replay_log.jsonl --report reports/demo_report.md
python3 -m unittest discover -s tests -t . -v
```

## 版本规则

- 只加可选字段：仍为 v0.1。
- 修改已有字段语义、枚举或必填性：必须升到 v0.2，并在回放日志中体现。
- 每次回放日志携带 `ir_version` 与 `log_hash`，用于审计与复现。
