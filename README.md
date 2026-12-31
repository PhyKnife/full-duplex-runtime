# full-duplex-runtime

全双工对话/交互系统的解码运行时。定位是 **流式语义解码 + 事件级时机决策 + 双流调度**，不是纯音视频生成系统。

当前处于**验证型 Demo 实施阶段**（详见 [docs/PLAN.md](docs/PLAN.md) §11）；计划见 [docs/PLAN.md](docs/PLAN.md)。

## 核心思路

- 在线路径：双流解码（语义流 + 轻量时机流）+ 事件状态机 + 流式 KV Cache 管理 + 延迟预算与回退。
- 离线供能：事件级 GRPO（单教师、KL 锚定到 SFT）与多教师蒸馏（路由→兼容性诊断→动态加权），**不进入在线解码关键路径**。
- 价值中心：可观测、可回滚、可统计验证。

## 阶段

| 阶段 | 内容 |
|---|---|
| P0 | 口径与门禁冻结：事件 IR、指标门禁、基座能力基线、标注可行性 |
| P1 | 规则版状态机与回放器 |
| P2 | 流式语义解码与 KV Cache |
| P3 | 轻量时机头与校准 |
| P4 | 事件级 GRPO（前置门禁） |
| P5 | 离线多教师蒸馏 |
| P6 | 端到端门禁与审计闭环 |
| P7 | 语音 I/O 最小闭环（VAD/ASR → 运行时 → TTS） |
| P8 | 实时与打断工程（AEC、可取消 TTS、音频流） |
| P9 | 产品化门禁（延迟拆账、并发、监控、隐私） |

## 目录

`schema/events/`（IR schema）、`runtime/events/`（IR 加载/校验）、`runtime/fsm/`（规则版状态机）、`replay/`（回放器 CLI）、`eval/`（指标）、`tests/`（单元测试）、`data/seed/`（合成冒烟数据）、`reports/`（回放报告与日志）、`docs/`（计划与 IR 说明）。后续：`runtime/timing_head/`、`runtime/kv/`、`train/`、`audit/`。

## Demo 快速开始

```bash
python3 -m replay.cli validate --ir data/seed/episodes.jsonl
python3 -m replay.cli replay --ir data/seed/episodes.jsonl --out-log reports/replay_log.jsonl --report reports/demo_report.md
python3 -m unittest discover -s tests -t . -v
```

事件 IR 定义见 [docs/IR_v0.1.md](docs/IR_v0.1.md)。

## 说明

- 工作区指引见 [AGENTS.md](AGENTS.md)。
- 当前 `data/seed/` 是合成冒烟数据，仅用于验证管线，不能用于任何结论。
