# 工作区指引（AGENTS.md）

本项目按 docs/PLAN.md 推进：**全双工解码运行时**（流式解码 + 事件级时机控制 + 双流调度）。当前阶段：计划草案待用户批准，**未批准前不实施**。

## 约定

- 交流与文档使用简体中文；任务树标题/说明也使用简体中文。
- 顺序：规则状态机 → 轻量时机头 → 事件级 GRPO → 离线多教师蒸馏；先基线后学习。
- 可回滚优先：每完成一个里程碑做一次 git commit；不要留下不可复现的中间状态。
- 事件定义同源：训练窗口定义必须与运行时共用同一份事件 IR 代码路径。
- 每个时机决策必须可审计：事件、置信度、动作、延迟、版本号。
- 第一次微调前记录基座通用能力基线分数，用于灾难性遗忘监控。
- DSH fine-tune 数据 <20 条时结论标记为“无统计意义”，不据此做架构决策。

## 硬约束（来自立项结论）

- GRPO 与多教师蒸馏只在离线供能层，**不得进入在线解码关键路径**；推理期不调用多教师。
- 多教师禁止简单平均：先路由 → 兼容性诊断 → 动态加权。
- 时机流必须轻量（小分类/策略头），不能每 token 跑大模型。
- KL 锚定到 SFT 是必选项，不是可选项。
- 不确定时回退“继续听”，避免抢话。
- Antigravity 长期链路只走 AI Studio / Vertex AI 标准 API 路由；不写入消费级账号 + 第三方客户端/代理。
- 神经奖励模型不能替代显式时间边沿奖励（FCDR 风格显式奖励）。

## 环境事实（2026-12-31）

- WSL2 Ubuntu 22.04，Python 3.10.12，Node 26 / pnpm 12，git 2.34；内存 7.7 GiB，8 核。
- 无可用 GPU（nvidia-smi 报 NVML blocked），训练算力待租用后再决策。
- 文件沙箱 workspace-write + bwrap 0.6.1（enforcement full）；工作区外只读。
- Python 依赖请装在工作区内虚拟环境 `.venv/`（不要系统级 pip install）。
- 工作区根：/home/frankli/dsh-workspace；计划文档：docs/PLAN.md。

## 建议目录（实施后）

`schema/events/`、`runtime/fsm/`、`runtime/timing_head/`、`runtime/kv/`、`replay/`、`eval/`、`train/grpo/`、`train/distill/`、`audit/`、`docs/`。
