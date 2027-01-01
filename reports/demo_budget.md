# Demo 租用成本记录（金额待填）

> 目标：记录验证型 Demo 阶段实际 GPU 租用花费；**金额与平台由用户填写**。
> 预算参考（docs/PLAN.md §12）：¥60–325，建议上限 ¥500；1×24GB 按小时，30–60 GPU 小时。

## 已租用设备（用户提供）

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（23028 MiB） |
| 驱动支持的 CUDA | 12.4 |
| 平台 / 公司 | 待确认（1.24 元/小时与 2026-12-31 算家云 4090 参考价一致） |
| 实例规格（CPU/内存/磁盘） | 待填 |
| 镜像 | 待填 |
| 租用起止时间 | 待填 |
| 计费方式 / 单价 | 按小时 **¥1.24 / 小时** |
| 实际使用时长 | 待填（小时） |
| **实际花费** | **待填（= 1.24 × 实际使用小时数，¥）** |
| 是否保存自定义镜像 | 待填 |

## 已确认的软件栈

| 项 | 值 |
|---|---|
| Python | 待填 |
| torch | torch 2.6.0+cu124（scripts/setup_gpu_env.sh 按驱动 12.4 自动安装） |
| transformers / accelerate | 由 scripts/setup_gpu_env.sh 安装到 .cache/vendor |
| 基座模型 | Qwen/Qwen3-4B-Instruct-2507（约 8GB；Apache-2.0） |
| 数据集 | 1f/interactspeech（约 95MB） |

## 实际运行记录

| 日期 | 任务 | GPU 小时（估） | 花费 | 备注 |
|---|---|---|---|---|
| 2026-12-31 | bootstrap（依赖/数据/测试/特征时机头）+ 共享 backbone 抽取与训练（train 2000 / val 1000 episodes） | 待填 | 待填 | 结果见 reports/backbone_head_report.md |
| 2027-01-01 | P7 可选补测：10 会话 × 2 轮 4B 扩样本 + 服务端 `--llm-adapter` 4B+P5 LoRA smoke（`scripts/run_p7_gpu_extra.sh`） | 待填 | 待填 | 结果见 reports/p7_extra_summary.md、p7_audio_report.md §15；金额/时长由用户填写 |
| 待填 | | | | |

## 合计

- 单价：**¥1.24 / 小时**
- 实际花费合计：**待填**（= 1.24 × 使用小时数）
- 参考：按 1 小时计 ¥1.24，按 2 小时计 ¥2.48，按 5 小时计 ¥6.20；仍远低于 PLAN §12 的 ¥60–325 预算。
- 与预算对比：待填
