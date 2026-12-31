# Demo 租用成本记录（金额待填）

> 目标：记录验证型 Demo 阶段实际 GPU 租用花费；**金额与平台由用户填写**。
> 预算参考（docs/PLAN.md §12）：¥60–325，建议上限 ¥500；1×24GB 按小时，30–60 GPU 小时。

## 已租用设备（用户提供）

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（23028 MiB） |
| 驱动支持的 CUDA | 12.4 |
| 平台 / 公司 | 待填 |
| 实例规格（CPU/内存/磁盘） | 待填 |
| 镜像 | 待填 |
| 租用起止时间 | 待填 |
| 计费方式 / 单价 | 待填（¥/小时） |
| 实际使用时长 | 待填（小时） |
| **实际花费** | **待填（¥）** |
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
| 待填 | | | | |

## 合计

- 实际花费合计：**待填**
- 与预算对比：待填

