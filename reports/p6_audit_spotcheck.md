# P6 审计链抽检（随机 episode 重放）

> 每条决策核对：事件时间/状态、置信度、动作、延迟预算、版本号；`log_hash` 可复算且两次重放一致（H3）。

- 数据：`/home/frankli/dsh-workspace/data/derived/interactspeech_val.jsonl`；随机抽 20 个 episode（seed=0）；时间（UTC）：2027-01-01T01:17:45Z

| 策略 | episode | 决策点 | IR 有效 | 重放确定 | hash 可复算 | 字段错误 episode | 判定 |
|---|---|---|---|---|---|---|---|
| rule（rule-fsm-v0.1） | 20 | 175 | 20/20 | 20/20 | 20/20 | 0 | 通过 |
| sft_head（timing-head-timing-head-v0.1） | 20 | 175 | 20/20 | 20/20 | 20/20 | 0 | 通过 |
| grpo_head（timing-head-timing-head-grpo-v0.1） | 20 | 175 | 20/20 | 20/20 | 20/20 | 0 | 通过 |

## 策略版本

| 策略 | 权重文件 | 权重 sha256 |
|---|---|---|
| rule | - | - |
| sft_head | /home/frankli/dsh-workspace/runtime/timing_head/weights_v0.1.json | cb0a396311e8aad9… |
| grpo_head | /home/frankli/dsh-workspace/runtime/timing_head/weights_grpo_v0.1.json | ff240b1c26a0242e… |

## 抽样 episode 的 log_hash（默认 SFT 头）

| episode_id | 决策点数 | log_hash |
|---|---|---|
| is-0f0359ad640f | 8 | 9c606ef96ff50b5e3b49f6fa367363354a3c62612362d66630e71d09c3d5e901 |
| is-218edcbe85ef | 10 | 2662bd8b1c29da788854bfb80be40179f374fc37965fe8a9a999390d3c7ac972 |
| is-31daa390cd7a | 6 | f761aada291ca4c916bdf81023afccee73922c6927d073b088ba319dc4896f3f |
| is-321b1cb3c804 | 8 | fb3afc4102e9d7ca134182447400c38258774b2b4e6c8227a7f0224905289e22 |
| is-4d2cbe807569 | 11 | fc7869267a14cb58e6858f526145098e27c372e065032966f311f3dfc320966c |
| is-589104fa955c | 15 | 4727cec57ffaa48ced1972cef4cb50a696c7307561e47f3d695cbb27b026e8a4 |
| is-5bc1ca632898 | 7 | 7a801c452a1ddac2568870a4d4c79f4289e8eacf4f6a5fc643f500690fc40bdd |
| is-641a866d68ca | 8 | d3ac4ef45b76a1b9713b03ed9f2e5e429d0b14e9c1e4c450e3755715123a6685 |
| is-6bd00a3dec80 | 13 | 9d42ababd6378480ef61b3eb2311cbf8856cdfd3126031a6505a575a4bde67a6 |
| is-7ed7ac94dd52 | 10 | f6b6da6bab6eca885ebbdd9b64623eb9e99e847faa6f84001ad3f7ca8cc1a400 |
| is-88949386c474 | 11 | 02995e05026cf90b473799a9f923de64e412797eefd31f87ab6ef21d2caa0547 |
| is-90092c682f69 | 4 | d98445048b975de52cab2eac9b965d6e608fc4354cdd660b40e8fe9a039e2341 |
| is-94fedc111f8b | 10 | 4c186b0e6fb8d768ec85aa4fadd97713bee182d7c4cbe97df0d79766147fb83d |
| is-a81756b409f4 | 4 | 9a3767897cc8c8a9f15ceaaa3fcee6d385ce032254d66c57a93e317538032dcd |
| is-ab2a8bf6a782 | 11 | be8ccfff8f09104ffd1af93a58dc06aa2f63e9fea3c512c036981b0fc03f6686 |
| is-b2031c2d67e9 | 3 | 698edaa76b82a641c324dd753b791c8b6ab3fe8828b805782361fac0404465af |
| is-b447c5424d3a | 8 | 5ca03b184d51a4316012d2c14bed83da50587ea6b40837f4b291512f6d0a2779 |
| is-bb3f45250183 | 7 | fb98bd0feb4188676866105940af9b5fb0137457a2d1a234a36766060cda9384 |
| is-ce1d54a378a2 | 8 | 99168c96d85ccd75d0579643e9ecb51357802f10caafbd867b135beb6fc2772e |
| is-da6ff45e6aa1 | 13 | 2d50544ee1d172f1ebcc707c538f45749804d90d51fa590da1bc55b11d519120 |

## 结论

- 审计链抽检：**通过**（20 个 episode × 3 个策略；全部通过才为通过）。
- 说明：本脚本从 IR + 权重现场重放得到 log_hash，不依赖历史日志文件（历史 val 日志不入库）；同环境同版本下哈希可复算。
- 局限：仅文本级回放审计，不含音频/实时链路（P7–P9）；未审计外部 API 调用（教师仅在离线层，不在决策链）。
