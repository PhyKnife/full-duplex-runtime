# P9 隐私与安全自动审核

> 生成：2027-01-01T22:59:16Z；仓库：`/home/frankli/dsh-workspace`；已跟踪文件 265 个；**总体：通过**

| 检查 | 判定 | 说明 |
|---|---|---|
| no_audio_or_model_binaries_tracked | 通过 | 已跟踪音频/模型扩展名文件 0 个；非 P3 时机头 .npz 0 个（P3 时机头 npz 4 个：runtime/timing_head/weights_backbone_no-partial.npz, runtime/timing_head/weights_backbone_none.npz, runtime/timing_head/weights_backbone_partial-1word.npz, runtime/timing_head/weights_backbone_v0.1.npz） |
| no_cache_or_timeline_tracked | 通过 | 已跟踪 .cache/时间轴/日志 0 个；.gitignore 覆盖 .cache/ 与 data/derived/：是 |
| no_secret_values_tracked | 通过 | 扫描已跟踪文本文件 261 个；疑似凭据值命中 0 处、敏感文件名 0 个（只报文件/行号，不输出值） |
| server_default_local_bind | 通过 | runtime/audio/server.py 的 --host 默认为 127.0.0.1：是 |
| online_audio_no_external_cloud | 通过 | 在线语音路径文件 12 个；外部 URL/云 API 命中 0 处（离线评估脚本如 P5/P7.2 语义对照需显式 key，不在在线路径） |
| manual_acceptance_record_untouched | 信息项 | 人工验收记录 reports/p7_1_manual_acceptance.md 由用户本地维护；自动审核不读取其内容、不纳入自动提交（当前未提交改动：是） |

## 限制

- 本审核为仓库级自动检查，不代替人工隐私/合规评审，也不覆盖运行时日志/录音设备的本地治理。
- 凭据检测基于模式匹配，不能保证发现所有秘密；报告不输出任何疑似凭据值。
- 未做公网部署/网络边界/渗透测试；端口默认仅本机，隧道/HTTPS 使用规则见 docs/P7.md §6。

## 复现

```bash
bash scripts/run_p9_gate.sh
PYTHONPATH=.cache/vendor:. python3 -m audit.privacy_check \
  --report reports/p9_privacy_security_audit.md \
  --metrics reports/p9_privacy_security_audit.json
```
