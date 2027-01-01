# 数据说明

## 公开数据集：1f/interactspeech

- 来源：HuggingFace 数据集 [`1f/interactspeech`](https://huggingface.co/datasets/1f/interactspeech)（InteractSpeech: A Speech Dialogue Interaction Corpus for Spoken Dialogue Model，Findings of EMNLP 2025 的 text-and-timeline 发布）。
- 内容：`data/train-0000{0,1,2}.parquet`，59,020 条记录，含对话文本、说话人时间戳、interaction events（backchannel / interruption）、overlap regions。
- 许可证：**HF 数据集卡未声明许可证**（license: None）。因此：
  - 原始 parquet 与派生 IR 均**不入库**（`.cache/` 与 `data/derived/` 已 gitignore）；
  - 本仓库只提交转换脚本 `tools/convert_interactspeech.py`；
  - 若需再分发或商用，先确认原始语料（含 SODA / DialogSum / MultiWOZ 等文本来源）的许可。
- 已知限制（影响结论）：
  - 只有 user 侧的附和/打断（agent 主动附和样本极少），因此 `backchannel` 类无训练/评测支持；
  - 没有 agent 打断 user 的样本，`interrupt` 类无支持；
  - 无音频；`user_partial_text` 取用户话轮前 5 词（近似 oracle 部分文本）。

## 如何复现

```bash
# 1) 下载数据集（约 95MB）
mkdir -p .cache/interactspeech
for i in 00000 00001 00002; do
  curl -sL -o .cache/interactspeech/train-$i.parquet \
    https://huggingface.co/datasets/1f/interactspeech/resolve/main/data/train-$i.parquet
done

# 2) 准备依赖（工作区内 vendor 目录，不污染系统）
python3 -m pip install --target .cache/vendor pyarrow numpy scikit-learn

# 3) 转 IR
PYTHONPATH=.cache/vendor python3 tools/convert_interactspeech.py

# 4) 规则基线回放
python3 -m replay.cli replay --ir data/derived/interactspeech_val.jsonl \
  --out-log reports/interactspeech_val_rule_log.jsonl --report reports/interactspeech_val_rule_report.md

# 5) 训练时机头并生成对比报告
PYTHONPATH=.cache/vendor python3 tools/train_timing_head.py
```

## 合成冒烟数据

`data/seed/episodes.jsonl`：人工构造的 4 条 episode，仅用于测试管线，不用于任何结论。

P7.0 语音冒烟用的样本音频（HF `Narsil/asr_dummy` 小样本）与 Silero/faster-whisper 模型只下载到本机 `.cache/p7/samples/`、`.cache/models/`，**不入库**；见 `scripts/setup_p7_env.sh`。

P7.1 服务端流式 TTS 使用 `piper-tts==1.2.0`（MIT）+ `piper-phonemize`（MIT）与声音 `en_US-ljspeech-high`（模型卡：LJSpeech public domain，HF `rhasspy/piper-voices` license: MIT），模型约 114MB 只放 `.cache/models/piper/`，**不入库**。新版 piper-tts 1.9.x 为 GPL-3.0-or-later，本项目刻意 pin 1.2.0；中文 Piper 声音（如 zh_CN-huayan）模型卡 License Unknown，未下载，分发/商用前需先确认。
