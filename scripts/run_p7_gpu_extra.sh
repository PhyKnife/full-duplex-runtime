#!/usr/bin/env bash
# 4090 可选补测（不属于正式门禁，不替代 P7.1 人工验收/P7.2 真实设备门禁）：
#   A) 扩样本：P7_EXTRA_RUNS（默认 10）次 llm_local Qwen3-4B 自动会话 + 延迟拆账
#      → reports/p7_extra_smoke_llm_4b_<i>.md/.json、reports/p7_extra_latency_4b_report.md/.json
#   B) 服务端 --llm-adapter 的 4B + P5 LoRA smoke（adapter 默认 .cache/p5/lora_adapter.pt）
#      → reports/p7_extra_smoke_llm_4b_lora.md/.json
#   C) 摘要 reports/p7_extra_summary.md，最后 push_results.sh 推送 reports（模型/adapter/.cache 不入库）
#
# 用法（在租用 4090 主机 /root/full-duplex-runtime）：
#   bash scripts/run_p7_gpu_extra.sh
# 可选环境变量：
#   P7_EXTRA_RUNS=10           扩样本会话数
#   P7_EXTRA_TURNS=2           每会话轮数（同会话第 1 轮含模型预加载开销；预加载已移出 TTFT）
#   P7_EXTRA_SKIP_EXPAND=1     跳过 A
#   P7_EXTRA_SKIP_LORA=1       跳过 B
#   P7_EXTRA_PUSH=0            跳过 C 的 git push
#   P7_LLM_MODEL=...           4B 模型目录（默认 $ROOT/.cache/models/Qwen3-4B-Instruct-2507）
#   P7_LLM_ADAPTER=...         P5 LoRA adapter 路径（默认 $ROOT/.cache/p5/lora_adapter.pt）
#   P7_EXTRA_DEVICE=cuda / P7_EXTRA_DTYPE=bfloat16 / P7_EXTRA_MAX_NEW_TOKENS=64 / P7_EXTRA_TIMEOUT=300
#   P7_AUTO_DOWNLOAD=1         模型缺失时先尝试 scripts/download_model.sh
#
# 约束：不贴凭据；不提交模型/录音/.cache；结果只作可选补测（自动协议，stub VAD/ASR + 浏览器 TTS 协议），
#       不能当真实设备或 P7.2 正式门禁数字；跑完记得把 4090 时长记入 reports/demo_budget.md 并停实例。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

RUNS="${P7_EXTRA_RUNS:-10}"
TURNS="${P7_EXTRA_TURNS:-2}"
DEVICE="${P7_EXTRA_DEVICE:-cuda}"
DTYPE="${P7_EXTRA_DTYPE:-bfloat16}"
MAX_TOKENS="${P7_EXTRA_MAX_NEW_TOKENS:-64}"
TIMEOUT="${P7_EXTRA_TIMEOUT:-300}"
STAMP="$(date +%Y%m%d-%H%M%S)"
EXTRA_RC=0
EXPAND_STATUS="skipped"
LORA_STATUS="skipped"

echo "== 1/6 同步远端代码（分支 main） =="
git fetch origin main
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "$BRANCH" != "main" ]; then
  echo "当前分支为 ${BRANCH}（非 main），切换到 main 后再拉取 ..."
  if ! git checkout main; then
    echo "无法切到 main：请先处理本地改动（git status），或手动 git checkout main 后重试" >&2
    exit 1
  fi
fi
git pull --rebase --autostash origin main

echo "== 2/6 安装 P7 核心依赖（P7_DEPS=minimal；不装 Piper/语音依赖、不下载模型） =="
P7_DEPS="${P7_DEPS:-minimal}" P7_SKIP_MODELS="${P7_SKIP_MODELS:-1}" bash scripts/setup_p7_env.sh

echo "== 3/6 检查 GPU 与 4B 模型 =="
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          "vram_gb", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
else:
    raise SystemExit("未检测到可用 CUDA（本补测脚本需 4090；本机 CPU 请只跑单测/P8/P9 门禁）")
PY
MODEL="${P7_LLM_MODEL:-$ROOT/.cache/models/Qwen3-4B-Instruct-2507}"
if [ ! -f "$MODEL/config.json" ]; then
  if [ "${P7_AUTO_DOWNLOAD:-0}" = "1" ]; then
    echo "4B 模型缺失，尝试下载到 $MODEL ..."
    MODEL_DIR="$MODEL" bash scripts/download_model.sh
  else
    echo "缺少 4B 模型: $MODEL（可设 P7_AUTO_DOWNLOAD=1 或先 MODEL_DIR=$MODEL bash scripts/download_model.sh）" >&2
    exit 1
  fi
fi
echo "使用模型: $MODEL"

echo "== 4/6 A: 扩样本 llm_local 4B 自动测量 ×${RUNS}（P7_EXTRA_TURNS=${TURNS}） =="
if [ "${P7_EXTRA_SKIP_EXPAND:-0}" = "1" ]; then
  echo "P7_EXTRA_SKIP_EXPAND=1，跳过 A"
  EXPAND_STATUS="skipped_by_env"
else
  FAILED=0
  for i in $(seq 1 "$RUNS"); do
    SID="extra-llm_local-${STAMP}-${i}"
    echo "[${i}/${RUNS}] llm_local 4B smoke（session=${SID}）"
    if ! python3 tools/p7_smoke.py --scenario llm_local \
      --session-id "$SID" \
      --llm-model "$MODEL" --llm-device "$DEVICE" --llm-dtype "$DTYPE" \
      --llm-max-new-tokens "$MAX_TOKENS" \
      --llm-turns "$TURNS" \
      --timeout "$TIMEOUT" \
      --metrics "reports/p7_extra_smoke_llm_4b_${i}.json" \
      --report "reports/p7_extra_smoke_llm_4b_${i}.md"; then
      FAILED=$((FAILED + 1))
    fi
  done
  if [ "$FAILED" -gt 0 ]; then
    EXPAND_STATUS="failed(${FAILED}/${RUNS})"
    EXTRA_RC=1
  else
    EXPAND_STATUS="pass(${RUNS}/${RUNS})"
  fi

  echo "== 4b/6 延迟拆账（本次 extra-llm_local 会话；不覆盖既有 3 次基线报告） =="
  if ! python3 tools/p7_latency_report.py \
    --root "$ROOT/.cache/p7/sessions" --include 'extra-llm_local-*' \
    --min-turns "$TURNS" --llm-contains Qwen3-4B \
    --since "$STAMP" \
    --metrics reports/p7_extra_latency_4b_metrics.json \
    --report reports/p7_extra_latency_4b_report.md; then
    echo "警告：延迟拆账失败（结果可能不完整）" >&2
    EXTRA_RC=1
  else
    # 把本次 /health 的启动预加载/warmup 耗时并入延迟指标与报告（按 session_id 匹配）
    python3 - <<'PY'
import glob
import json
from pathlib import Path
from tools.p7_latency_report import render_report

load = {}
for f in glob.glob("reports/p7_extra_smoke_llm_4b_[0-9]*.json"):
    try:
        m = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    sid = m.get("session_id")
    h = m.get("server_health") or {}
    if sid:
        load[sid] = {
            "llm_load_ms": h.get("llm_load_ms"),
            "llm_warmup_ms": h.get("llm_warmup_ms"),
        }
p = Path("reports/p7_extra_latency_4b_metrics.json")
if p.exists():
    d = json.loads(p.read_text(encoding="utf-8"))
    for s in d.get("sessions", []):
        info = load.get(s.get("session_id"))
        if info:
            for k, v in info.items():
                if v is not None:
                    s[k] = v
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path("reports/p7_extra_latency_4b_report.md").write_text(render_report(d), encoding="utf-8")
    print("已并入 llm_load_ms / llm_warmup_ms（%d 个会话）" % len(load))
PY
  fi
fi

echo "== 5/6 B: 服务端 --llm-adapter 4B+P5 LoRA smoke =="
ADAPTER="${P7_LLM_ADAPTER:-$ROOT/.cache/p5/lora_adapter.pt}"
if [ "${P7_EXTRA_SKIP_LORA:-0}" = "1" ]; then
  echo "P7_EXTRA_SKIP_LORA=1，跳过 B"
  LORA_STATUS="skipped_by_env"
elif [ ! -f "$ADAPTER" ]; then
  echo "跳过 LoRA smoke：缺少 adapter $ADAPTER（可设 P7_LLM_ADAPTER=...）"
  LORA_STATUS="skipped_missing_adapter"
else
  SID="extra-lora-${STAMP}-1"
  echo "llm_local 4B+P5 LoRA smoke（session=${SID}）"
  if python3 tools/p7_smoke.py --scenario llm_local \
    --session-id "$SID" \
    --llm-model "$MODEL" --llm-adapter "$ADAPTER" \
    --llm-device "$DEVICE" --llm-dtype "$DTYPE" \
    --llm-max-new-tokens "$MAX_TOKENS" --llm-turns "$TURNS" \
    --timeout "$TIMEOUT" \
    --metrics reports/p7_extra_smoke_llm_4b_lora.json \
    --report reports/p7_extra_smoke_llm_4b_lora.md; then
    LORA_STATUS="pass"
  else
    LORA_STATUS="fail"
    EXTRA_RC=1
  fi
fi

echo "== 6/6 生成摘要并推送 reports =="
STAMP="$STAMP" RUNS="$RUNS" TURNS="$TURNS" EXPAND_STATUS="$EXPAND_STATUS" \
LORA_STATUS="$LORA_STATUS" ADAPTER="$ADAPTER" MODEL="$MODEL" \
DEVICE="$DEVICE" DTYPE="$DTYPE" python3 - <<'PY'
import glob
import hashlib
import json
import os
import time
from pathlib import Path

runs = int(os.environ.get("RUNS", "10"))
turns = int(os.environ.get("TURNS", "2"))
expand_status = os.environ.get("EXPAND_STATUS", "?")
lora_status = os.environ.get("LORA_STATUS", "?")
adapter = os.environ.get("ADAPTER", "")
model = os.environ.get("MODEL", "")
device = os.environ.get("DEVICE", "cuda")
dtype = os.environ.get("DTYPE", "bfloat16")
stamp = os.environ.get("STAMP", "")

smoke_rows = []
for f in sorted(glob.glob("reports/p7_extra_smoke_llm_4b_[0-9]*.json")):
    try:
        m = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    h = m.get("server_health") or {}
    smoke_rows.append({
        "file": f,
        "session": m.get("session_id"),
        "status": m.get("status"),
        "llm_load_ms": h.get("llm_load_ms"),
        "llm_warmup_ms": h.get("llm_warmup_ms"),
    })

lat = {}
lp = Path("reports/p7_extra_latency_4b_metrics.json")
if lp.exists():
    try:
        lat = json.loads(lp.read_text(encoding="utf-8"))
    except Exception:
        lat = {}
agg = (lat.get("aggregate") or {}).get("metrics") or {}
n_sessions = len(lat.get("sessions") or [])

lora = {}
lora_path = Path("reports/p7_extra_smoke_llm_4b_lora.json")
if lora_path.exists():
    try:
        lora = json.loads(lora_path.read_text(encoding="utf-8"))
    except Exception:
        lora = {}
adapter_sha = None
if adapter:
    try:
        h = hashlib.sha256(open(adapter, "rb").read()).hexdigest()
        adapter_sha = h[:12]
    except OSError:
        adapter_sha = None

def _p95(key: str, field: str) -> str:
    row = agg.get(key)
    if not row:
        return "—"
    return str(row.get(field))

lines = ["# P7 可选 4090 补测摘要（自动；非正式门禁）", ""]
lines.append("> 生成：%s；运行批次：`%s`；模型：`%s`；设备：%s / %s。" % (
    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stamp, Path(model).name, device, dtype))
lines.append("> **定位**：仅 4090 可选自动补测（扩样本 + 服务端 `--llm-adapter` LoRA smoke）；stub VAD/ASR + 浏览器 TTS 协议，"
             "**不替代** P7.1 人工/设备验收与 P7.2 真实设备正式门禁，不作门禁通过结论。")
lines.append("")
lines.append("## A 扩样本（llm_local Qwen3-4B，%d 会话 × %d 轮）" % (runs, turns))
lines.append("")
lines.append("- 状态：`%s`；延迟报告会话数：%d" % (expand_status, n_sessions))
lines.append("- 成功/失败会话：%d 份 smoke 报告；报告：`reports/p7_extra_smoke_llm_4b_*.md`、`reports/p7_extra_latency_4b_report.md` / `.json`" % len(smoke_rows))
lines.append("")
if agg:
    lines.append("| 指标 | n | p50 | p95 | max |")
    lines.append("|---|---|---|---|---|")
    for key in (
        "ttft_ms", "ttft_ms_first_turn_ms", "ttft_ms_after_first_turn_ms",
        "first_audio_after_speech_end_event_ms", "turn_duration_ms",
    ):
        row = agg.get(key)
        if row:
            lines.append("| %s | %d | %s | %s | %s |" % (
                key, int(row.get("n", 0)), row.get("p50"), row.get("p95"), row.get("max")))
    lines.append("")
loads = [r["llm_load_ms"] for r in smoke_rows if isinstance(r.get("llm_load_ms"), (int, float))]
warmups = [r["llm_warmup_ms"] for r in smoke_rows if isinstance(r.get("llm_warmup_ms"), (int, float))]
if loads:
    lines.append("- 启动预加载 `llm_load_ms`：n=%d，min=%.0fms，max=%.0fms（启动开销，不计入 TTFT）" % (
        len(loads), min(loads), max(loads)))
if warmups:
    lines.append("- 启动 warmup `llm_warmup_ms`：n=%d，min=%.0fms，max=%.0fms（启动开销，不计入 TTFT）" % (
        len(warmups), min(warmups), max(warmups)))
if smoke_rows:
    lines.append("- 各次 smoke 状态：`%s`" % ", ".join(
        "%s=%s" % (r["session"], r.get("status")) for r in smoke_rows))
lines.append("")
lines.append("## B 服务端 `--llm-adapter` 4B+P5 LoRA smoke")
lines.append("")
lines.append("- 状态：`%s`；adapter sha256 前缀：`%s`；报告：`reports/p7_extra_smoke_llm_4b_lora.md` / `.json`" % (
    lora_status, adapter_sha or "—"))
if lora:
    res = lora.get("result") or {}
    health = lora.get("server_health") or {}
    lines.append("- smoke 判定：`%s`；`llm_preloaded`=%s；`llm_load_ms`=%s；`llm_warmup_ms`=%s；轮数=%d；token 数=%s" % (
        lora.get("status"), health.get("llm_preloaded"), health.get("llm_load_ms"),
        health.get("llm_warmup_ms"), len(res.get("turns") or []), res.get("n_llm_tokens")))
    checks = lora.get("checks") or []
    failed = [c.get("name") for c in checks if not c.get("ok")]
    lines.append("- 检查项：%d 项%s" % (
        len(checks), "全部通过" if not failed else "未通过：" + ", ".join(failed)))
lines.append("")
lines.append("## 限制（不要当门禁）")
lines.append("")
lines.append("- 以上为自动协议/离线补测结果；真实桌面 Chrome 麦克风/扬声器、AEC 回环、Android/iPhone 仍待 P7.1 人工验收。")
lines.append("- 真实设备播放/打断/AEC、更多真实设备样本与 P7.2 正式门禁仍待；不得用本摘要代替。")
lines.append("- 模型、adapter 与 `.cache` 不入库；本次 4090 时长/费用请记入 `reports/demo_budget.md`，跑完停止实例。")
lines.append("")
Path("reports/p7_extra_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("摘要 -> reports/p7_extra_summary.md")
PY

if [ "${P7_EXTRA_PUSH:-1}" = "1" ]; then
  bash scripts/push_results.sh
else
  echo "P7_EXTRA_PUSH=0，跳过 push"
fi

echo "P7 可选 4090 补测完成（退出码=${EXTRA_RC}）：reports/p7_extra_summary.md、p7_extra_* 报告与指标；请把 4090 时长记入 reports/demo_budget.md 并停止实例"
exit "$EXTRA_RC"
