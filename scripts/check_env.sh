#!/usr/bin/env bash
# 重建后环境自检（只读，不安装）：python / 数据 / 测试 / torch+cuda / 模型 / 报告 / dsh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.cache/vendor${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$HOME/.local/node/bin:$PATH"
ok=1
show() { printf '%-34s %s\n' "$1" "$2"; }

if python3 --version >/dev/null 2>&1; then show "python" "$(python3 --version 2>&1)"; else show "python" "缺失"; ok=0; fi

if [ -f data/derived/interactspeech_train.jsonl ] && [ -f data/derived/interactspeech_val.jsonl ]; then
  show "data (InteractSpeech IR)" "OK"
else
  show "data (InteractSpeech IR)" "缺失（运行 bash scripts/bootstrap.sh）"; ok=0
fi

if python3 -m unittest discover -s tests -t . >/dev/null 2>&1; then show "unit tests" "OK"; else show "unit tests" "失败"; ok=0; fi

torch_out="$(python3 - <<'PY'
try:
    import torch
    if torch.cuda.is_available():
        print(torch.__version__, 'cuda', True, torch.cuda.get_device_name(0))
    else:
        print(torch.__version__, 'cuda', False)
except Exception as exc:
    print('missing:', exc)
PY
)"
show "torch" "$torch_out"

if [ -f .cache/models/Qwen3-4B-Instruct-2507/config.json ]; then show "model Qwen3-4B-Instruct-2507" "OK"; else show "model Qwen3-4B-Instruct-2507" "未下载（bash scripts/download_model.sh）"; fi

for f in reports/interactspeech_val_comparison.md reports/backbone_head_report.md reports/p2_streaming_report.md; do
  if [ -f "$f" ]; then show "report: $f" "OK"; else show "report: $f" "缺失"; fi
done

if command -v dsh >/dev/null 2>&1; then show "dsh" "$(dsh --version 2>/dev/null)"; else show "dsh" "未安装（bash scripts/setup_dsh.sh）"; fi

echo
if [ "$ok" = "1" ]; then echo "核心自检通过"; else echo "有缺失项，见上"; fi
