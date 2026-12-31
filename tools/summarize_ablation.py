"""汇总三种消融（none / no-partial / partial-1word）的随机子集复测结果。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(x) -> str:
    return "%.1f%%" % (100.0 * x)


def main() -> int:
    modes = ["none", "no-partial", "partial-1word"]
    rows = []
    for m in modes:
        p = ROOT / "reports" / ("ablation_" + m + "_metrics.json")
        if not p.exists():
            print("missing:", p)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append((m, d))
    if not rows:
        print("no ablation metrics found")
        return 1
    lines = ["# 消融 + 随机子集公平复测", ""]
    lines.append("> 使用 episode_id 哈希取模随机抽样（非文件顺序前 N 个）；user_partial_text 三档：none / no-partial / partial-1word。")
    lines.append("")
    lines.append("| 模式 | n_val | 规则 macro-F1 | 特征头 macro-F1 | 共享表征准确率 | 共享表征 macro-F1 | 共享表征 hold F1 | 共享表征 ECE |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m, d in rows:
        hb = d["backbone_head"]
        rule = d["rule"]
        feat = d.get("feature_head") or {}
        lines.append("| %s | %d | %.3f | %.3f | %s | %.3f | %.3f | %.4f |" % (
            m,
            d.get("n_val", 0),
            rule["macro_f1"],
            feat.get("macro_f1", 0.0) if feat else 0.0,
            pct(hb["accuracy"]),
            hb["macro_f1"],
            hb["per_class"]["hold"]["f1"],
            d.get("backbone_ece_post", 0.0),
        ))
    lines.append("")
    lines.append("- 同一模式内三种策略使用同一 val 子集，可比；不同模式各自随机抽样（抽样模数固定）。")
    lines.append("- 观察：去掉 partial text 后 hold F1/acc 下降多少，反映对近似 oracle 文本的依赖程度；partial-1word 介于两者之间。")
    lines.append("")
    out = ROOT / "reports" / "ablation_summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
