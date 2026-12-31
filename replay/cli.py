"""Demo 回放 CLI：validate / replay / 生成报告。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eval.metrics import classification_metrics, interrupt_stats
from replay.engine import replay_all
from runtime.events.ir import ACTIONS, IRError, load_jsonl, validate_episode
from runtime.fsm.rule_fsm import RulePolicy


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        episodes = load_jsonl(args.ir)
    except IRError as exc:
        print("校验失败: " + str(exc), file=sys.stderr)
        return 1
    print("校验通过: %d 个 episode，%d 个决策点" % (
        len(episodes),
        sum(len(ep["decision_points"]) for ep in episodes),
    ))
    return 0


def _fmt_pct(x: float) -> str:
    return "%.1f%%" % (x * 100.0)


def build_report(episodes: list[dict[str, Any]], results: list[dict[str, Any]]) -> str:
    golds: list[str] = []
    preds: list[str] = []
    state_match = 0
    state_total = 0
    for res in results:
        for d in res["decisions"]:
            golds.append(d["gold_action"])
            preds.append(d["action"])
            if d.get("gold_state") is not None:
                state_total += 1
                if d["state_before"] == d["gold_state"]:
                    state_match += 1
    m = classification_metrics(golds, preds, labels=ACTIONS)
    ist = interrupt_stats(golds, preds)
    lines: list[str] = []
    lines.append("# Demo 回放报告（规则基线 " + results[0]["policy"] + "）")
    lines.append("")
    lines.append("> 数据：合成冒烟数据（synthetic-seed），仅验证管线，不能用于任何结论。")
    lines.append("")
    lines.append("## 概览")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| episode 数 | %d |" % len(episodes))
    lines.append("| 决策点数 | %d |" % m["n"])
    lines.append("| 准确率 | %s |" % _fmt_pct(m["accuracy"]))
    lines.append("| macro-F1（有支持类） | %.3f |" % m["macro_f1"])
    lines.append("| 状态一致率 | %d/%d（%s） |" % (state_match, state_total, _fmt_pct(state_match / state_total if state_total else 0.0)))
    lines.append("| 误打断率（FP/总决策） | %s（FP=%d） |" % (_fmt_pct(ist["false_interrupt_rate"]), ist["false_interrupts"]))
    lines.append("| 打断 precision / recall | %.3f / %.3f |" % (ist["interrupt_precision"], ist["interrupt_recall"]))
    lines.append("")
    lines.append("## 各类别指标")
    lines.append("")
    lines.append("| 类别 | precision | recall | F1 | support |")
    lines.append("|---|---|---|---|---|")
    for lab in ACTIONS:
        pc = m["per_class"][lab]
        lines.append("| %s | %.3f | %.3f | %.3f | %d |" % (lab, pc["precision"], pc["recall"], pc["f1"], pc["support"]))
    lines.append("")
    lines.append("## 混淆矩阵（行=金标，列=预测）")
    lines.append("")
    lines.append("| 金标 vs 预测 | " + " | ".join(ACTIONS) + " |")
    lines.append("|---|" + "---|" * len(ACTIONS))
    for g in ACTIONS:
        row = m["confusion"][g]
        lines.append("| " + g + " | " + " | ".join(str(row[p]) for p in ACTIONS) + " |")
    lines.append("")
    lines.append("## 可复现性")
    lines.append("")
    lines.append("| episode | log_hash |")
    lines.append("|---|---|")
    for res in results:
        lines.append("| " + res["episode_id"] + " | " + res["log_hash"] + " |")
    lines.append("")
    lines.append("## 假设判定")
    lines.append("")
    lines.append("- H1（事件 IR 可定义、字段校验）：校验通过。")
    lines.append("- H2（时机决策优于规则基线）：Demo 数据为合成冒烟数据，尚不能判定；待公开数据集与时机头。")
    lines.append("- H3（可审计、可复现）：每次决策含事件时间、置信度、动作、延迟预算、IR 版本；log_hash 可复算。")
    lines.append("")
    return chr(10).join(lines)


def cmd_replay(args: argparse.Namespace) -> int:
    try:
        episodes = load_jsonl(args.ir)
    except IRError as exc:
        print("校验失败: " + str(exc), file=sys.stderr)
        return 1
    policy = RulePolicy()
    results = replay_all(episodes, policy)
    out_log = args.out_log or "reports/replay_log.jsonl"
    out_report = args.report or "reports/demo_report.md"
    _write_jsonl(out_log, results)
    report = build_report(episodes, results)
    rp = Path(out_report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(report, encoding="utf-8")
    print("已写出回放日志: " + out_log)
    print("已写出报告: " + out_report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m replay.cli", description="事件 IR 回放与评测 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_val = sub.add_parser("validate", help="校验事件 IR JSONL")
    p_val.add_argument("--ir", required=True)
    p_val.set_defaults(func=cmd_validate)
    p_rep = sub.add_parser("replay", help="回放并生成指标报告")
    p_rep.add_argument("--ir", required=True)
    p_rep.add_argument("--out-log", default=None)
    p_rep.add_argument("--report", default=None)
    p_rep.set_defaults(func=cmd_replay)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
