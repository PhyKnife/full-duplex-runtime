"""Demo 回放 CLI：validate / replay / 生成报告。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eval.metrics import classification_metrics, interrupt_stats
from replay.engine import replay_all, replay_episode
from replay.render import render_episode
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
    src = episodes[0].get("source") or {}
    lines.append("# 回放报告（" + results[0]["policy"] + "）")
    lines.append("")
    lines.append("> 数据：%s；license：%s" % (src.get("dataset"), src.get("license")))
    if src.get("note"):
        lines.append("> 说明：%s" % src.get("note"))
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
    shown = results if len(results) <= 20 else results[:10]
    for res in shown:
        lines.append("| " + res["episode_id"] + " | " + res["log_hash"] + " |")
    if len(results) > len(shown):
        lines.append("")
        lines.append("> 共 %d 个 episode，仅展示前 %d 个 hash；完整日志见回放日志文件。" % (len(results), len(shown)))
    lines.append("")
    lines.append("## 假设判定")
    lines.append("")
    lines.append("- H1（事件 IR 可定义、字段校验）：校验通过。")
    lines.append("- H2（时机决策优于规则基线）：本报告为该策略的结果；与时机头对比见 reports/interactspeech_val_comparison.md。")
    lines.append("- H3（可审计、可复现）：每次决策含事件时间、状态、置信度、动作、延迟预算、IR 版本；log_hash 可复算。")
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


def cmd_show(args: argparse.Namespace) -> int:
    try:
        episodes = load_jsonl(args.ir)
    except IRError as exc:
        print("校验失败: " + str(exc), file=sys.stderr)
        return 1
    episode = episodes[0]
    if args.episode:
        matches = [e for e in episodes if e["episode_id"] == args.episode]
        if not matches:
            print("未找到 episode: " + args.episode, file=sys.stderr)
            return 1
        episode = matches[0]
    if args.policy == "head":
        if not args.weights:
            print("--policy head 需要 --weights", file=sys.stderr)
            return 1
        from runtime.timing_head.model import TimingHead
        from runtime.timing_head.policy import HeadPolicy

        policy: Any = HeadPolicy(TimingHead.load(args.weights))
    else:
        policy = RulePolicy()
    result = replay_episode(episode, policy)
    print(render_episode(episode, result), end="")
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
    p_show = sub.add_parser("show", help="渲染单个 episode 的时间线")
    p_show.add_argument("--ir", required=True)
    p_show.add_argument("--episode", default=None)
    p_show.add_argument("--policy", choices=["rule", "head"], default="rule")
    p_show.add_argument("--weights", default=None)
    p_show.set_defaults(func=cmd_show)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
