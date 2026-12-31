"""P6 审计链抽检：随机 episode 回放两次，校验字段完整、log_hash 可复算、重放确定性。

每个时机决策必须可审计：事件（时间/状态）、置信度、动作、延迟预算、版本号（IR + policy），
并且 log_hash 可复算、两次重放逐字节一致（H3）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from replay.engine import canonical_hash, replay_episode  # noqa: E402
from runtime.events.ir import (  # noqa: E402
    ACTIONS,
    IR_VERSION,
    REQUIRED_LATENCY_KEYS,
    STATES,
    validate_episode,
)
from runtime.fsm.rule_fsm import RulePolicy  # noqa: E402
from runtime.timing_head.model import TimingHead  # noqa: E402
from runtime.timing_head.policy import HeadPolicy  # noqa: E402

REQUIRED_DECISION_FIELDS = (
    "decision_id", "t_ms", "state_before", "action", "confidence",
    "gold_action", "latency_budget", "ir_version", "policy",
)


def sample_episode_ids(episode_ids: list[str], n: int, seed: int = 0) -> list[str]:
    """确定性抽样：按 episode_id 排序后 seed 随机取 n 个，返回按 id 排序。"""
    ids = sorted(set(str(x) for x in episode_ids))
    if n <= 0 or n >= len(ids):
        return ids
    chosen = random.Random(seed).sample(ids, n)
    return sorted(chosen)


def load_sampled_episodes(ir_path: str | Path, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """两遍流式读取：先取 id，再只解析抽中的 episode（避免把全量 val 放进内存）。"""
    entries: list[tuple[str, str]] = []
    with open(ir_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                eid = str(json.loads(line).get("episode_id", ""))
            except Exception:
                continue
            entries.append((eid, line))
    chosen = set(sample_episode_ids([e for e, _ in entries], n, seed))
    episodes = [json.loads(line) for eid, line in entries if eid in chosen]
    episodes.sort(key=lambda ep: ep["episode_id"])
    return episodes


def decision_field_errors(dec: dict[str, Any]) -> list[str]:
    """检查单个决策的审计字段完整性/合法性。"""
    errs: list[str] = []
    for k in REQUIRED_DECISION_FIELDS:
        if k not in dec:
            errs.append("缺字段 " + k)
    if "action" in dec and dec["action"] not in ACTIONS:
        errs.append("action 非法: %r" % (dec["action"],))
    if "state_before" in dec and dec["state_before"] not in STATES:
        errs.append("state_before 非法: %r" % (dec["state_before"],))
    if "confidence" in dec:
        c = dec["confidence"]
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not (0.0 <= float(c) <= 1.0):
            errs.append("confidence 非法: %r" % (c,))
    if "ir_version" in dec and dec["ir_version"] != IR_VERSION:
        errs.append("ir_version 非法: %r" % (dec["ir_version"],))
    if "t_ms" in dec and (isinstance(dec["t_ms"], bool) or not isinstance(dec["t_ms"], int) or dec["t_ms"] < 0):
        errs.append("t_ms 非法: %r" % (dec["t_ms"],))
    lat = dec.get("latency_budget")
    if "latency_budget" in dec:
        if not isinstance(lat, dict):
            errs.append("latency_budget 非对象")
        else:
            for k in REQUIRED_LATENCY_KEYS:
                v = lat.get(k)
                if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                    errs.append("latency_budget." + k + " 非法: %r" % (v,))
    return errs


def verify_log_hash(result: dict[str, Any]) -> bool:
    """log_hash 是否等于对（去掉 log_hash 的）结果重算的 canonical hash。"""
    body = {k: v for k, v in result.items() if k != "log_hash"}
    return hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest() == result.get("log_hash")


def audit_episode(ep: dict[str, Any], policy: Any) -> dict[str, Any]:
    """单 episode 审计：IR 有效、两次重放 hash 一致、log_hash 可复算、字段与覆盖完整。"""
    ir_errors = validate_episode(ep)
    res1 = replay_episode(ep, policy)
    res2 = replay_episode(ep, policy)
    dp_by_id = {dp["decision_id"]: dp for dp in ep["decision_points"]}
    field_errors: list[str] = []
    last_t = -1
    for d in res1["decisions"]:
        for e in decision_field_errors(d):
            field_errors.append("%s: %s" % (d.get("decision_id"), e))
        dp = dp_by_id.get(d["decision_id"])
        if dp is None:
            field_errors.append("%s: decision_id 不在 IR 中" % d.get("decision_id"))
        elif d.get("gold_action") != dp.get("gold_action"):
            field_errors.append("%s: gold_action 与 IR 不一致" % d.get("decision_id"))
        if not isinstance(d.get("t_ms"), int) or d["t_ms"] < last_t:
            field_errors.append("%s: t_ms 非递增" % d.get("decision_id"))
        else:
            last_t = d["t_ms"]
    sorted_ids = [dp["decision_id"] for dp in sorted(
        ep["decision_points"], key=lambda x: (x["t_ms"], x["decision_id"]))]
    got_ids = [d.get("decision_id") for d in res1["decisions"]]
    if got_ids != sorted_ids:
        field_errors.append("决策覆盖/顺序与 IR 不一致")
    return {
        "episode_id": ep["episode_id"],
        "n_decisions": len(res1["decisions"]),
        "valid_ir": not ir_errors,
        "ir_errors": ir_errors[:5],
        "deterministic": res1["log_hash"] == res2["log_hash"],
        "hash_self_consistent": verify_log_hash(res1),
        "n_field_errors": len(field_errors),
        "field_errors": field_errors[:5],
        "log_hash": res1["log_hash"],
        "policy": res1.get("policy"),
        "actions": [d.get("action") for d in res1["decisions"]],
        "n_actions": {a: sum(1 for d in res1["decisions"] if d.get("action") == a) for a in ACTIONS},
    }


def build_policies(weights_dir: str | Path) -> list[dict[str, Any]]:
    """待审计策略：规则基线、SFT 特征头（默认）、GRPO 头（若权重存在，不启用但审计）。"""
    wd = Path(weights_dir)
    out: list[dict[str, Any]] = [
        {"kind": "rule", "policy": RulePolicy(), "weights": None, "weights_sha256": None}
    ]
    for kind, name in (("sft_head", "weights_v0.1.json"), ("grpo_head", "weights_grpo_v0.1.json")):
        wp = wd / name
        if not wp.exists():
            continue
        head = TimingHead.load(wp)
        out.append({
            "kind": kind,
            "policy": HeadPolicy(head),
            "weights": str(wp),
            "weights_sha256": hashlib.sha256(wp.read_bytes()).hexdigest(),
        })
    return out


def run_audit(
    ir_path: str | Path,
    weights_dir: str | Path,
    n_episodes: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    episodes = load_sampled_episodes(ir_path, n_episodes, seed)
    policies = build_policies(weights_dir)
    results: list[dict[str, Any]] = []
    sample_log: list[dict[str, Any]] = []
    for item in policies:
        rows = []
        for ep in episodes:
            row = audit_episode(ep, item["policy"])
            rows.append(row)
            sample_log.append({
                "policy_kind": item["kind"],
                "policy": row["policy"],
                "episode_id": row["episode_id"],
                "log_hash": row["log_hash"],
                "n_decisions": row["n_decisions"],
            })
        ok = all(r["valid_ir"] and r["deterministic"] and r["hash_self_consistent"]
                 and r["n_field_errors"] == 0 for r in rows)
        results.append({
            "kind": item["kind"],
            "policy_name": rows[0]["policy"] if rows else None,
            "weights": item["weights"],
            "weights_sha256": item["weights_sha256"],
            "n_episodes": len(rows),
            "n_decisions": sum(r["n_decisions"] for r in rows),
            "all_pass": ok,
            "valid_ir_episodes": sum(1 for r in rows if r["valid_ir"]),
            "deterministic_episodes": sum(1 for r in rows if r["deterministic"]),
            "hash_consistent_episodes": sum(1 for r in rows if r["hash_self_consistent"]),
            "field_error_episodes": sum(1 for r in rows if r["n_field_errors"] > 0),
            "field_errors": [e for r in rows for e in r["field_errors"]][:10],
            "samples": [
                {"episode_id": r["episode_id"], "n_decisions": r["n_decisions"],
                 "log_hash": r["log_hash"]} for r in rows
            ],
        })
    return {
        "suite": "p6-audit-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ir_path": str(ir_path),
        "n_episodes": len(episodes),
        "seed": seed,
        "policies": results,
        "all_pass": all(r["all_pass"] for r in results) and len(results) > 0,
        "sample_log": sample_log,
    }


def write_report(metrics: dict[str, Any], report_path: str | Path) -> None:
    lines = ["# P6 审计链抽检（随机 episode 重放）", ""]
    lines.append("> 每条决策核对：事件时间/状态、置信度、动作、延迟预算、版本号；`log_hash` 可复算且两次重放一致（H3）。")
    lines.append("")
    lines.append("- 数据：`%s`；随机抽 %d 个 episode（seed=%d）；时间（UTC）：%s" % (
        metrics["ir_path"], metrics["n_episodes"], metrics["seed"], metrics["created_at"]))
    lines.append("")
    lines.append("| 策略 | episode | 决策点 | IR 有效 | 重放确定 | hash 可复算 | 字段错误 episode | 判定 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for p in metrics["policies"]:
        lines.append("| %s（%s） | %d | %d | %d/%d | %d/%d | %d/%d | %d | %s |" % (
            p["kind"], p["policy_name"], p["n_episodes"], p["n_decisions"],
            p["valid_ir_episodes"], p["n_episodes"],
            p["deterministic_episodes"], p["n_episodes"],
            p["hash_consistent_episodes"], p["n_episodes"],
            p["field_error_episodes"], "通过" if p["all_pass"] else "未通过"))
    lines.append("")
    lines.append("## 策略版本")
    lines.append("")
    lines.append("| 策略 | 权重文件 | 权重 sha256 |")
    lines.append("|---|---|---|")
    for p in metrics["policies"]:
        lines.append("| %s | %s | %s |" % (
            p["kind"], p["weights"] or "-",
            (p["weights_sha256"] or "-")[:16] + ("…" if p["weights_sha256"] else "")))
    lines.append("")
    default_rows = next((p["samples"] for p in metrics["policies"] if p["kind"] == "sft_head"),
                        metrics["policies"][0]["samples"] if metrics["policies"] else [])
    if default_rows:
        lines.append("## 抽样 episode 的 log_hash（默认 SFT 头）")
        lines.append("")
        lines.append("| episode_id | 决策点数 | log_hash |")
        lines.append("|---|---|---|")
        for r in default_rows:
            lines.append("| %s | %d | %s |" % (r["episode_id"], r["n_decisions"], r["log_hash"]))
        lines.append("")
    if metrics["policies"] and any(p["field_errors"] for p in metrics["policies"]):
        lines.append("## 发现的字段/覆盖问题（前 10 条）")
        lines.append("")
        for p in metrics["policies"]:
            if p["field_errors"]:
                for e in p["field_errors"]:
                    lines.append("- [%s] %s" % (p["kind"], e))
        lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append("- 审计链抽检：**%s**（%d 个 episode × %d 个策略；全部通过才为通过）。" % (
        "通过" if metrics["all_pass"] else "未通过", metrics["n_episodes"], len(metrics["policies"])))
    lines.append("- 说明：本脚本从 IR + 权重现场重放得到 log_hash，不依赖历史日志文件（历史 val 日志不入库）；同环境同版本下哈希可复算。")
    lines.append("- 局限：仅文本级回放审计，不含音频/实时链路（P7–P9）；未审计外部 API 调用（教师仅在离线层，不在决策链）。")
    lines.append("")
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P6 审计链抽检")
    ap.add_argument("--ir", default=str(ROOT / "data" / "derived" / "interactspeech_val.jsonl"))
    ap.add_argument("--weights-dir", default=str(ROOT / "runtime" / "timing_head"))
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default=str(ROOT / "reports" / "p6_audit_spotcheck.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p6_audit_metrics.json"))
    ap.add_argument("--sample-log", default=str(ROOT / "reports" / "p6_audit_sample_log.jsonl"))
    args = ap.parse_args(argv)
    if not Path(args.ir).exists():
        raise SystemExit("缺少 IR：%s（先 bash scripts/bootstrap.sh）" % args.ir)
    metrics = run_audit(args.ir, args.weights_dir, args.n_episodes, args.seed)
    sample_log = metrics.pop("sample_log")
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(args.sample_log, "w", encoding="utf-8") as fh:
        for row in sample_log:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_report(metrics, args.report)
    print("audit:", "PASS" if metrics["all_pass"] else "FAIL",
          "| episodes=%d policies=%d" % (metrics["n_episodes"], len(metrics["policies"])))
    for p in metrics["policies"]:
        print("  %-9s decisions=%-4d valid_ir=%d/%d deterministic=%d/%d hash_ok=%d/%d field_err_ep=%d" % (
            p["kind"], p["n_decisions"], p["valid_ir_episodes"], p["n_episodes"],
            p["deterministic_episodes"], p["n_episodes"],
            p["hash_consistent_episodes"], p["n_episodes"], p["field_error_episodes"]))
    print("report ->", args.report)
    print("metrics ->", args.metrics)
    return 0 if metrics["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
