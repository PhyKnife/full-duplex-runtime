"""P4 前置校验（CPU）：事件窗口覆盖 + GRPO 组内奖励方差 + 指标/标签统计。

用法：
  PYTHONPATH=.cache/vendor python3 tools/p4_precheck.py \
      --ir data/derived/interactspeech_train.jsonl \
      --weights runtime/timing_head/weights_v0.1.json \
      --group-size 8 --report reports/p4_precheck_report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.events.ir import ACTIONS  # noqa: E402
from runtime.timing_head.features import featurize  # noqa: E402

INT = ACTIONS.index("interrupt")
HOLD = ACTIONS.index("hold")
SPEAK = ACTIONS.index("speak")


def reward_fn(pred: np.ndarray, gold: np.ndarray, state_id: np.ndarray, state_names: list[str]) -> np.ndarray:
    """FCDR 风格显式时间边沿奖励（初版候选，可在 P4 调整）。"""
    r = np.where(pred == gold, 1.0, -1.0)
    # 安全红线：误打断额外扣分
    r = r - 1.0 * ((pred == INT) & (gold != INT))
    # 抢话/不该说却开口
    bidx = np.asarray([name == "ready_to_speak" for name in state_names])[state_id]
    sidx = np.asarray([name == "speaking" for name in state_names])[state_id]
    r = r - 0.5 * (bidx & (gold == HOLD) & (pred == SPEAK))
    r = r - 0.5 * (sidx & (gold == HOLD) & (pred == SPEAK))
    # 过度让出/漏接话
    r = r - 0.5 * ((gold == SPEAK) & (pred == HOLD))
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P4 前置校验")
    ap.add_argument("--ir", default=str(ROOT / "data" / "derived" / "interactspeech_train.jsonl"))
    ap.add_argument("--weights", default=str(ROOT / "runtime" / "timing_head" / "weights_v0.1.json"))
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample-temps", default="1,2,4,8")
    ap.add_argument("--report", default=str(ROOT / "reports" / "p4_precheck_report.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p4_precheck_metrics.json"))
    args = ap.parse_args(argv)

    W = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    classes = [str(c) for c in W["classes"]]
    mean = np.asarray(W["mean"], dtype=np.float32)
    std = np.asarray(W["std"], dtype=np.float32)
    coef = np.asarray(W["coef"], dtype=np.float32)
    intercept = np.asarray(W["intercept"], dtype=np.float32)
    temperature = float(W.get("temperature", 1.0))

    X: list[list[float]] = []
    y: list[str] = []
    st: list[str] = []
    windows_ok = 0
    n = 0
    for line in open(args.ir, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        ep = json.loads(line)
        events = ep["events"]
        for dp in ep["decision_points"]:
            n += 1
            X.append(featurize(dp["state_before"], dp["semantic_state"]))
            y.append(dp["gold_action"])
            st.append(dp["state_before"])
            ws, we = int(dp["window_start_ms"]), int(dp["window_end_ms"])
            if any(int(ev["t_start_ms"]) <= we and int(ev["t_end_ms"]) >= ws for ev in events):
                windows_ok += 1
            if args.limit and n >= args.limit:
                break
        if args.limit and n >= args.limit:
            break
    Xa = np.asarray(X, dtype=np.float32)
    y_idx = np.asarray([ACTIONS.index(v) for v in y])
    state_names = sorted(set(st))
    state_map = {name: i for i, name in enumerate(state_names)}
    state_id = np.asarray([state_map[s] for s in st])

    Xs = (Xa - mean) / std
    logits = Xs @ coef.T + intercept
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs = probs / probs.sum(axis=1, keepdims=True)
    P = np.zeros((len(y), len(ACTIONS)), dtype=np.float64)
    for ci, c in enumerate(classes):
        P[:, ACTIONS.index(c)] = probs[:, ci]
    P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)

    rng = np.random.default_rng(args.seed)
    G = args.group_size
    n_dec = len(y)
    reward_mean = np.zeros(n_dec)
    reward_var = np.zeros(n_dec)
    distinct = np.zeros(n_dec, dtype=np.int32)
    chunk = 20000
    for s in range(0, n_dec, chunk):
        e = min(n_dec, s + chunk)
        Pc = P[s:e]
        cdf = np.cumsum(Pc, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((e - s, G))
        draws = (u[:, :, None] > cdf[:, None, :]).sum(axis=2)
        draws = np.clip(draws, 0, len(ACTIONS) - 1)
        gold = np.broadcast_to(y_idx[s:e, None], draws.shape)
        sid = np.broadcast_to(state_id[s:e, None], draws.shape)
        r = reward_fn(draws, gold, sid, state_names)
        reward_mean[s:e] = r.mean(axis=1)
        reward_var[s:e] = r.var(axis=1)
        distinct[s:e] = (np.sort(draws, axis=1)[:, 1:] != np.sort(draws, axis=1)[:, :-1]).sum(axis=1)

    nz = reward_var > 1e-9
    by_state = {}
    for name in state_names:
        mask = state_id == state_map[name]
        by_state[name] = {
            "n": int(mask.sum()),
            "nonzero_var_rate": float(nz[mask].mean()) if mask.any() else 0.0,
            "reward_mean": float(reward_mean[mask].mean()) if mask.any() else 0.0,
            "var_mean": float(reward_var[mask].mean()) if mask.any() else 0.0,
        }

    # 均匀策略参考（探索上限）
    u_draws = rng.integers(0, len(ACTIONS), size=(min(n_dec, 20000), G))
    sub = np.arange(min(n_dec, 20000))
    gold_u = np.broadcast_to(y_idx[sub, None], u_draws.shape)
    sid_u = np.broadcast_to(state_id[sub, None], u_draws.shape)
    ru = reward_fn(u_draws, gold_u, sid_u, state_names)
    unif_var = ru.var(axis=1)
    unif_mean = ru.mean(axis=1)

    # 采样温度扫描（检验探索能否带来组内方差）
    def sample_by_temp(scale: float) -> dict:
        zz = logits / (temperature * scale)
        zz = zz - zz.max(axis=1, keepdims=True)
        pp = np.exp(zz)
        pp = pp / pp.sum(axis=1, keepdims=True)
        QQ = np.zeros((n_dec, len(ACTIONS)), dtype=np.float64)
        for ci, c in enumerate(classes):
            QQ[:, ACTIONS.index(c)] = pp[:, ci]
        QQ = QQ / np.clip(QQ.sum(axis=1, keepdims=True), 1e-12, None)
        rr = np.random.default_rng(args.seed + int(scale * 100))
        var_out = np.zeros(n_dec)
        for s in range(0, n_dec, chunk):
            e = min(n_dec, s + chunk)
            cdf = np.cumsum(QQ[s:e], axis=1)
            cdf[:, -1] = 1.0
            u = rr.random((e - s, G))
            draws = (u[:, :, None] > cdf[:, None, :]).sum(axis=2)
            draws = np.clip(draws, 0, len(ACTIONS) - 1)
            gold = np.broadcast_to(y_idx[s:e, None], draws.shape)
            sid = np.broadcast_to(state_id[s:e, None], draws.shape)
            r = reward_fn(draws, gold, sid, state_names)
            var_out[s:e] = r.var(axis=1)
        return {"scale": scale, "nonzero_var_rate": float((var_out > 1e-9).mean()), "var_mean": float(var_out.mean())}

    temp_sweep = [sample_by_temp(float(x)) for x in args.sample_temps.split(",") if x.strip()]

    label_counts = Counter(y)
    state_counts = Counter(st)
    metrics = {
        "n_decisions": int(n_dec),
        "n_episodes_seen": None,
        "window_coverage_rate": windows_ok / max(1, n),
        "label_counts": dict(label_counts),
        "state_counts": dict(state_counts),
        "group_size": G,
        "head_reward_mean": float(reward_mean.mean()),
        "head_reward_var_mean": float(reward_var.mean()),
        "head_reward_var_p50": float(np.percentile(reward_var, 50)),
        "head_reward_var_p90": float(np.percentile(reward_var, 90)),
        "head_nonzero_var_rate": float(nz.mean()),
        "head_distinct_actions_mean": float(distinct.mean()),
        "head_by_state": by_state,
        "uniform_reward_mean": float(unif_mean.mean()),
        "uniform_nonzero_var_rate": float((unif_var > 1e-9).mean()),
        "uniform_var_mean": float(unif_var.mean()),
        "hold_support": int(label_counts.get("hold", 0)),
        "nonzero_var_hold": int((nz & (y_idx == HOLD)).sum()),
        "temp_sweep": temp_sweep,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    lines.append("# P4 前置校验（事件窗口覆盖 + 组内奖励方差）")
    lines.append("")
    lines.append("- 数据：%s；决策点 %d；组大小 G=%d；seed=%d；策略=特征时机头 %s。" % (Path(args.ir).name, n_dec, G, args.seed, Path(args.weights).name))
    lines.append("- 奖励（FCDR 风格显式边沿，初版候选）：匹配 +1/不匹配 -1；误打断额外 -1；不该说却开口 -0.5；过度让出/漏接话 -0.5。")
    lines.append("")
    lines.append("## 窗口覆盖与标签支持")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 决策点数 | %d |" % n_dec)
    lines.append("| 事件窗口覆盖（窗口内有事件） | %.1f%% |" % (100.0 * metrics["window_coverage_rate"]))
    lines.append("| 标签分布 | " + ", ".join("%s=%d" % (k, v) for k, v in sorted(label_counts.items())) + " |")
    lines.append("| 状态分布 | " + ", ".join("%s=%d" % (k, v) for k, v in sorted(state_counts.items())) + " |")
    lines.append("")
    lines.append("## 组内奖励方差（策略采样 G=%d）" % G)
    lines.append("")
    lines.append("| 指标 | 特征时机头 | 均匀策略参考 |")
    lines.append("|---|---|---|")
    lines.append("| 平均奖励 | %.3f | %.3f |" % (metrics["head_reward_mean"], metrics["uniform_reward_mean"]))
    lines.append("| 组内方差均值 | %.3f | %.3f |" % (metrics["head_reward_var_mean"], metrics["uniform_var_mean"]))
    lines.append("| 非零方差窗口占比 | %.1f%% | %.1f%% |" % (100.0 * metrics["head_nonzero_var_rate"], 100.0 * metrics["uniform_nonzero_var_rate"]))
    lines.append("| 采样中不同动作数均值 | %.2f | - |" % metrics["head_distinct_actions_mean"])
    lines.append("")
    lines.append("### 按状态")
    lines.append("")
    lines.append("| 状态 | n | 非零方差占比 | 平均奖励 | 平均方差 |")
    lines.append("|---|---|---|---|---|")
    for name in state_names:
        row = by_state[name]
        lines.append("| %s | %d | %.1f%% | %.3f | %.3f |" % (name, row["n"], 100.0 * row["nonzero_var_rate"], row["reward_mean"], row["var_mean"]))
    lines.append("")
    lines.append("## 门禁判定（前置）")
    lines.append("")
    cov_ok = metrics["window_coverage_rate"] >= 0.95
    var_ok = metrics["head_nonzero_var_rate"] >= 0.20
    lines.append("- 事件窗口存在且与 IR 同源：捕获窗口覆盖率 %.1f%% → %s" % (100.0 * metrics["window_coverage_rate"], "通过" if cov_ok else "未通过"))
    lines.append("- 组内优势有比较对象（非零奖励方差占比 ≥ 20%%）：策略 %.1f%%，均匀策略 %.1f%% → %s" % (
        100.0 * metrics["head_nonzero_var_rate"], 100.0 * metrics["uniform_nonzero_var_rate"], "通过" if var_ok else "未通过"))
    lines.append("- 若特征头过于自信导致方差不足，P4 需要探索（温度/top-k）或从更不确定的初始策略开始；均匀策略参考说明奖励本身有方差。")
    lines.append("")
    lines.append("### 采样温度扫描（对 logits 除以 T×scale）")
    lines.append("")
    lines.append("| scale | 非零方差占比 | 方差均值 |")
    lines.append("|---|---|---|")
    for row in temp_sweep:
        lines.append("| %.1f | %.1f%% | %.3f |" % (row["scale"], 100.0 * row["nonzero_var_rate"], row["var_mean"]))
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print("report ->", args.report)
    print(json.dumps({k: metrics[k] for k in ["n_decisions", "window_coverage_rate", "head_reward_mean", "head_nonzero_var_rate", "uniform_nonzero_var_rate", "head_reward_var_mean", "nonzero_var_hold"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
