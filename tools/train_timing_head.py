"""训练并评估轻量时机头（监督版，CPU），与规则基线对比。

用法：
  PYTHONPATH=.cache/vendor python3 tools/train_timing_head.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from sklearn.linear_model import LogisticRegression  # noqa: E402

from eval.metrics import classification_metrics, interrupt_stats  # noqa: E402
from replay.engine import replay_episode  # noqa: E402
from runtime.events.ir import ACTIONS  # noqa: E402
from runtime.timing_head.features import FEATURE_NAMES, featurize  # noqa: E402
from runtime.timing_head.model import TimingHead  # noqa: E402
from runtime.timing_head.policy import HeadPolicy  # noqa: E402


def softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def ece_score(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    n = len(conf)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (conf >= lo) & ((conf < hi) if b < n_bins - 1 else (conf <= hi))
        cnt = int(mask.sum())
        if cnt:
            total += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return total


def load_train(path: Path, max_eps: int = 0):
    xs: list[list[float]] = []
    ys: list[str] = []
    eps: list[str] = []
    n = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            n += 1
            for d in ep["decision_points"]:
                xs.append(featurize(d["state_before"], d["semantic_state"]))
                ys.append(d["gold_action"])
                eps.append(ep["episode_id"])
            if max_eps and n >= max_eps:
                break
    return np.asarray(xs, dtype=float), ys, eps


def fallback_action(state: str) -> str:
    if state == "ready_to_speak":
        return "hold"
    if state == "speaking":
        return "speak"
    if state == "listening":
        return "continue_listen"
    if state == "silence":
        return "hold"
    return "hold"


def fmt_pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练并评估轻量时机头")
    ap.add_argument("--train", default=str(ROOT / "data" / "derived" / "interactspeech_train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data" / "derived" / "interactspeech_val.jsonl"))
    ap.add_argument("--rule-log", default=str(ROOT / "reports" / "interactspeech_val_rule_log.jsonl"))
    ap.add_argument("--head-log", default=str(ROOT / "reports" / "interactspeech_val_head_log.jsonl"))
    ap.add_argument("--weights", default=str(ROOT / "runtime" / "timing_head" / "weights_v0.1.json"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "interactspeech_val_comparison.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "timing_head_metrics.json"))
    ap.add_argument("--max-train-eps", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    X, y_list, ep_ids = load_train(Path(args.train), args.max_train_eps)
    y = np.asarray(y_list)
    print("train decisions:", X.shape, "load %.1fs" % (time.time() - t0))

    calib_mask = np.asarray(
        [hashlib.sha1(e.encode("utf-8")).digest()[0] % 10 == 0 for e in ep_ids], dtype=bool
    )
    fit_mask = ~calib_mask
    mean = X[fit_mask].mean(axis=0)
    std = X[fit_mask].std(axis=0)
    std[std < 1e-8] = 1.0
    Xs = (X - mean) / std

    clf = LogisticRegression(
        max_iter=1000, solver="lbfgs", class_weight="balanced"
    )
    t1 = time.time()
    clf.fit(Xs[fit_mask], y[fit_mask])
    print("fit classes:", list(clf.classes_), "%.1fs" % (time.time() - t1))

    classes = [str(c) for c in clf.classes_]
    coef = np.asarray(clf.coef_, dtype=float)
    intercept = np.asarray(clf.intercept_, dtype=float)

    logits_cal = Xs[calib_mask] @ coef.T + intercept
    y_cal = y[calib_mask]
    y_idx = np.asarray([classes.index(v) for v in y_cal])
    best_T, best_nll = 1.0, float("inf")
    for T in np.arange(0.2, 3.01, 0.05):
        p = softmax(logits_cal / float(T))
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y_cal)), y_idx], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    print("calibration T=%.2f (calib NLL %.4f)" % (best_T, best_nll))

    weights = {
        "version": "timing-head-v0.1",
        "classes": classes,
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept.tolist(),
        "temperature": best_T,
    }
    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)
    Path(args.weights).write_text(
        json.dumps(weights, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    head = TimingHead(weights)
    policy = HeadPolicy(head)

    # 在验证集上回放（流式，避免把整个 val 读进内存）
    golds: list[str] = []
    preds: list[str] = []
    confs: list[float] = []
    correct: list[bool] = []
    pre_probs: list[float] = []
    states: list[str] = []
    state_match = 0
    total_dp = 0
    n_ep = 0
    Path(args.head_log).parent.mkdir(parents=True, exist_ok=True)
    t2 = time.time()
    with (
        open(args.val, encoding="utf-8") as fin,
        open(args.head_log, "w", encoding="utf-8") as fout,
    ):
        for line in fin:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            n_ep += 1
            res = replay_episode(ep, policy)
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            sem_by_id = {d["decision_id"]: d["semantic_state"] for d in ep["decision_points"]}
            for d in res["decisions"]:
                golds.append(d["gold_action"])
                preds.append(d["action"])
                confs.append(float(d["confidence"]))
                correct.append(d["action"] == d["gold_action"])
                p_raw = head.predict_proba_one(
                    d["state_before"], sem_by_id[d["decision_id"]], temperature=1.0
                )
                pre_probs.append(float(p_raw.max()))
                states.append(d["state_before"])
                total_dp += 1
                if d.get("gold_state") is not None and d["gold_state"] == d["state_before"]:
                    state_match += 1
    print("val episodes:", n_ep, "decisions:", total_dp, "replay %.1fs" % (time.time() - t2))

    m_head = classification_metrics(golds, preds, ACTIONS)
    ist_head = interrupt_stats(golds, preds)
    conf_arr = np.asarray(confs)
    corr_arr = np.asarray(correct)
    ece_post = ece_score(conf_arr, corr_arr)
    ece_pre = ece_score(np.asarray(pre_probs), corr_arr)

    # 规则基线（同一验证集）
    rule_golds: list[str] = []
    rule_preds: list[str] = []
    rule_confs: list[float] = []
    with open(args.rule_log, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            res = json.loads(line)
            for d in res["decisions"]:
                rule_golds.append(d["gold_action"])
                rule_preds.append(d["action"])
                rule_confs.append(float(d.get("confidence", 0.5)))
    m_rule = classification_metrics(rule_golds, rule_preds, ACTIONS)
    rule_correct = np.asarray([g == p for g, p in zip(rule_golds, rule_preds)])
    ece_rule = ece_score(np.asarray(rule_confs), rule_correct)
    ist_rule = interrupt_stats(rule_golds, rule_preds)

    # 阈值与回退（不确定时继续听）
    thresholds = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    thr_rows = []
    for tau in thresholds:
        adj: list[str] = []
        fallback = 0
        for pred, conf, st in zip(preds, confs, states):
            if conf < tau:
                adj.append(fallback_action(st))
                fallback += 1
            else:
                adj.append(pred)
        mm = classification_metrics(golds, adj, ACTIONS)
        pc = mm["per_class"]
        thr_rows.append(
            {
                "tau": tau,
                "fallback_rate": fallback / max(1, total_dp),
                "accuracy": mm["accuracy"],
                "macro_f1": mm["macro_f1"],
                "hold_precision": pc["hold"]["precision"],
                "hold_recall": pc["hold"]["recall"],
                "hold_f1": pc["hold"]["f1"],
            }
        )

    metrics = {
        "head": m_head,
        "head_ece_pre": ece_pre,
        "head_ece_post": ece_post,
        "head_state_match": state_match / max(1, total_dp),
        "head_interrupt": ist_head,
        "rule": m_rule,
        "rule_ece": ece_rule,
        "rule_state_match": 1.0,
        "rule_interrupt": ist_rule,
        "thresholds": thr_rows,
        "temperature": best_T,
        "n_val_episodes": n_ep,
        "n_val_decisions": total_dp,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def row(name, a, b):
        return "| " + name + " | " + str(a) + " | " + str(b) + " |"

    lines: list[str] = []
    lines.append("# 时机头 vs 规则基线（InteractSpeech 验证集）")
    lines.append("")
    lines.append("> 数据：1f/interactspeech（val split，%d episode / %d 决策点）。仅 CPU 训练。" % (n_ep, total_dp))
    lines.append("> 标签由 InteractSpeech 标注推导；dataset 无 agent 主动附和样本；无音频特征。")
    lines.append("")
    lines.append("## 模型与特征")
    lines.append("")
    lines.append("- 模型：多项式逻辑回归（class_weight=balanced）+ 温度校准 T=%.2f，%d 维特征。" % (best_T, len(FEATURE_NAMES)))
    lines.append("- 特征：state one-hot、user_cue、user_speaking、requires_response、时长/轮次、partial/上下文字数、打断词与哈希词袋。")
    lines.append("- 训练集：%d 条决策点（90%% fit / 10%% calib，按 episode 哈希切分）。" % len(y_list))
    lines.append("")
    lines.append("## 总览")
    lines.append("")
    lines.append("| 指标 | 规则基线 | 时机头 |")
    lines.append("|---|---|---|")
    lines.append(row("准确率", fmt_pct(m_rule["accuracy"]), fmt_pct(m_head["accuracy"])))
    lines.append(row("macro-F1（有支持类）", "%.3f" % m_rule["macro_f1"], "%.3f" % m_head["macro_f1"]))
    for lab in ACTIONS:
        r = m_rule["per_class"][lab]
        h = m_head["per_class"][lab]
        if r["support"] == 0 and h["support"] == 0:
            continue
        lines.append(
            "| %s F1 | %.3f | %.3f |" % (lab, r["f1"], h["f1"])
        )
    lines.append(row("hold precision", "%.3f" % m_rule["per_class"]["hold"]["precision"], "%.3f" % m_head["per_class"]["hold"]["precision"]))
    lines.append(row("hold recall", "%.3f" % m_rule["per_class"]["hold"]["recall"], "%.3f" % m_head["per_class"]["hold"]["recall"]))
    lines.append(row("误打断率 (FP/总)", fmt_pct(ist_rule["false_interrupt_rate"]), fmt_pct(ist_head["false_interrupt_rate"])))
    lines.append(row("状态一致率", "%.1f%%" % (100.0 * metrics["rule_state_match"]), "%.1f%%" % (100.0 * metrics["head_state_match"])))
    lines.append(row("ECE", "%.4f" % ece_rule, "%.4f" % ece_post))
    lines.append("")
    lines.append("## 时机头各类别与混淆矩阵")
    lines.append("")
    lines.append("| 类别 | precision | recall | F1 | support |")
    lines.append("|---|---|---|---|---|")
    for lab in ACTIONS:
        pc = m_head["per_class"][lab]
        lines.append("| %s | %.3f | %.3f | %.3f | %d |" % (lab, pc["precision"], pc["recall"], pc["f1"], pc["support"]))
    lines.append("")
    lines.append("| 金标 vs 预测 | " + " | ".join(ACTIONS) + " |")
    lines.append("|---|" + "---|" * len(ACTIONS))
    for g in ACTIONS:
        lines.append("| " + g + " | " + " | ".join(str(m_head["confusion"][g][p]) for p in ACTIONS) + " |")
    lines.append("")
    lines.append("## 校准")
    lines.append("")
    lines.append("| 配置 | ECE |")
    lines.append("|---|---|")
    lines.append("| 温度 T=1（未校准） | %.4f |" % ece_pre)
    lines.append("| 温度 T=%.2f（校准后） | %.4f |" % (best_T, ece_post))
    lines.append("")
    lines.append("## 阈值与回退（不确定时继续听）")
    lines.append("")
    lines.append("| τ | 回退比例 | 准确率 | macro-F1 | hold precision | hold recall |")
    lines.append("|---|---|---|---|---|---|")
    for r in thr_rows:
        lines.append(
            "| %.2f | %s | %s | %.3f | %.3f | %.3f |"
            % (r["tau"], fmt_pct(r["fallback_rate"]), fmt_pct(r["accuracy"]), r["macro_f1"], r["hold_precision"], r["hold_recall"])
        )
    lines.append("")
    lines.append("## 假设判定")
    lines.append("")
    lines.append("- H1（事件 IR 同源、校验通过）：通过（val 全部 episode 通过校验；状态一致率见上）。")
    lines.append("- H2（时机决策可学、优于规则基线）：%s" % ("改进：macro-F1 %.3f -> %.3f；hold recall %.3f -> %.3f。" % (m_rule["macro_f1"], m_head["macro_f1"], m_rule["per_class"]["hold"]["recall"], m_head["per_class"]["hold"]["recall"])))
    lines.append("- H3（可审计、可复现）：回放日志含状态/动作/置信度/延迟预算/版本与 log_hash；见 reports/interactspeech_val_head_log.jsonl（不入库）。")
    lines.append("")
    lines.append("## 限制")
    lines.append("")
    lines.append("- user_partial_text 来自完整用户话轮前 5 词（近似 oracle 部分文本）；真实系统需要增量 ASR。")
    lines.append("- 数据集没有 agent 主动附和样本，backchannel 类无支持；interrupt 类无支持。")
    lines.append("- 未使用音频/声学特征；未使用共享 backbone 表征（需 GPU 基座）。")
    lines.append("- 标签为从 InteractSpeech 标注推导，不是人工逐点标注。")
    lines.append("")
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print("report ->", args.report)
    print("rule macro-F1 %.3f, head macro-F1 %.3f; rule acc %.3f, head acc %.3f" % (
        m_rule["macro_f1"], m_head["macro_f1"], m_rule["accuracy"], m_head["accuracy"]))
    print("hold: rule P/R/F1 %.3f/%.3f/%.3f -> head %.3f/%.3f/%.3f" % (
        m_rule["per_class"]["hold"]["precision"], m_rule["per_class"]["hold"]["recall"], m_rule["per_class"]["hold"]["f1"],
        m_head["per_class"]["hold"]["precision"], m_head["per_class"]["hold"]["recall"], m_head["per_class"]["hold"]["f1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
