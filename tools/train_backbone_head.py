"""用共享 backbone 表征训练时机头，并与规则基线、特征时机头对比（CPU 上完成训练）。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sklearn.linear_model import LogisticRegression  # noqa: E402

from eval.metrics import classification_metrics, interrupt_stats  # noqa: E402
from replay.engine import replay_episode  # noqa: E402
from runtime.events.ir import ACTIONS  # noqa: E402
from runtime.fsm.rule_fsm import RulePolicy  # noqa: E402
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


def fallback_action(state: str) -> str:
    if state == "ready_to_speak":
        return "hold"
    if state == "speaking":
        return "speak"
    if state == "listening":
        return "continue_listen"
    return "hold"


def pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练共享表征时机头并与基线对比")
    ap.add_argument("--train-npz", default=str(ROOT / "data" / "derived" / "backbone_train_2000.npz"))
    ap.add_argument("--val-npz", default=str(ROOT / "data" / "derived" / "backbone_val_1000.npz"))
    ap.add_argument("--val-ir", default=str(ROOT / "data" / "derived" / "interactspeech_val.jsonl"))
    ap.add_argument("--feature-weights", default=str(ROOT / "runtime" / "timing_head" / "weights_v0.1.json"))
    ap.add_argument("--weights-out", default=str(ROOT / "runtime" / "timing_head" / "weights_backbone_v0.1.npz"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "backbone_head_report.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "backbone_head_metrics.json"))
    args = ap.parse_args(argv)

    tr = np.load(args.train_npz, allow_pickle=True)
    va = np.load(args.val_npz, allow_pickle=True)
    Xtr = np.concatenate([tr["features"].astype(np.float32), tr["timing"].astype(np.float32)], axis=1)
    ytr = tr["labels"].astype(str)
    gtr = tr["episode_ids"].astype(str)
    Xva = np.concatenate([va["features"].astype(np.float32), va["timing"].astype(np.float32)], axis=1)
    yva = va["labels"].astype(str)
    sva = va["states"].astype(str)
    ep_va = va["episode_ids"].astype(str)
    dec_va = va["decision_ids"].astype(str)

    calib_mask = np.asarray([hashlib.sha1(e.encode("utf-8")).digest()[0] % 10 == 0 for e in gtr], dtype=bool)
    fit_mask = ~calib_mask
    mean = Xtr[fit_mask].mean(axis=0)
    std = Xtr[fit_mask].std(axis=0)
    std[std < 1e-8] = 1.0
    Xtr_s = (Xtr - mean) / std
    print("train:", Xtr.shape, "val:", Xva.shape)

    clf = LogisticRegression(max_iter=1000, solver="lbfgs", class_weight="balanced")
    clf.fit(Xtr_s[fit_mask], ytr[fit_mask])
    classes = [str(c) for c in clf.classes_]
    coef = np.asarray(clf.coef_, dtype=np.float32)
    intercept = np.asarray(clf.intercept_, dtype=np.float32)

    logits_cal = Xtr_s[calib_mask] @ coef.T + intercept
    y_cal = ytr[calib_mask]
    y_idx = np.asarray([classes.index(v) for v in y_cal])
    best_T, best_nll = 1.0, float("inf")
    for T in np.arange(0.2, 3.01, 0.05):
        p = softmax(logits_cal / float(T))
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y_cal)), y_idx], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    print("calibration T=%.2f" % best_T)

    Xva_s = (Xva - mean) / std
    logits_va = Xva_s @ coef.T + intercept
    probs = softmax(logits_va / best_T)
    probs_raw = softmax(logits_va)
    pred_idx = probs.argmax(axis=1)
    preds = [classes[int(i)] for i in pred_idx]
    confs = probs.max(axis=1)
    confs_raw = probs_raw.max(axis=1)
    correct = np.asarray([p == g for p, g in zip(preds, yva.tolist())])
    m_head = classification_metrics(yva.tolist(), preds, ACTIONS)
    ece_post = ece_score(confs, correct)
    ece_pre = ece_score(confs_raw, correct)

    # 基线：同一批 val episode 上的规则与特征头
    val_eps = set(ep_va.tolist())
    rule_pred: dict[tuple[str, str], str] = {}
    feat_pred: dict[tuple[str, str], str] = {}
    feature_head = TimingHead.load(args.feature_weights) if Path(args.feature_weights).exists() else None
    feat_policy = HeadPolicy(feature_head) if feature_head is not None else None
    policies: list[tuple[object, dict[tuple[str, str], str]]] = [(RulePolicy(), rule_pred)]
    if feat_policy is not None:
        policies.append((feat_policy, feat_pred))
    with open(args.val_ir, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            if ep["episode_id"] not in val_eps:
                continue
            for policy, store in policies:
                res = replay_episode(ep, policy)
                for d in res["decisions"]:
                    store[(ep["episode_id"], d["decision_id"])] = d["action"]
    keys = list(zip(ep_va.tolist(), dec_va.tolist()))
    r_preds = [rule_pred.get(k, "hold") for k in keys]
    m_rule = classification_metrics(yva.tolist(), r_preds, ACTIONS)
    m_feat = None
    if feat_policy is not None:
        f_preds = [feat_pred.get(k, "hold") for k in keys]
        m_feat = classification_metrics(yva.tolist(), f_preds, ACTIONS)

    # 阈值回退
    thresholds = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    thr_rows = []
    for tau in thresholds:
        adj: list[str] = []
        fallback = 0
        for pred, conf, st in zip(preds, confs, sva.tolist()):
            if conf < tau:
                adj.append(fallback_action(st))
                fallback += 1
            else:
                adj.append(pred)
        mm = classification_metrics(yva.tolist(), adj, ACTIONS)
        thr_rows.append({
            "tau": tau,
            "fallback_rate": fallback / max(1, len(adj)),
            "accuracy": mm["accuracy"],
            "macro_f1": mm["macro_f1"],
            "hold_precision": mm["per_class"]["hold"]["precision"],
            "hold_recall": mm["per_class"]["hold"]["recall"],
        })

    # 保存权重
    Path(args.weights_out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.weights_out,
        classes=np.asarray(classes),
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        coef=coef,
        intercept=intercept,
        temperature=np.asarray([best_T], dtype=np.float32),
    )

    metrics = {
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "temperature": best_T,
        "backbone_head": m_head,
        "backbone_ece_pre": ece_pre,
        "backbone_ece_post": ece_post,
        "rule": m_rule,
        "feature_head": m_feat,
        "thresholds": thr_rows,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def row(name: str, a: str, b: str, c: str | None = None) -> str:
        return "| " + name + " | " + a + " | " + b + " | " + (c if c is not None else "-") + " |"

    hold_h = m_head["per_class"]["hold"]
    hold_r = m_rule["per_class"]["hold"]
    hold_f = m_feat["per_class"]["hold"] if m_feat else None
    lines: list[str] = []
    lines.append("# 共享 backbone 时机头 vs 规则基线 / 特征时机头")
    lines.append("")
    lines.append("> 数据：InteractSpeech val 子集（%d 决策点，%d episode）；训练 %d 决策点。" % (len(yva), len(val_eps), len(ytr)))
    lines.append("> 共享表征：Qwen3-4B-Instruct-2507 最后一层最后一个 token hidden（%d 维）+ %d 维可观测时序特征。" % (int(tr["features"].shape[1]), int(tr["timing"].shape[1])))
    lines.append("> 训练：逻辑回归（class_weight=balanced）+ 温度校准 T=%.2f；CPU 训练。" % best_T)
    lines.append("> 注意：prompt 与特征只用可观测信息（state、文本、时序、partial text），**不使用** requires_response / user_cue 等标注派生字段。")
    lines.append("")
    lines.append("| 指标 | 规则基线 | 特征时机头 | 共享表征时机头 |")
    lines.append("|---|---|---|---|")
    lines.append(row("准确率", pct(m_rule["accuracy"]), pct(m_feat["accuracy"]) if m_feat else "-", pct(m_head["accuracy"])))
    lines.append(row("macro-F1（有支持类）", "%.3f" % m_rule["macro_f1"], "%.3f" % m_feat["macro_f1"] if m_feat else "-", "%.3f" % m_head["macro_f1"]))
    lines.append(row("hold F1", "%.3f" % hold_r["f1"], "%.3f" % hold_f["f1"] if hold_f else "-", "%.3f" % hold_h["f1"]))
    lines.append(row("hold precision", "%.3f" % hold_r["precision"], "%.3f" % hold_f["precision"] if hold_f else "-", "%.3f" % hold_h["precision"]))
    lines.append(row("hold recall", "%.3f" % hold_r["recall"], "%.3f" % hold_f["recall"] if hold_f else "-", "%.3f" % hold_h["recall"]))
    lines.append(row("ECE", "-", "-", "%.4f（T=1: %.4f）" % (ece_post, ece_pre)))
    lines.append("")
    lines.append("## 共享表征时机头各类别")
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
    lines.append("## 阈值与回退（不确定时继续听）")
    lines.append("")
    lines.append("| τ | 回退比例 | 准确率 | macro-F1 | hold precision | hold recall |")
    lines.append("|---|---|---|---|---|---|")
    for r in thr_rows:
        lines.append("| %.2f | %s | %s | %.3f | %.3f | %.3f |" % (r["tau"], pct(r["fallback_rate"]), pct(r["accuracy"]), r["macro_f1"], r["hold_precision"], r["hold_recall"]))
    lines.append("")
    lines.append("## 说明与限制")
    lines.append("")
    lines.append("- 本子集训练/评测样本少于全量（由 --max-eps 控制）；全量抽取耗时随样本线性增长。")
    lines.append("- prompt 的 user_partial_text 仍是近似 oracle 部分文本；真实系统需要增量 ASR。")
    lines.append("- 该数据集无 agent 主动附和、无 agent 打断 user 的样本（interrupt/backchannel 类无支持）。")
    lines.append("- 未使用音频/声学特征；未做 LoRA/GRPO 训练（环境已具备，待后续阶段）。")
    lines.append("- 结果可用于验证“共享 backbone 表征能支撑时机决策”，不用于对外宣称效果。")
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print("report ->", args.report)
    print("rule: acc %.3f macro-F1 %.3f | backbone: acc %.3f macro-F1 %.3f hold F1 %.3f" % (
        m_rule["accuracy"], m_rule["macro_f1"], m_head["accuracy"], m_head["macro_f1"], hold_h["f1"]))
    if m_feat:
        print("feature head: acc %.3f macro-F1 %.3f hold F1 %.3f" % (
            m_feat["accuracy"], m_feat["macro_f1"], hold_f["f1"] if hold_f else 0.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
