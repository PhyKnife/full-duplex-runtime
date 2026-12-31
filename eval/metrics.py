"""评测指标：分类指标、混淆矩阵、校准 ECE、误打断统计。"""
from __future__ import annotations

from typing import Sequence

from runtime.events.ir import ACTIONS


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def classification_metrics(
    golds: Sequence[str], preds: Sequence[str], labels: Sequence[str] = ACTIONS
) -> dict:
    if len(golds) != len(preds):
        raise ValueError("golds 与 preds 长度不一致")
    n = len(golds)
    per: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lab in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(golds, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g == lab and p != lab)
        prec, rec, f1 = _prf(tp, fp, fn)
        support = sum(1 for g in golds if g == lab)
        per[lab] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        if support > 0:
            f1s.append(f1)
    acc = sum(1 for g, p in zip(golds, preds) if g == p) / n if n else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    confusion = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(golds, preds):
        if g in confusion and p in confusion[g]:
            confusion[g][p] += 1
    return {
        "n": n,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per,
        "confusion": confusion,
    }


def interrupt_stats(golds: Sequence[str], preds: Sequence[str]) -> dict:
    """误打断统计：预测打断但金标不是打断的次数。"""
    n = len(golds)
    gold_int = sum(1 for g in golds if g == "interrupt")
    pred_int = sum(1 for p in preds if p == "interrupt")
    fp = sum(1 for g, p in zip(golds, preds) if p == "interrupt" and g != "interrupt")
    tp = sum(1 for g, p in zip(golds, preds) if p == "interrupt" and g == "interrupt")
    return {
        "gold_interrupts": gold_int,
        "predicted_interrupts": pred_int,
        "true_interrupts": tp,
        "false_interrupts": fp,
        "false_interrupt_rate": (fp / n) if n else 0.0,
        "interrupt_precision": (tp / pred_int) if pred_int else 0.0,
        "interrupt_recall": (tp / gold_int) if gold_int else 0.0,
    }


def ece(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """期望校准误差（Expected Calibration Error）。"""
    n = len(confidences)
    if n == 0 or len(correct) != n:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for c, ok in zip(confidences, correct):
        idx = min(int(float(c) * n_bins), n_bins - 1)
        if idx < 0:
            idx = 0
        bins[idx].append((float(c), 1.0 if ok else 0.0))
    total = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(ok for _, ok in b) / len(b)
        conf = sum(c for c, _ in b) / len(b)
        total += (len(b) / n) * abs(acc - conf)
    return total
