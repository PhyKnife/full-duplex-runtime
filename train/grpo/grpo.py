"""事件级 GRPO 微调轻量时机头（纯 numpy，CPU 可跑）。

设计（docs/P4.md）：
- 策略 = 线性 softmax 时机头（56 维特征），初始化自 SFT 权重 weights_v0.1.json；
- 探索采样温度 = T_sft × scale（scale=4 时组内非零方差约 39.6%，见 p4_precheck）；
- 奖励 = tools/p4_precheck.py 的 reward_fn（FCDR 风格显式时间边沿奖励，单源）；
- 组大小 G=8，组内标准化优势，零方差组优势置 0（无梯度）；
- PPO 裁剪替代目标（ε=0.2）+ 精确 KL(π_θ || π_sft) 锚定，Adam 更新；
- 推理仍是同一套线性头 argmax（温度只缩放 logits，不改动作）。

本模块只依赖 numpy；训练/推理共用 runtime.timing_head.features 的 featurize。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from runtime.events.ir import ACTIONS  # noqa: E402
from tools.p4_precheck import reward_fn  # noqa: E402


# ---------------------------------------------------------------------------
# 策略参数与推理
# ---------------------------------------------------------------------------


@dataclass
class HeadParams:
    """线性 softmax 时机头参数（可训练 W/b；mean/std 固定为 SFT 统计量）。"""

    classes: list[str]
    mean: np.ndarray
    std: np.ndarray
    W: np.ndarray            # C x F
    b: np.ndarray            # C
    temperature: float = 1.0  # SFT 校准温度（推理/锚定用）
    feature_names: list[str] = field(default_factory=list)
    version: str = "timing-head-v0.1"

    @classmethod
    def from_weights(cls, weights: dict[str, Any]) -> "HeadParams":
        return cls(
            classes=[str(c) for c in weights["classes"]],
            mean=np.asarray(weights["mean"], dtype=np.float64),
            std=np.asarray(weights["std"], dtype=np.float64),
            W=np.asarray(weights["coef"], dtype=np.float64),
            b=np.asarray(weights["intercept"], dtype=np.float64),
            temperature=float(weights.get("temperature", 1.0)),
            feature_names=[str(f) for f in weights.get("feature_names", [])],
            version=str(weights.get("version", "timing-head-v0.1")),
        )

    def to_weights(self, version: str | None = None, temperature: float | None = None,
                   extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": version or self.version,
            "classes": list(self.classes),
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "coef": self.W.tolist(),
            "intercept": self.b.tolist(),
            "temperature": float(self.temperature if temperature is None else temperature),
        }
        if extra:
            out.update(extra)
        return out

    def class_action_indices(self) -> np.ndarray:
        """类别下标 → IR ACTIONS 下标。"""
        return np.asarray([ACTIONS.index(c) for c in self.classes], dtype=np.int64)


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mean) / std).astype(np.float32)


def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=axis, keepdims=True)
    e = np.exp(z - m)
    return (z - m) - np.log(e.sum(axis=axis, keepdims=True))


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(z, axis=axis))


def policy_probs(Xs: np.ndarray, W: np.ndarray, b: np.ndarray, tau: float) -> np.ndarray:
    logits = np.asarray(Xs, dtype=np.float64) @ np.asarray(W, dtype=np.float64).T + b
    return softmax(logits / tau)


def predict_action_indices(Xs: np.ndarray, head: HeadParams, temperature: float | None = None) -> np.ndarray:
    """按推理动作（argmax）返回 IR ACTIONS 下标。"""
    t = head.temperature if temperature is None else float(temperature)
    probs = policy_probs(Xs, head.W, head.b, t)
    cls_idx = probs.argmax(axis=1)
    return head.class_action_indices()[cls_idx]


# ---------------------------------------------------------------------------
# 采样、奖励与优势
# ---------------------------------------------------------------------------


def sample_group(probs: np.ndarray, group_size: int, rng: np.random.Generator):
    """从每行分类分布采样 G 个动作，返回 (动作下标 N×G, 对数概率 N×G)。"""
    probs = np.asarray(probs, dtype=np.float64)
    n, c = probs.shape
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((n, group_size))
    draws = (u[:, :, None] > cdf[:, None, :]).sum(axis=2)
    draws = np.clip(draws, 0, c - 1).astype(np.int64)
    logp = np.log(np.clip(probs[np.arange(n)[:, None], draws], 1e-12, 1.0))
    return draws, logp


def group_rewards(
    cls_idx: np.ndarray,
    gold_action_idx: np.ndarray,
    state_id: np.ndarray,
    state_names: list[str],
    class_action_indices: np.ndarray,
) -> np.ndarray:
    """用与 P4 预检完全相同的 reward_fn 计算组内奖励（N×G）。"""
    pred_action_idx = class_action_indices[np.asarray(cls_idx, dtype=np.int64)]
    n, g = pred_action_idx.shape
    gold_b = np.broadcast_to(np.asarray(gold_action_idx, dtype=np.int64)[:, None], (n, g))
    sid_b = np.broadcast_to(np.asarray(state_id, dtype=np.int64)[:, None], (n, g))
    return np.asarray(
        reward_fn(pred_action_idx, gold_b, sid_b, list(state_names)), dtype=np.float64
    )


def group_advantages(rewards: np.ndarray, eps: float = 1e-6):
    """组内标准化优势；组内方差为 0 时优势置 0。返回 (adv, nonzero_mask)。"""
    r = np.asarray(rewards, dtype=np.float64)
    mean = r.mean(axis=1, keepdims=True)
    std = r.std(axis=1, keepdims=True)
    nz = std[:, 0] > 1e-9
    adv = np.zeros_like(r)
    safe = std[:, 0] > 1e-9
    adv[safe] = (r[safe] - mean[safe]) / (std[safe] + eps)
    return adv, nz


# ---------------------------------------------------------------------------
# GRPO 损失与梯度（解析梯度，与数值梯度对齐由测试保证）
# ---------------------------------------------------------------------------


def kl_divergence(probs: np.ndarray, ref_log_probs: np.ndarray) -> np.ndarray:
    """KL(probs || ref)，按行（逐决策点）精确计算。"""
    probs = np.asarray(probs, dtype=np.float64)
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    return np.sum(probs * (logp - ref_log_probs), axis=1)


def grpo_loss_and_grad(
    Xs: np.ndarray,
    cls_idx: np.ndarray,
    adv: np.ndarray,
    logp_old: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    ref_log_probs: np.ndarray,
    tau: float,
    beta: float,
    clip_eps: float = 0.2,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    """单批 GRPO 损失与解析梯度（PPO clip 替代目标 + 精确 KL 锚定）。"""
    Xs = np.asarray(Xs, dtype=np.float64)
    n, g = cls_idx.shape
    logits = Xs @ W.T + b
    z = logits / tau
    log_probs = log_softmax(z, axis=1)
    probs = np.exp(log_probs)

    row = np.arange(n)[:, None]
    logp_new = log_probs[row, cls_idx]
    ratio = np.exp(logp_new - np.asarray(logp_old, dtype=np.float64))
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    unclipped_obj = ratio * adv
    clipped_obj = clipped * adv
    use_unclipped = unclipped_obj <= clipped_obj

    loss_surr = -float(np.minimum(unclipped_obj, clipped_obj).mean())
    # d(-surrogate)/d logp_new = -ratio * adv（仅未被裁剪的样本有梯度）
    dlogp = np.where(use_unclipped, -ratio * adv, 0.0) / (n * g)

    contrib = np.zeros((n, W.shape[0]), dtype=np.float64)
    for i in range(g):
        contrib[row[:, 0], cls_idx[:, i]] += dlogp[:, i]
    dloss_dz = contrib - dlogp.sum(axis=1, keepdims=True) * probs

    kl = np.sum(probs * (log_probs - ref_log_probs), axis=1)
    dkl_dz = probs * (log_probs - ref_log_probs - kl[:, None])
    dloss_dz = dloss_dz + (beta / n) * dkl_dz

    dloss_dlogits = dloss_dz / tau
    dW = dloss_dlogits.T @ Xs
    db = dloss_dlogits.sum(axis=0)
    loss = loss_surr + beta * float(kl.mean())
    stats = {
        "loss": loss,
        "loss_surr": loss_surr,
        "kl": float(kl.mean()),
        "ratio_mean": float(ratio.mean()),
        "clip_frac": float((~use_unclipped).mean()),
        "surr_units": float(np.minimum(unclipped_obj, clipped_obj).mean()),
    }
    return loss, dW, db, stats


@dataclass
class AdamState:
    mW: np.ndarray
    vW: np.ndarray
    mb: np.ndarray
    vb: np.ndarray
    t: int = 0


def adam_init(W: np.ndarray, b: np.ndarray) -> AdamState:
    return AdamState(
        mW=np.zeros_like(W), vW=np.zeros_like(W),
        mb=np.zeros_like(b), vb=np.zeros_like(b),
    )


def adam_step(
    state: AdamState, W: np.ndarray, b: np.ndarray,
    dW: np.ndarray, db: np.ndarray, lr: float,
    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    state.t += 1
    state.mW = beta1 * state.mW + (1 - beta1) * dW
    state.vW = beta2 * state.vW + (1 - beta2) * (dW * dW)
    state.mb = beta1 * state.mb + (1 - beta1) * db
    state.vb = beta2 * state.vb + (1 - beta2) * (db * db)
    bc1 = 1 - beta1 ** state.t
    bc2 = 1 - beta2 ** state.t
    W = W - lr * (state.mW / bc1) / (np.sqrt(state.vW / bc2) + eps)
    b = b - lr * (state.mb / bc1) / (np.sqrt(state.vb / bc2) + eps)
    return W, b


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    group_size: int = 8
    scale: float = 4.0        # 探索采样温度倍数（τ = T_sft × scale）
    beta: float = 0.05        # KL 锚定系数
    lr: float = 1e-3
    epochs: int = 3
    batch_size: int = 8192
    inner_epochs: int = 4
    clip_eps: float = 0.2
    seed: int = 0


def train_grpo(
    Xs_fit: np.ndarray,
    gold_action_fit: np.ndarray,
    state_id_fit: np.ndarray,
    state_names: list[str],
    sft: HeadParams,
    config: GRPOConfig,
    verbose: bool = False,
) -> tuple[HeadParams, list[dict[str, float]]]:
    """在 fit 划分上跑事件级 GRPO，返回新 HeadParams 与逐步日志。"""
    rng = np.random.default_rng(config.seed)
    W = sft.W.astype(np.float64).copy()
    b = sft.b.astype(np.float64).copy()
    tau = float(sft.temperature) * float(config.scale)

    ref_log_probs = log_softmax(
        (np.asarray(Xs_fit, dtype=np.float64) @ sft.W.T + sft.b) / tau, axis=1
    )
    class_act = sft.class_action_indices()
    adam = adam_init(W, b)
    history: list[dict[str, float]] = []
    n = Xs_fit.shape[0]
    step = 0
    for epoch in range(config.epochs):
        perm = rng.permutation(n)
        ep_stats: list[dict[str, float]] = []
        for start in range(0, n, config.batch_size):
            idx = perm[start:start + config.batch_size]
            Xb = Xs_fit[idx]
            gold = gold_action_fit[idx]
            sid = state_id_fit[idx]
            probs = policy_probs(Xb, W, b, tau)
            cls_idx, logp_old = sample_group(probs, config.group_size, rng)
            rewards = group_rewards(cls_idx, gold, sid, state_names, class_act)
            adv, nz = group_advantages(rewards)
            inner_stats: list[dict[str, float]] = []
            for _ in range(config.inner_epochs):
                _, dW, db, st = grpo_loss_and_grad(
                    Xb, cls_idx, adv, logp_old, W, b,
                    ref_log_probs[idx], tau, config.beta, config.clip_eps,
                )
                W, b = adam_step(adam, W, b, dW, db, config.lr)
                inner_stats.append(st)
                step += 1
            row = {
                "epoch": epoch + 1,
                "step": step,
                "reward_mean": float(rewards.mean()),
                "group_var_mean": float(rewards.var(axis=1).mean()),
                "nonzero_var_rate": float(nz.mean()),
                "kl": float(inner_stats[-1]["kl"]),
                "loss": float(inner_stats[-1]["loss"]),
                "loss_surr": float(inner_stats[-1]["loss_surr"]),
                "clip_frac": float(inner_stats[-1]["clip_frac"]),
                "ratio_mean": float(inner_stats[-1]["ratio_mean"]),
            }
            history.append(row)
            ep_stats.append(row)
        if verbose:
            agg = {k: float(np.mean([r[k] for r in ep_stats])) for k in
                   ("reward_mean", "nonzero_var_rate", "kl", "loss", "clip_frac")}
            print("[grpo] epoch %d: %s" % (
                epoch + 1,
                " ".join("%s=%.4f" % (k, v) for k, v in agg.items()),
            ))

    new_head = HeadParams(
        classes=list(sft.classes),
        mean=sft.mean.copy(),
        std=sft.std.copy(),
        W=W,
        b=b,
        temperature=sft.temperature,
        feature_names=list(sft.feature_names),
        version="timing-head-grpo-v0.1",
    )
    return new_head, history


def calibrate_temperature(
    logits: np.ndarray, gold_class_idx: np.ndarray, grid: np.ndarray | None = None
) -> tuple[float, float]:
    """在内部验证集上按 NLL 选温度；返回 (best_T, best_nll)。"""
    if grid is None:
        grid = np.arange(0.2, 5.001, 0.05)
    best_t, best_nll = 1.0, float("inf")
    y = np.asarray(gold_class_idx, dtype=np.int64)
    rows = np.arange(len(y))
    for t in grid:
        lp = log_softmax(logits / float(t), axis=1)
        nll = float(-np.mean(lp[rows, y]))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t, best_nll
