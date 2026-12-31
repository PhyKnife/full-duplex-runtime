import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from runtime.events.ir import ACTIONS  # noqa: E402
from tools.p4_precheck import reward_fn  # noqa: E402
from train.grpo.grpo import (  # noqa: E402
    HeadParams,
    group_advantages,
    group_rewards,
    grpo_loss_and_grad,
    kl_divergence,
    log_softmax,
    sample_group,
)


class TestGRPO(unittest.TestCase):
    def test_group_advantages_zero_variance(self):
        rewards = np.ones((4, 8))
        adv, nz = group_advantages(rewards)
        self.assertFalse(bool(nz.any()))
        self.assertTrue(np.allclose(adv, 0.0))

    def test_group_advantages_standardized(self):
        rng = np.random.default_rng(0)
        rewards = rng.normal(size=(16, 8))
        adv, nz = group_advantages(rewards)
        self.assertTrue(bool(nz.all()))
        self.assertTrue(np.allclose(adv.mean(axis=1), 0.0, atol=1e-6))
        self.assertTrue(np.allclose(adv.std(axis=1), 1.0, atol=1e-3))

    def test_sample_group_and_logp(self):
        rng = np.random.default_rng(1)
        probs = np.array([[0.2, 0.3, 0.5], [0.9, 0.05, 0.05]])
        idx, logp = sample_group(probs, 4, rng)
        self.assertEqual(idx.shape, (2, 4))
        self.assertTrue(np.all((idx >= 0) & (idx < 3)))
        self.assertTrue(np.allclose(logp, np.log(probs[np.arange(2)[:, None], idx])))

    def test_reward_mapping_matches_precheck(self):
        classes = ["continue_listen", "hold", "speak"]
        class_act = np.asarray([ACTIONS.index(c) for c in classes])
        state_names = ["listening", "ready_to_speak", "speaking"]
        cls_idx = np.array([[0, 1, 2, 2], [1, 0, 2, 1]])
        gold = np.array([ACTIONS.index("hold"), ACTIONS.index("speak")])
        sid = np.array([1, 2])
        r = group_rewards(cls_idx, gold, sid, state_names, class_act)
        pred = class_act[cls_idx]
        direct = reward_fn(
            pred,
            np.broadcast_to(gold[:, None], pred.shape),
            np.broadcast_to(sid[:, None], pred.shape),
            state_names,
        )
        self.assertTrue(np.allclose(r, direct))

    def test_kl_zero_at_initial_and_grad_matches_numeric(self):
        rng = np.random.default_rng(3)
        n, f, c, g = 6, 4, 3, 3
        Xs = rng.normal(size=(n, f))
        W = rng.normal(size=(c, f)) * 0.3
        b = rng.normal(size=c) * 0.1
        cls_idx = rng.integers(0, c, size=(n, g))
        adv = rng.normal(size=(n, g))
        tau = 2.0
        beta = 0.1
        z0 = (Xs @ W.T + b) / tau
        logp_old = log_softmax(z0, axis=1)[np.arange(n)[:, None], cls_idx]

        # 初始化点：KL=0、梯度为 0
        ref_same = log_softmax(z0, axis=1)
        probs = np.exp(log_softmax(z0, axis=1))
        self.assertLess(float(kl_divergence(probs, ref_same).max()), 1e-9)
        _, dW0, db0, stats0 = grpo_loss_and_grad(
            Xs, cls_idx, np.zeros_like(adv), logp_old, W, b, ref_same, tau, beta
        )
        self.assertLess(stats0["kl"], 1e-9)
        self.assertTrue(np.allclose(dW0, 0.0, atol=1e-9))
        self.assertTrue(np.allclose(db0, 0.0, atol=1e-9))

        # 非零优势 + 非零 KL：解析梯度 vs 数值梯度
        ref_log_probs = log_softmax(rng.normal(size=(n, c)), axis=1)
        loss, dW, db, _ = grpo_loss_and_grad(
            Xs, cls_idx, adv, logp_old, W, b, ref_log_probs, tau, beta
        )
        eps = 1e-6
        num_dW = np.zeros_like(W)
        for i in range(c):
            for j in range(f):
                Wp = W.copy(); Wp[i, j] += eps
                Wm = W.copy(); Wm[i, j] -= eps
                lp, _, _, _ = grpo_loss_and_grad(
                    Xs, cls_idx, adv, logp_old, Wp, b, ref_log_probs, tau, beta
                )
                lm, _, _, _ = grpo_loss_and_grad(
                    Xs, cls_idx, adv, logp_old, Wm, b, ref_log_probs, tau, beta
                )
                num_dW[i, j] = (lp - lm) / (2 * eps)
        num_db = np.zeros_like(b)
        for i in range(c):
            bp = b.copy(); bp[i] += eps
            bm = b.copy(); bm[i] -= eps
            lp, _, _, _ = grpo_loss_and_grad(
                Xs, cls_idx, adv, logp_old, W, bp, ref_log_probs, tau, beta
            )
            lm, _, _, _ = grpo_loss_and_grad(
                Xs, cls_idx, adv, logp_old, W, bm, ref_log_probs, tau, beta
            )
            num_db[i] = (lp - lm) / (2 * eps)
        self.assertTrue(np.allclose(dW, num_dW, atol=1e-6), (dW, num_dW))
        self.assertTrue(np.allclose(db, num_db, atol=1e-6), (db, num_db))
        self.assertGreater(loss, 0.0)

    def test_head_roundtrip_and_predict(self):
        weights = {
            "version": "timing-head-v0.1",
            "classes": ["continue_listen", "hold", "speak"],
            "feature_names": ["f0", "f1"],
            "mean": [0.0, 0.0],
            "std": [1.0, 1.0],
            "coef": [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
            "intercept": [0.0, 0.0, 0.0],
            "temperature": 1.0,
        }
        head = HeadParams.from_weights(weights)
        out = head.to_weights()
        self.assertEqual(out["classes"], weights["classes"])
        self.assertEqual(out["coef"], weights["coef"])
        from train.grpo.grpo import predict_action_indices

        preds = predict_action_indices(np.array([[1.0, 0.0]], dtype=np.float32), head)
        self.assertEqual(ACTIONS[int(preds[0])], "speak")


if __name__ == "__main__":
    unittest.main()
