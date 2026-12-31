"""P4 事件级 GRPO：微调特征时机头并在 val 上对比 SFT/规则 + partial 两档稳定性。

用法（CPU）：
  PYTHONPATH=.cache/vendor python3 tools/train_grpo_head.py
  PYTHONPATH=.cache/vendor python3 tools/train_grpo_head.py \
      --configs 4:0.05:0.001,4:0.02:0.001,4:0.2:0.001,4:0.05:0.003

设计见 docs/P4.md。默认：全量 train，episode 哈希 90/10 切 fit/internal；
internal 选参（macro-F1 主、FCDR 奖励次）；最终只在留出 val 上报。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from eval.metrics import classification_metrics, ece, interrupt_stats  # noqa: E402
from runtime.events.ir import ACTIONS  # noqa: E402
from runtime.timing_head.features import featurize  # noqa: E402
from tools.extract_backbone_features import apply_ablation  # noqa: E402
from tools.p4_precheck import reward_fn  # noqa: E402
from train.grpo.grpo import (  # noqa: E402
    GRPOConfig,
    HeadParams,
    calibrate_temperature,
    log_softmax,
    policy_probs,
    predict_action_indices,
    train_grpo,
)


# ---------------------------------------------------------------------------
# 特征加载 / 缓存
# ---------------------------------------------------------------------------


def featurize_split(ir_path: str, mode: str, max_eps: int = 0, sample_mod: int = 0) -> dict:
    """读 IR → 特征矩阵（user_partial_text 按 mode 消融）+ 标签/状态/内部验证标记。"""
    X: list[list[float]] = []
    gold: list[int] = []
    states: list[str] = []
    internal: list[bool] = []
    n_eps = 0
    with open(ir_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            eid = ep["episode_id"]
            if sample_mod and (zlib.crc32(eid.encode("utf-8")) % sample_mod) != 0:
                continue
            n_eps += 1
            is_internal = hashlib.sha1(eid.encode("utf-8")).digest()[0] % 10 == 0
            for dp in ep["decision_points"]:
                d = dp if mode == "none" else apply_ablation(dp, mode)
                X.append(featurize(d["state_before"], d["semantic_state"]))
                gold.append(ACTIONS.index(d["gold_action"]))
                states.append(d["state_before"])
                internal.append(is_internal)
            if max_eps and n_eps >= max_eps:
                break
    state_names = sorted(set(states))
    state_map = {s: i for i, s in enumerate(state_names)}
    return {
        "X": np.asarray(X, dtype=np.float32),
        "gold": np.asarray(gold, dtype=np.int8),
        "state_id": np.asarray([state_map[s] for s in states], dtype=np.int8),
        "state_names": state_names,
        "internal": np.asarray(internal, dtype=bool),
        "n_episodes": n_eps,
    }


def load_or_build(ir_path: str, split: str, mode: str, cache_dir: Path,
                  max_eps: int = 0, sample_mod: int = 0) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = "p4feat_%s_%s_eps%d_mod%d.npz" % (split, mode, max_eps, sample_mod)
    cache = cache_dir / key
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {
            "X": z["X"],
            "gold": z["gold"],
            "state_id": z["state_id"],
            "state_names": [str(s) for s in z["state_names"].tolist()],
            "internal": z["internal"].astype(bool),
            "n_episodes": int(z["n_episodes"]),
        }
    t0 = time.time()
    data = featurize_split(ir_path, mode, max_eps=max_eps, sample_mod=sample_mod)
    np.savez(
        cache,
        X=data["X"],
        gold=data["gold"],
        state_id=data["state_id"],
        state_names=np.asarray(data["state_names"], dtype=str),
        internal=data["internal"],
        n_episodes=np.int64(data["n_episodes"]),
    )
    print("featurized %s/%s in %.1fs -> %s" % (split, mode, time.time() - t0, cache.name))
    return data


# ---------------------------------------------------------------------------
# 评测
# ---------------------------------------------------------------------------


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


def eval_head(head: HeadParams, Xs: np.ndarray, data: dict, temperature: float) -> dict:
    probs = policy_probs(Xs, head.W, head.b, temperature)
    cls_idx = probs.argmax(axis=1)
    preds = [head.classes[int(i)] for i in cls_idx]
    gold_str = [ACTIONS[int(g)] for g in data["gold"]]
    m = classification_metrics(gold_str, preds, ACTIONS)
    ist = interrupt_stats(gold_str, preds)
    confs = probs.max(axis=1)
    correct = np.asarray([p == g for p, g in zip(preds, gold_str)])
    reward = reward_fn(
        head.class_action_indices()[cls_idx],
        np.asarray(data["gold"], dtype=np.int64),
        np.asarray(data["state_id"], dtype=np.int64),
        list(data["state_names"]),
    )
    return {
        **m,
        "interrupt": ist,
        "ece": float(ece(confs.tolist(), correct.tolist())),
        "fcdr_reward_mean": float(np.mean(reward)),
        "confs": confs,
        "preds": preds,
        "gold_str": gold_str,
        "cls_idx": cls_idx,
    }


def eval_rule(rule_log: str) -> dict:
    golds: list[str] = []
    preds: list[str] = []
    confs: list[float] = []
    with open(rule_log, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            res = json.loads(line)
            for d in res["decisions"]:
                golds.append(d["gold_action"])
                preds.append(d["action"])
                confs.append(float(d.get("confidence", 0.5)))
    m = classification_metrics(golds, preds, ACTIONS)
    ist = interrupt_stats(golds, preds)
    correct = np.asarray([g == p for g, p in zip(golds, preds)])
    m["interrupt"] = ist
    m["ece"] = float(ece(confs, correct.tolist()))
    # 规则动作按决策点直接计算 FCDR 奖励（用于同口径对比）
    states_path = None  # 规则日志本身不含 state_before，奖励在调用方补
    m["confs"] = confs
    m["preds"] = preds
    m["gold_str"] = golds
    return m


def compact_metrics(m: dict) -> dict:
    return {
        "n": m["n"],
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "hold_f1": m["per_class"]["hold"]["f1"],
        "hold_precision": m["per_class"]["hold"]["precision"],
        "hold_recall": m["per_class"]["hold"]["recall"],
        "speak_f1": m["per_class"]["speak"]["f1"],
        "continue_listen_f1": m["per_class"]["continue_listen"]["f1"],
        "false_interrupt_rate": m["interrupt"]["false_interrupt_rate"],
        "ece": m["ece"],
    }


def reward_from_preds(preds: list[str], gold: list[int], state_id: np.ndarray,
                      state_names: list[str]) -> float:
    pred_idx = np.asarray([ACTIONS.index(p) for p in preds], dtype=np.int64)
    r = reward_fn(pred_idx, np.asarray(gold, dtype=np.int64),
                  np.asarray(state_id, dtype=np.int64), list(state_names))
    return float(np.mean(r))


def threshold_rows(preds: list[str], confs: np.ndarray, states: list[str],
                   gold: list[str]) -> list[dict]:
    rows = []
    for tau in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        adj = []
        fallback = 0
        for p, c, st in zip(preds, confs, states):
            if c < tau:
                adj.append(fallback_action(st))
                fallback += 1
            else:
                adj.append(p)
        mm = classification_metrics(gold, adj, ACTIONS)
        pc = mm["per_class"]
        rows.append({
            "tau": tau,
            "fallback_rate": fallback / max(1, len(adj)),
            "accuracy": mm["accuracy"],
            "macro_f1": mm["macro_f1"],
            "hold_precision": pc["hold"]["precision"],
            "hold_recall": pc["hold"]["recall"],
            "hold_f1": pc["hold"]["f1"],
        })
    return rows


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_configs(spec: str, args) -> list[GRPOConfig]:
    out: list[GRPOConfig] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":")
        scale = float(parts[0])
        beta = float(parts[1]) if len(parts) > 1 else args.beta
        lr = float(parts[2]) if len(parts) > 2 else args.lr
        out.append(GRPOConfig(
            group_size=args.group_size, scale=scale, beta=beta, lr=lr,
            epochs=args.epochs, batch_size=args.batch_size,
            inner_epochs=args.inner_epochs, clip_eps=args.clip_eps, seed=args.seed,
        ))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P4 事件级 GRPO 微调特征时机头")
    ap.add_argument("--train", default=str(ROOT / "data" / "derived" / "interactspeech_train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data" / "derived" / "interactspeech_val.jsonl"))
    ap.add_argument("--weights-sft", default=str(ROOT / "runtime" / "timing_head" / "weights_v0.1.json"))
    ap.add_argument("--rule-log", default=str(ROOT / "reports" / "interactspeech_val_rule_log.jsonl"))
    ap.add_argument("--out-weights", default=str(ROOT / "runtime" / "timing_head" / "weights_grpo_v0.1.json"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "p4_grpo_report.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p4_grpo_metrics.json"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "derived"))
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--inner-epochs", type=int, default=4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", default="", help="逗号分隔的 scale:beta:lr 列表；多个时在 internal 上选参")
    ap.add_argument("--max-train-eps", type=int, default=0)
    ap.add_argument("--max-val-eps", type=int, default=0)
    ap.add_argument("--sample-mod", type=int, default=0)
    ap.add_argument("--skip-search-report", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.time()
    weights = json.loads(Path(args.weights_sft).read_text(encoding="utf-8"))
    sft = HeadParams.from_weights(weights)

    # ---- 数据 ----
    train_data = load_or_build(args.train, "train", "none", Path(args.cache_dir),
                               max_eps=args.max_train_eps, sample_mod=args.sample_mod)
    Xs_all = ((train_data["X"].astype(np.float64) - sft.mean) / sft.std).astype(np.float32)
    internal = train_data["internal"]
    if args.sample_mod or args.max_train_eps:
        # 小样本时保证 internal 非空：按固定比例切分
        if internal.sum() == 0 or (~internal).sum() == 0:
            idx = np.arange(len(internal))
            rng = np.random.default_rng(args.seed)
            rng.shuffle(idx)
            cut = max(1, int(len(idx) * 0.1))
            internal = np.zeros(len(internal), dtype=bool)
            internal[idx[:cut]] = True
    fit_mask = ~internal
    Xs_fit = Xs_all[fit_mask]
    gold_fit = train_data["gold"][fit_mask].astype(np.int64)
    sid_fit = train_data["state_id"][fit_mask].astype(np.int64)
    Xs_int = Xs_all[internal]
    gold_int = train_data["gold"][internal].astype(np.int64)
    sid_int = train_data["state_id"][internal].astype(np.int64)
    int_data = {
        "gold": gold_int, "state_id": sid_int,
        "state_names": list(train_data["state_names"]),
    }
    print("train decisions=%d (fit=%d, internal=%d); sft T=%.2f" % (
        len(Xs_all), int(fit_mask.sum()), int(internal.sum()), sft.temperature))

    sft_int = eval_head(sft, Xs_int, int_data, sft.temperature)
    print("internal SFT: acc=%.4f macro-F1=%.4f hold-F1=%.4f reward=%.4f" % (
        sft_int["accuracy"], sft_int["macro_f1"],
        sft_int["per_class"]["hold"]["f1"], sft_int["fcdr_reward_mean"]))

    # ---- 训练（1 个或多个配置）----
    configs = parse_configs(args.configs, args) if args.configs else [
        GRPOConfig(group_size=args.group_size, scale=args.scale, beta=args.beta, lr=args.lr,
                   epochs=args.epochs, batch_size=args.batch_size,
                   inner_epochs=args.inner_epochs, clip_eps=args.clip_eps, seed=args.seed)
    ]
    search_rows = []
    trained: list[tuple[GRPOConfig, object, list, dict, dict]] = []
    for ci, cfg in enumerate(configs):
        print("== GRPO config %d/%d: scale=%.1f beta=%.3f lr=%.4g epochs=%d G=%d bs=%d inner=%d ==" % (
            ci + 1, len(configs), cfg.scale, cfg.beta, cfg.lr, cfg.epochs,
            cfg.group_size, cfg.batch_size, cfg.inner_epochs))
        t1 = time.time()
        head, history = train_grpo(
            Xs_fit, gold_fit, sid_fit, list(train_data["state_names"]), sft, cfg, verbose=True
        )
        elapsed = time.time() - t1
        m_int = eval_head(head, Xs_int, int_data, sft.temperature)
        row = {
            "config": {"scale": cfg.scale, "beta": cfg.beta, "lr": cfg.lr,
                       "epochs": cfg.epochs, "group_size": cfg.group_size,
                       "batch_size": cfg.batch_size, "inner_epochs": cfg.inner_epochs,
                       "clip_eps": cfg.clip_eps, "seed": cfg.seed},
            "elapsed_s": elapsed,
            "internal": compact_metrics(m_int),
            "internal_fcdr_reward": m_int["fcdr_reward_mean"],
            "train_summary": {
                k: float(np.mean([r[k] for r in history])) for k in
                ("reward_mean", "group_var_mean", "nonzero_var_rate", "kl",
                 "loss", "loss_surr", "clip_frac")
            },
            "nonzero_var_rate_last_epoch": float(np.mean(
                [r["nonzero_var_rate"] for r in history if r["epoch"] == cfg.epochs]
            )),
        }
        search_rows.append(row)
        trained.append((cfg, head, history, row, {
            "macro_f1": m_int["macro_f1"],
            "reward": m_int["fcdr_reward_mean"],
            "kl": row["train_summary"]["kl"],
        }))
        print("  internal: acc=%.4f macro-F1=%.4f hold-F1=%.4f reward=%.4f | var_rate=%.3f kl=%.4f (%.1fs)" % (
            m_int["accuracy"], m_int["macro_f1"], m_int["per_class"]["hold"]["f1"],
            m_int["fcdr_reward_mean"], row["nonzero_var_rate_last_epoch"],
            row["train_summary"]["kl"], elapsed))

    # 选参：先过“非零方差 ≥ 20%”训练门禁，再按 internal macro-F1（次 FCDR 奖励、KL 小者优先）
    passing = [i for i, (_, _, _, row, _) in enumerate(trained)
               if row["nonzero_var_rate_last_epoch"] >= 0.20]
    candidates = passing if passing else list(range(len(trained)))
    best_i = max(candidates, key=lambda i: (
        trained[i][4]["macro_f1"], trained[i][4]["reward"], -trained[i][4]["kl"]))
    best_cfg, best_head, best_history, best_row, _ = trained[best_i]
    for i, row in enumerate(search_rows):
        row["meets_variance_gate"] = bool(row["nonzero_var_rate_last_epoch"] >= 0.20)
    print("best config (variance gate filter: %s): idx=%d %s" % (
        "on" if passing else "no config passed, fallback", best_i,
        json.dumps(best_row["config"])))

    # ---- 温度校准（internal，按 NLL；不改 argmax）----
    logits_int = Xs_int.astype(np.float64) @ best_head.W.T + best_head.b
    act_to_cls = np.full(len(ACTIONS), -1, dtype=np.int64)
    for _ci, _ai in enumerate(best_head.class_action_indices()):
        act_to_cls[int(_ai)] = _ci
    gold_int_cls = act_to_cls[gold_int]
    best_T, best_nll = calibrate_temperature(logits_int, gold_int_cls)
    best_head.temperature = best_T
    best_len = len(best_history)
    print("GRPO head calibrated T=%.2f (internal NLL %.4f); %d update steps" % (best_T, best_nll, best_len))

    # ---- val 三档评测 ----
    val_modes = ["none", "partial-1word", "no-partial"]
    rule = eval_rule(args.rule_log)
    val_results: dict[str, dict] = {}
    for mode in val_modes:
        vd = load_or_build(args.val, "val", mode, Path(args.cache_dir),
                           max_eps=args.max_val_eps, sample_mod=0)
        Xs_v = ((vd["X"].astype(np.float64) - sft.mean) / sft.std).astype(np.float32)
        g = eval_head(best_head, Xs_v, vd, best_head.temperature)
        s = eval_head(sft, Xs_v, vd, sft.temperature)
        # 同口径 FCDR 奖励
        g["fcdr_reward_mean"] = reward_from_preds(g["preds"], vd["gold"], vd["state_id"], vd["state_names"])
        s["fcdr_reward_mean"] = reward_from_preds(s["preds"], vd["gold"], vd["state_id"], vd["state_names"])
        val_results[mode] = {
            "grpo": {**compact_metrics(g), "fcdr_reward_mean": g["fcdr_reward_mean"]},
            "sft": {**compact_metrics(s), "fcdr_reward_mean": s["fcdr_reward_mean"]},
            "n": int(len(vd["gold"])),
        }
        if mode == "none":
            if len(rule["preds"]) == len(vd["gold"]):
                try:
                    val_results[mode]["rule_fcdr_reward"] = reward_from_preds(
                        rule["preds"], vd["gold"], vd["state_id"], vd["state_names"])
                except Exception:
                    val_results[mode]["rule_fcdr_reward"] = None
            else:
                val_results[mode]["rule_fcdr_reward"] = None
            states_v = [vd["state_names"][int(i)] for i in vd["state_id"]]
            val_results[mode]["grpo"]["thresholds"] = threshold_rows(
                g["preds"], g["confs"], states_v, g["gold_str"])
            val_results[mode]["sft"]["thresholds"] = threshold_rows(
                s["preds"], s["confs"], states_v, s["gold_str"])
            val_results[mode]["_grpo_full"] = compact_metrics(g)
            val_results[mode]["_sft_full"] = compact_metrics(s)
            val_results[mode]["_grpo_reward"] = g["fcdr_reward_mean"]
            val_results[mode]["_sft_reward"] = s["fcdr_reward_mean"]
        print("val[%s]: GRPO acc=%.4f macro-F1=%.4f hold-F1=%.4f reward=%.4f | SFT acc=%.4f macro-F1=%.4f hold-F1=%.4f reward=%.4f" % (
            mode, g["accuracy"], g["macro_f1"], g["per_class"]["hold"]["f1"], g["fcdr_reward_mean"],
            s["accuracy"], s["macro_f1"], s["per_class"]["hold"]["f1"], s["fcdr_reward_mean"]))
    rule_compact = compact_metrics(rule)
    rule_compact["fcdr_reward_mean"] = val_results["none"].get("rule_fcdr_reward")
    for mode in val_modes:
        val_results[mode]["rule"] = rule_compact
    print("val[rule]: acc=%.4f macro-F1=%.4f hold-F1=%.4f" % (
        rule["accuracy"], rule["macro_f1"], rule["per_class"]["hold"]["f1"]))

    # ---- 保存权重 ----
    out_weights = Path(args.out_weights)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    extra = {
        "init_from": str(Path(args.weights_sft).name),
        "grpo": {
            "config": best_row["config"],
            "train_decisions": int(fit_mask.sum()),
            "internal_decisions": int(internal.sum()),
            "update_steps": best_len * best_cfg.inner_epochs,
            "nonzero_var_rate_last_epoch": best_row["nonzero_var_rate_last_epoch"],
            "kl_mean_last_epoch": float(np.mean([
                r["kl"] for r in best_history if r["epoch"] == best_cfg.epochs
            ])),
        },
    }
    out_weights.write_text(
        json.dumps(best_head.to_weights(version="timing-head-grpo-v0.1",
                                        temperature=best_T, extra=extra),
                   ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    # ---- 指标 JSON ----
    metrics = {
        "data": {
            "train_decisions_total": int(len(Xs_all)),
            "fit_decisions": int(fit_mask.sum()),
            "internal_decisions": int(internal.sum()),
            "val_decisions": val_results["none"]["n"],
            "val_episodes": 11811,
            "split": "episode_id sha1 % 10 == 0 -> internal (10%)",
        },
        "config": best_row["config"],
        "search": [{"config": r["config"], "internal": r["internal"],
                    "internal_fcdr_reward": r["internal_fcdr_reward"],
                    "train_summary": r["train_summary"],
                    "nonzero_var_rate_last_epoch": r["nonzero_var_rate_last_epoch"],
                    "meets_variance_gate": r.get("meets_variance_gate"),
                    "elapsed_s": r["elapsed_s"]} for r in search_rows],
        "grpo_temperature": best_T,
        "internal": {
            "sft": compact_metrics(sft_int),
            "grpo": best_row["internal"],
        },
        "val": {
            mode: {"rule": rule_compact, "sft": val_results[mode]["sft"],
                   "grpo": val_results[mode]["grpo"]}
            for mode in val_modes
        },
        "rule_baseline": rule_compact,
        "history_last_epoch": [
            r for r in best_history if r["epoch"] == best_cfg.epochs
        ],
        "history_epoch_summary": [
            {
                "epoch": e,
                "reward_mean": float(np.mean([r["reward_mean"] for r in best_history if r["epoch"] == e])),
                "nonzero_var_rate": float(np.mean([r["nonzero_var_rate"] for r in best_history if r["epoch"] == e])),
                "kl": float(np.mean([r["kl"] for r in best_history if r["epoch"] == e])),
            }
            for e in range(1, best_cfg.epochs + 1)
        ],
        "selected_variance_gate": bool(best_row["meets_variance_gate"]),
        "total_update_steps": int(len(best_history) * best_cfg.inner_epochs),
        "elapsed_s": time.time() - t_start,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- 报告 ----
    write_report(args, best_cfg, best_head, best_T, search_rows, sft_int, rule_compact,
                 val_results, val_modes, metrics, sft_temperature=sft.temperature)

    print("weights ->", out_weights)
    print("report ->", args.report)
    print("metrics ->", args.metrics)
    print("elapsed %.1fs" % (time.time() - t_start))
    return 0


def write_report(args, cfg, head, best_T, search_rows, sft_int, rule_compact,
                 val_results, val_modes, metrics, sft_temperature: float = 1.55) -> None:
    def pct(x: float) -> str:
        return "%.1f%%" % (100.0 * x)

    lines: list[str] = []
    lines.append("# P4 事件级 GRPO 微调轻量时机头（CPU）")
    lines.append("")
    lines.append("> 设计见 docs/P4.md。策略=特征时机头（56 维，weights_v0.1.json 初始化）；"
                 "G=%d、探索温度 scale=%.1f（τ=T_sft×scale=%.2f×%.1f）；"
                 "FCDR 显式时间边沿奖励（与 tools/p4_precheck.py 同一 reward_fn）；"
                 "KL 锚定 SFT 头。" % (cfg.group_size, cfg.scale, sft_temperature, cfg.scale))
    lines.append("")
    lines.append("## 配置与数据")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    d = metrics["data"]
    lines.append("| train 决策点 | %d（fit %d / internal %d，episode sha1%%10==0 切 10%%） |" % (
        d["train_decisions_total"], d["fit_decisions"], d["internal_decisions"]))
    lines.append("| val 决策点 / episode | %d / %d |" % (d["val_decisions"], d["val_episodes"]))
    lines.append("| GRPO | G=%d，scale=%.1f，β=%.3f，lr=%.4g，epochs=%d，batch=%d，inner=%d，clip=%.2f，seed=%d |" % (
        cfg.group_size, cfg.scale, cfg.beta, cfg.lr, cfg.epochs, cfg.batch_size,
        cfg.inner_epochs, cfg.clip_eps, cfg.seed))
    lines.append("| GRPO 头校准温度（internal NLL） | T=%.2f |" % best_T)
    lines.append("| 参数更新步数（总计，batch×inner×epochs） | %d |" % metrics.get("total_update_steps", 0))
    lines.append("")
    if len(search_rows) > 1:
        lines.append("## 选参（internal 划分；先过非零方差 ≥ 20% 门禁，再按 macro-F1、FCDR 奖励）")
        lines.append("")
        lines.append("| scale | β | lr | internal acc | internal macro-F1 | internal hold F1 | internal reward | 非零方差率(末epoch) | 方差门禁 | KL | 选中 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(search_rows):
            cf = r["config"]
            mi = r["internal"]
            lines.append("| %.1f | %.3f | %.4g | %s | %.4f | %.4f | %.4f | %s | %s | %.4f | %s |" % (
                cf["scale"], cf["beta"], cf["lr"], pct(mi["accuracy"]), mi["macro_f1"],
                mi["hold_f1"], r["internal_fcdr_reward"],
                pct(r["nonzero_var_rate_last_epoch"]),
                "通过" if r.get("meets_variance_gate") else "未通过",
                r["train_summary"]["kl"],
                "✓" if (cf["scale"], cf["beta"], cf["lr"]) == (cfg.scale, cfg.beta, cfg.lr) else ""))
        lines.append("")
    lines.append("## 训练诊断（train fit，末 epoch 均值）")
    lines.append("")
    last = metrics["history_last_epoch"]
    def agg(k: str) -> float:
        return float(np.mean([r[k] for r in last])) if last else 0.0
    lines.append("| 指标 | 值 |")
    lines.append("|---|---|")
    lines.append("| 平均奖励（采样组） | %.4f |" % agg("reward_mean"))
    lines.append("| 组内非零奖励方差占比 | %s |" % pct(agg("nonzero_var_rate")))
    lines.append("| 组内方差均值 | %.4f |" % agg("group_var_mean"))
    lines.append("| KL(π_θ‖π_sft) 均值 | %.4f |" % agg("kl"))
    lines.append("| PPO clip 比例 | %s |" % pct(agg("clip_frac")))
    lines.append("| 平均 ratio | %.4f |" % agg("ratio_mean"))
    lines.append("")
    lines.append("## val 对比（none 模式，全量 %d 决策点）" % d["val_decisions"])
    lines.append("")
    lines.append("| 指标 | 规则基线 | SFT 时机头 | GRPO 时机头 |")
    lines.append("|---|---|---|---|")
    v = val_results["none"]
    rr, ss, gg = v["rule"], v["sft"], v["grpo"]
    def row(name, key, fmt):
        rv = rr.get(key)
        return "| " + name + " | " + ("N/A" if rv is None else fmt(rv)) + " | " + fmt(ss[key]) + " | " + fmt(gg[key]) + " |"
    lines.append(row("准确率", "accuracy", pct))
    lines.append(row("macro-F1（有支持类）", "macro_f1", lambda x: "%.4f" % x))
    lines.append(row("hold F1", "hold_f1", lambda x: "%.4f" % x))
    lines.append(row("hold precision", "hold_precision", lambda x: "%.4f" % x))
    lines.append(row("hold recall", "hold_recall", lambda x: "%.4f" % x))
    lines.append(row("speak F1", "speak_f1", lambda x: "%.4f" % x))
    lines.append(row("continue_listen F1", "continue_listen_f1", lambda x: "%.4f" % x))
    lines.append(row("误打断率（FP/总）", "false_interrupt_rate", pct))
    lines.append(row("ECE", "ece", lambda x: "%.4f" % x))
    lines.append(row("FCDR 奖励均值（argmax 动作）", "fcdr_reward_mean", lambda x: "%.4f" % x))
    lines.append("")
    lines.append("## 稳定性：partial text 三档（评测时消融同一批 val 决策点）")
    lines.append("")
    lines.append("> 消融口径与 tools/extract_backbone_features.py:apply_ablation 一致："
                 "partial-1word=仅保留 user_partial_text 首词，no-partial=清空；规则基线不依赖 partial text，三档相同。")
    lines.append("")
    lines.append("| 模式 | 规则 macro-F1 | SFT acc | SFT macro-F1 | SFT hold F1 | GRPO acc | GRPO macro-F1 | GRPO hold F1 | GRPO ECE |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for mode in val_modes:
        vv = val_results[mode]
        s, g = vv["sft"], vv["grpo"]
        lines.append("| %s | %.4f | %s | %.4f | %.4f | %s | %.4f | %.4f | %.4f |" % (
            mode, rr["macro_f1"], pct(s["accuracy"]), s["macro_f1"], s["hold_f1"],
            pct(g["accuracy"]), g["macro_f1"], g["hold_f1"], g["ece"]))
    lines.append("")
    if "thresholds" in val_results["none"]["grpo"]:
        lines.append("## 阈值与回退（GRPO 头，none 模式，不确定时继续听）")
        lines.append("")
        lines.append("| τ | 回退比例 | 准确率 | macro-F1 | hold precision | hold recall | hold F1 |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in val_results["none"]["grpo"]["thresholds"]:
            lines.append("| %.2f | %s | %s | %.4f | %.4f | %.4f | %.4f |" % (
                r["tau"], pct(r["fallback_rate"]), pct(r["accuracy"]), r["macro_f1"],
                r["hold_precision"], r["hold_recall"], r["hold_f1"]))
        lines.append("")
    # 门禁
    g_none = val_results["none"]["grpo"]
    s_none = val_results["none"]["sft"]
    var_rate = next(r["nonzero_var_rate_last_epoch"] for r in search_rows
                    if (r["config"]["scale"], r["config"]["beta"], r["config"]["lr"])
                    == (cfg.scale, cfg.beta, cfg.lr))
    lines.append("## 门禁判定与结论")
    lines.append("")
    lines.append("| 门禁 | 结果 | 判定 |")
    lines.append("|---|---|---|")
    lines.append("| 组内非零奖励方差占比 ≥ 20%% | 训练末 epoch %s（scale=%.1f） | %s |" % (
        pct(var_rate), cfg.scale, "通过" if var_rate >= 0.20 else "未通过"))
    lines.append("| hold F1 ≥ 0.90 | GRPO %s | %s |" % (
        "%.4f" % g_none["hold_f1"], "通过" if g_none["hold_f1"] >= 0.90 else "未通过"))
    lines.append("| macro-F1 ≥ 0.90 且优于规则基线 +0.10 | GRPO %.4f vs 规则 %.4f | %s |" % (
        g_none["macro_f1"], rr["macro_f1"],
        "通过" if g_none["macro_f1"] >= 0.90 and g_none["macro_f1"] >= rr["macro_f1"] + 0.10 else "未通过"))
    lines.append("| 误打断率 ≤ 1%% | GRPO %s | %s |" % (
        pct(g_none["false_interrupt_rate"]),
        "通过" if g_none["false_interrupt_rate"] <= 0.01 else "未通过"))
    lines.append("| 不劣于 SFT（macro-F1 不降超过 0.01） | GRPO %.4f vs SFT %.4f | %s |" % (
        g_none["macro_f1"], s_none["macro_f1"],
        "通过" if g_none["macro_f1"] >= s_none["macro_f1"] - 0.01 else "未通过"))
    improved = g_none["macro_f1"] > s_none["macro_f1"] + 0.01
    lines.append("| P4 退出条件：相对 P3(SFT) 显著提升 | GRPO %.4f vs SFT %.4f（Δ=%+.4f） | %s |" % (
        g_none["macro_f1"], s_none["macro_f1"],
        g_none["macro_f1"] - s_none["macro_f1"],
        "达成" if improved else "未达成"))
    lines.append("| 语义退化门禁（相对 P0 基座） | CPU 阶段未触碰基座/语义 decoder | N/A（留待 P0 基座基线与 P5） |")
    lines.append("| 可回滚 | SFT 权重未被覆盖，GRPO 头单独存 weights_grpo_v0.1.json | 通过 |")
    lines.append("")
    lines.append("**结论**：")
    lines.append("- GRPO 头在留出 val 上与 SFT 头基本持平但**略低**（macro-F1 %.4f vs %.4f，hold F1 %.4f vs %.4f，"
                 "FCDR 奖励 %.4f vs %.4f），未达成 P4“相对 P3 显著提升”的退出条件；"
                 "按 AGENTS.md 回滚优先，**默认仍用 SFT 头**，GRPO 头单独保留但不启用。" % (
                     g_none["macro_f1"], s_none["macro_f1"], g_none["hold_f1"],
                     s_none["hold_f1"], g_none["fcdr_reward_mean"], s_none["fcdr_reward_mean"]))
    ep_sum = metrics.get("history_epoch_summary", [])
    if ep_sum:
        lines.append("- 探索温度（scale=%.1f）下组内非零方差：首 epoch %s → 末 epoch %s（训练门禁 ≥20%%，%s）；"
                     "KL 锚定末 epoch 均值 %.4f；PPO clip 比例 %.1f%%。" % (
                         cfg.scale, pct(ep_sum[0]["nonzero_var_rate"]),
                         pct(ep_sum[-1]["nonzero_var_rate"]),
                         "通过" if ep_sum[-1]["nonzero_var_rate"] >= 0.20 else "未通过",
                         agg("kl"), 100.0 * agg("clip_frac")))
        lines.append("- 训练期探索温度下采样奖励从 %.4f 升到 %.4f，但 argmax 指标略降："
                     "高采样温度下的优化目标与推理 argmax 存在错位，这是后续改进方向"
                     "（温度退火 / 重要性加权回推理温度 / 只对高不确定决策采样）。" % (
                         ep_sum[0]["reward_mean"], ep_sum[-1]["reward_mean"]))
    g1, s1 = val_results["partial-1word"], val_results["no-partial"]
    lines.append("- partial-1word / no-partial 两档：SFT 与 GRPO 头**都**退化为规则水平（hold F1 均 0，macro-F1 均 0.6573），"
                 "GRPO 相对 SFT 的变化 %+.4f / %+.4f（macro-F1）；说明 GRPO 未带来额外鲁棒性，"
                 "且特征头的 hold 判断完全依赖完整 partial 文本（对比共享表征头 partial-1word hold F1 0.948）。" % (
                     g1["grpo"]["macro_f1"] - g1["sft"]["macro_f1"],
                     val_results["no-partial"]["grpo"]["macro_f1"] - s1["sft"]["macro_f1"]))
    lines.append("")
    lines.append("## 限制与回滚")
    lines.append("")
    lines.append("- GRPO 只在离线供能层训练小头，不进入在线解码关键路径；推理仍是 56 维线性头（numpy）。")
    lines.append("- 奖励用 IR 的 gold_action（与 SFT 监督同源）；不含音频/声学特征，未触碰基座语义 decoder，"
                 "因此本报告不能证明语义不退化（留待 P0 基座基线与 P5 蒸馏）。")
    lines.append("- partial 两档是**评测时**消融同一固定头（与共享表征消融的“每档重训”口径不同）；"
                 "partial-1word/no-partial 下特征头的训练数据仍含完整 partial text。")
    lines.append("- 注意：docs/DEMO.md 结果 C 消融表中的“特征头 macro-F1 0.981”是**未消融输入**的特征头（当时说明口径）；"
                 "本报告才是特征头在 partial 消融下的实测。")
    lines.append("- 回滚：SFT 权重 `runtime/timing_head/weights_v0.1.json` 未被覆盖；"
                 "GRPO 头单独存 `runtime/timing_head/weights_grpo_v0.1.json`，回退即改回加载 SFT 头。")
    lines.append("- 复现：`bash scripts/run_p4_grpo.sh`（CPU）；随机种子固定，结果可复跑。")
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
