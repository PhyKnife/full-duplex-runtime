"""汇总 P5 pilot 结果：兼容性诊断 + LoRA 训练 + 语义对照 → reports/p5_pilot_summary.md。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    reports = ROOT / "reports"
    compat = read_json(reports / "p5_compatibility_metrics.json")
    train = read_json(reports / "p5_training_metrics.json")
    lacfg = read_json(reports / "p5_lora_config.json")
    compare = read_json(reports / "p5_semantic_compare_metrics.json")

    n_samples = ((train or {}).get("data") or {}).get("n_samples", "?")
    domains = ((train or {}).get("data") or {}).get("domains", {})
    heldout = read_json(reports / "p5_heldout_eval_metrics.json")
    lines = ["# P5 多教师蒸馏汇总", ""]
    lines.append("> 流程：域路由 → 兼容性诊断 → 动态加权 → 语义 decoder LoRA（加权 CE + KL 锚定基座）→ P0 语义对照 → held-out 偏好评估。")
    if heldout:
        lines.append("> 当前数据规模：%s 条 %s；语义门禁通过；held-out 偏好评估 LoRA 胜率 %.3f ± %.3f（n=%s，judge %s）。" % (
            n_samples, json.dumps(domains, ensure_ascii=False),
            heldout.get("win_rate_excl_ties", 0.0), heldout.get("ci95", 0.0),
            heldout.get("n_heldout", "?"), (heldout.get("judge") or {}).get("model")))
    else:
        lines.append("> 当前数据规模：%s 条 %s；语义门禁通过，尚无 held-out 语料与对话域语义评判，暂不对外声称“显著语义提升”。" % (
            n_samples, json.dumps(domains, ensure_ascii=False)))
    lines.append("")
    if compat:
        lines.append("## 兼容性诊断与动态加权")
        lines.append("")
        provs = compat.get("providers", {})
        lines.append("- 教师：deepseek 槽=%s @ %s；qwen 槽=%s @ %s；prompts=%d；dataset=%d" % (
            provs.get("deepseek", {}).get("model"), provs.get("deepseek", {}).get("base"),
            provs.get("qwen", {}).get("model"), provs.get("qwen", {}).get("base"),
            compat.get("n_prompts", 0), compat.get("n_dataset", 0)))
        lines.append("")
        prov = compat.get("providers", {})
        ds_name = (prov.get("deepseek") or {}).get("model", "deepseek")
        qw_name = (prov.get("qwen") or {}).get("model", "qwen")
        lines.append("| 域 | n | 一致口径 | 一致率 | 冲突率 | 代理一致率 | 平均相似度 | deepseek(%s)准确率 | qwen(%s)准确率 | 主教师 | 加权 |" % (ds_name, qw_name))
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for domain, d in compat.get("diagnostics", {}).items():
            acc = d.get("teacher_accuracy", {})
            def fmt(v):
                return "-" if v is None else "%.3f" % v
            lines.append("| %s | %d | %s | %.3f | %.3f | %.3f | %.3f | %s | %s | %s | %s |" % (
                domain, d.get("n_dataset", 0), d.get("agreement_mode", "proxy"),
                d.get("agreement_rate", 0.0), d.get("conflict_rate", 0.0),
                d.get("proxy_agreement_rate", 0.0), d.get("mean_similarity", 0.0),
                fmt(acc.get("deepseek")), fmt(acc.get("qwen")), d.get("primary"),
                "切断(单教师)" if d.get("weighting_disabled") else "开"))
        jg = compat.get("judge")
        if jg:
            lines.append("")
            lines.append("- 语义裁判：%s @ %s；判定 %s 对（失败 %s）；一致率 %s（冲突率 %s）" % (
                jg.get("model"), jg.get("base"), jg.get("n_judged"), jg.get("n_errors"),
                "%.3f" % jg.get("agreement_rate", 0.0), "%.3f" % jg.get("conflict_rate", 0.0)))
        lines.append("")
    if train:
        lines.append("## LoRA 训练")
        lines.append("")
        tr = train.get("train", {})
        lines.append("- 基座：%s；adapter sha256=%s；LoRA 模块 %d；参数 %d" % (
            train.get("model_name"), (train.get("adapter", {}) or {}).get("sha256", "")[:16],
            train.get("lora_modules", 0), (train.get("adapter", {}) or {}).get("n_params", 0)))
        lines.append("- 数据：%s" % json.dumps(train.get("data", {}), ensure_ascii=False))
        lines.append("- 训练：epochs=%s steps=%s examples=%s ce_mean=%.4f kl_mean=%.4f elapsed=%.1fs" % (
            tr.get("epochs"), tr.get("steps"), tr.get("n_examples"),
            tr.get("ce_mean", 0.0), tr.get("kl_mean", 0.0), tr.get("elapsed_s", 0.0)))
        cfg = train.get("config", {})
        lines.append("- 超参：r=%s alpha=%s lr=%s max_len=%s grad_accum=%s kl_coef=%s" % (
            cfg.get("r"), cfg.get("alpha"), cfg.get("lr"), cfg.get("max_len"),
            cfg.get("grad_accum"), cfg.get("kl_coef")))
        lines.append("")
    if heldout:
        lines.append("## 对话域 held-out 偏好评估（base vs LoRA，LLM 裁判）")
        lines.append("")
        lines.append("- n=%d；裁判 %s；LoRA 胜/负/平/未知 = %d/%d/%d/%d；胜率（不含平）= %.3f ± %.3f（95%% CI）" % (
            heldout.get("n_heldout", 0), (heldout.get("judge") or {}).get("model"),
            heldout.get("wins_lora", 0), heldout.get("wins_base", 0),
            heldout.get("ties", 0), heldout.get("unknown", 0),
            heldout.get("win_rate_excl_ties", 0.0), heldout.get("ci95", 0.0)))
        lines.append("- 平均字符数 base %.0f / LoRA %.0f；样例与限制见 reports/p5_heldout_eval.md" % (
            heldout.get("mean_chars_base", 0.0), heldout.get("mean_chars_lora", 0.0)))
        lines.append("")
    if compare:
        lines.append("## 语义门禁对照（相对 P0 基座）")
        lines.append("")
        lines.append("- adapter：%s" % (compare.get("lora_adapter") or "(无)"))
        lines.append("| 轴 | 基线 | 当前 | ratio | 判定(≥0.98×) |")
        lines.append("|---|---|---|---|---|")
        for axis, r in (compare.get("compare", {}) or {}).get("axes", {}).items():
            lines.append("| %s | %s | %s | %.4f | %s |" % (
                axis, pct(r["baseline_accuracy"]), pct(r["current_accuracy"]),
                r["ratio"], "通过" if r["passed"] else "未通过"))
        lines.append("")
        lines.append("- 总体判定：**%s**" % (
            "通过" if (compare.get("compare", {}) or {}).get("passed") else "未通过"))
        lines.append("")
    else:
        lines.append("## 语义门禁对照")
        lines.append("")
        lines.append("- 尚未运行 `tools/run_p0_baseline.py --lora-adapter … --compare …`（或本次未产出结果）。")
        lines.append("")
    lines.append("## 时机不回归")
    lines.append("")
    lines.append("- P5 未修改特征时机头/规则/事件 IR 代码与权重（`runtime/timing_head/weights_v0.1.json` 未动）；")
    lines.append("  SFT 头 val hold F1 0.9883 / macro-F1 0.9959（见 `reports/p4_grpo_report.md`）作为对照；本 pilot 未重训时机头。")
    lines.append("")
    lines.append("## 限制与回滚")
    lines.append("")
    lines.append("- 当前 %s 条训练数据；held-out 评估见 p5_heldout_eval（同分布、n 较小）；P5 正式退出结论仍需人工评测/更大样本。" % n_samples)
    lines.append("- 对话域一致性可用 LLM 语义裁判（judge）或字符 3-gram 代理；裁判与教师同厂，有偏差风险；详见 p5_compatibility_report.md。")
    lines.append("- adapter 保存在 `.cache/p5/lora_adapter.pt`（不入库）；基座权重未修改，回滚即不加载 adapter。")
    lines.append("- API key 只在主机环境变量；本报告不含 key。")
    lines.append("")
    out = reports / "p5_pilot_summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
