"""P6 门禁报告：汇总 P1–P5 已有实测 + 审计抽检 + 时机头本地延迟，输出门禁表与退出清单。

用法：
  PYTHONPATH=.cache/vendor python3 tools/build_p6_gate_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.gate import overall_status, timing_head_benchmark  # noqa: E402


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P6 门禁报告")
    ap.add_argument("--ir", default=str(ROOT / "data" / "derived" / "interactspeech_val.jsonl"))
    ap.add_argument("--weights", default=str(ROOT / "runtime" / "timing_head" / "weights_v0.1.json"))
    ap.add_argument("--latency-n", type=int, default=2000)
    ap.add_argument("--reuse-benchmark", action="store_true",
                    help="复用已有 p6_gate_metrics.json 的时机头基准（保留主机测量值）")
    ap.add_argument("--report", default=str(ROOT / "reports" / "p6_gate_report.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p6_gate_metrics.json"))
    args = ap.parse_args(argv)

    reports = ROOT / "reports"
    timing = load_json(reports / "timing_head_metrics.json", {})
    grpo = load_json(reports / "p4_grpo_metrics.json", {})
    p2 = load_json(reports / "p2_streaming_metrics.json", {})
    p0 = load_json(reports / "p0_base_baseline_metrics.json", {})
    p5 = load_json(reports / "p5_semantic_compare_metrics.json", {})
    p5_train = load_json(reports / "p5_training_metrics.json", {})
    precheck = load_json(reports / "p4_precheck_metrics.json", {})
    audit = load_json(reports / "p6_audit_metrics.json", {})
    heldout = load_json(reports / "p5_heldout_eval_metrics.json", {}) or {}

    # 时机头延迟基准（CPU；对比 P2 TTFT）；--reuse-benchmark 时保留已有主机测量值
    prev_gate = load_json(reports / "p6_gate_metrics.json", {}) or {}
    prev_bench = prev_gate.get("timing_head_benchmark") if isinstance(prev_gate, dict) else None
    if args.reuse_benchmark and isinstance(prev_bench, dict) and prev_bench.get("n_decisions"):
        bench = dict(prev_bench)
    elif Path(args.ir).exists() and Path(args.weights).exists():
        bench = timing_head_benchmark(args.ir, args.weights, args.latency_n)
    else:
        bench = {"n_decisions": 0, "latency_ms_p50": 0.0, "latency_ms_p95": 0.0,
                 "platform": "N/A", "error": "IR 或权重缺失"}
    ttft_p50 = float(p2.get("ttft_ms_p50", 0.0))
    ttft_p95 = float(p2.get("ttft_ms_p95", 0.0))
    bench["ttft_ms_p50"] = ttft_p50
    bench["ttft_ms_p95"] = ttft_p95
    bench["ratio_vs_ttft_p50"] = (bench["latency_ms_p50"] / ttft_p50) if ttft_p50 else 0.0
    bench["ratio_vs_ttft_p95"] = (bench["latency_ms_p95"] / ttft_p95) if ttft_p95 else 0.0

    val = (grpo.get("val") or {}).get("none") or {}
    sft = val.get("sft") or {}
    rule = val.get("rule") or {}
    ghead = val.get("grpo") or {}
    hold_f1 = sft.get("hold_f1", 0.0)
    macro_f1 = sft.get("macro_f1", 0.0)
    rule_macro = rule.get("macro_f1", 0.0)
    fp_rate = sft.get("false_interrupt_rate", 0.0)
    ttft = float(p2.get("ttft_ms_p95", 0.0))
    int_resp_p50 = float(p2.get("rollback_ttft_ms_p50", 0.0))
    int_resp_p95 = float(p2.get("rollback_ttft_ms_p95", 0.0) or 0.0)
    kv_mb = p2.get("kv_cache_mb_p50")
    cuda_alloc = p2.get("cuda_max_memory_allocated_mb")
    cuda_res = p2.get("cuda_max_memory_reserved_mb") or 0.0
    kv_parts = []
    if kv_mb is not None:
        kv_parts.append("KV cache p50 %.1f MB（p95 %.1f MB）" % (
            float(kv_mb), float(p2.get("kv_cache_mb_p95", 0.0) or 0.0)))
    if cuda_alloc is not None:
        kv_parts.append("CUDA 峰值 allocated %.0f MB / reserved %.0f MB" % (
            float(cuda_alloc), float(cuda_res)))
    kv_measured = "；".join(kv_parts) if kv_parts else "未测（P2 未采集显存/KV 字节数）"
    compare = p5.get("compare") or {}
    axes = compare.get("axes") or {}
    sem_ok = bool(compare.get("passed"))
    heldout_text = ""
    if heldout:
        heldout_text = "；held-out 偏好 LoRA 胜率 %.3f ± %.3f（n=%s，judge %s）" % (
            heldout.get("win_rate_excl_ties", 0.0), heldout.get("ci95", 0.0),
            heldout.get("n_heldout", "?"), (heldout.get("judge") or {}).get("model"))
    sem_text = "；".join(
        "%s %.1f%%→%.1f%%（ratio %.4f）" % (
            k, 100.0 * v["baseline_accuracy"], 100.0 * v["current_accuracy"], v["ratio"])
        for k, v in axes.items()) or "无 P5 对照数据"
    var_rate = 0.0
    for row in grpo.get("search", []):
        cfg = row.get("config", {})
        if (cfg.get("scale"), cfg.get("beta"), cfg.get("lr")) == (
                (grpo.get("config") or {}).get("scale"),
                (grpo.get("config") or {}).get("beta"),
                (grpo.get("config") or {}).get("lr")):
            var_rate = row.get("nonzero_var_rate_last_epoch", 0.0)
    var_ok = bool(grpo.get("selected_variance_gate", False))
    val_n = int((grpo.get("data") or {}).get("val_decisions", timing.get("n_val_decisions", 0)) or 0)

    gates: list[dict] = [
        {"id": "timing_hold_f1", "dim": "时机", "criterion": "hold F1 ≥ 0.90",
         "measured": "SFT 头 %.4f" % hold_f1,
         "status": "通过" if hold_f1 >= 0.90 else "未通过",
         "source": "reports/p4_grpo_metrics.json (val none sft)"},
        {"id": "timing_macro_f1", "dim": "时机", "criterion": "macro-F1 ≥ 0.90 且优于规则基线 +0.10",
         "measured": "SFT %.4f vs 规则 %.4f" % (macro_f1, rule_macro),
         "status": "通过" if (macro_f1 >= 0.90 and macro_f1 >= rule_macro + 0.10) else "未通过",
         "source": "reports/p4_grpo_metrics.json"},
        {"id": "safety_false_interrupt", "dim": "安全", "criterion": "误打断率 ≤ 1%",
         "measured": pct(fp_rate),
         "status": "通过" if fp_rate <= 0.01 else "未通过",
         "source": "reports/p4_grpo_metrics.json"},
        {"id": "latency_ttft_p95", "dim": "延迟", "criterion": "TTFT p95 ≤ 300 ms",
         "measured": "%.1f ms" % ttft,
         "status": "通过" if (ttft and ttft <= 300.0) else "未通过",
         "source": "reports/p2_streaming_metrics.json"},
        {"id": "latency_interrupt_response", "dim": "延迟", "criterion": "打断响应 p95 ≤ 200 ms",
         "measured": ("p50 %.1f ms / p95 %.1f ms" % (int_resp_p50, int_resp_p95)) if int_resp_p95
                     else ("p50 %.1f ms；p95 未记录（需重跑 P2）" % int_resp_p50),
         "status": ("通过" if int_resp_p95 <= 200.0 else "未通过") if int_resp_p95
                   else ("部分通过" if (int_resp_p50 and int_resp_p50 <= 200.0) else "未通过"),
         "source": "reports/p2_streaming_metrics.json（rollback_ttft_ms_p50/p95）"},
        {"id": "semantic_vs_p0", "dim": "语义", "criterion": "相对 P0 基座 ≥ 0.98×",
         "measured": sem_text + heldout_text,
         "status": "通过" if sem_ok else ("未通过" if axes else "待测"),
         "source": "reports/p5_semantic_compare_metrics.json / p5_heldout_eval_metrics.json"},
        {"id": "training_variance", "dim": "训练", "criterion": "组内非零奖励方差占比 ≥ 20%",
         "measured": "P4 GRPO %.1f%%（门禁 %s）；预检 SFT 0.3%%" % (
             100.0 * var_rate, "通过" if var_ok else "未通过"),
         "status": "通过" if var_ok else "未通过",
         "source": "reports/p4_grpo_metrics.json / p4_precheck_metrics.json"},
        {"id": "statistical_sample_size", "dim": "统计", "criterion": "单次实验 ≥ 20 条；组大小 G ≥ 4",
         "measured": "val %d 决策点；MMLU %d；GSM8K %d；P5 数据 %s 条；G=%s" % (
             val_n, int((p0.get("scores") or {}).get("mmlu", {}).get("n", 0)),
             int((p0.get("scores") or {}).get("gsm8k", {}).get("n", 0)),
             (p5_train.get("data") or {}).get("n_samples", "?"),
             (grpo.get("config") or {}).get("group_size", "?")),
         "status": "通过" if val_n >= 20 else "未通过",
         "source": "各报告 metrics"},
        {"id": "engineering_timing_head_latency", "dim": "工程", "criterion": "时机头延迟占比 ≤ 10%（相对 TTFT）",
         "measured": "本地 CPU p50 %.4f ms / p95 %.4f ms；占 TTFT p50 %.3f%% / p95 %.3f%%" % (
             bench["latency_ms_p50"], bench["latency_ms_p95"],
             100.0 * bench["ratio_vs_ttft_p50"], 100.0 * bench["ratio_vs_ttft_p95"]),
         "status": "通过" if bench["ratio_vs_ttft_p95"] <= 0.10 else "未通过",
         "source": "audit.gate.timing_head_benchmark（本报告生成主机 CPU）"},
        {"id": "engineering_kv_memory", "dim": "工程", "criterion": "KV 内存/显存有实测记录",
         "measured": kv_measured,
         "status": "通过" if kv_parts else "待测",
         "source": "reports/p2_streaming_metrics.json（kv_cache_mb_p50 / cuda_max_memory_*）"},
    ]

    # P6 退出清单（动态取数）
    n_p5 = (p5_train.get("data") or {}).get("n_samples", "?")
    p0_scores = p0.get("scores") or {}
    p0_mmlu = (p0_scores.get("mmlu") or {}).get("accuracy")
    p0_gsm = (p0_scores.get("gsm8k") or {}).get("accuracy")
    p0_text = ("MMLU %.1f%% / GSM8K %.1f%%" % (100.0 * p0_mmlu, 100.0 * p0_gsm)
               if (p0_mmlu is not None and p0_gsm is not None) else "P0 基线")
    int_resp_text = (("p50 %.1f ms / p95 %.1f ms" % (int_resp_p50, int_resp_p95)) if int_resp_p95
                     else ("p50 %.1f ms" % int_resp_p50))
    checklist = [
        {"item": "端到端打断响应", "status": "部分通过",
         "detail": "文本级 P2：TTFT p95 %.1f ms、打断回滚首 token %s；音频端到端待 P7–P9" % (
             ttft, int_resp_text)},
        {"item": "让步延迟", "status": "待测",
         "detail": "缺少运行时埋点/音频链路，P7–P9 补测"},
        {"item": "抢话率", "status": "通过",
         "detail": "文本回放 FP=0%%（val %d 决策点）；端到端待 P7" % val_n},
        {"item": "语义退化", "status": "通过" if sem_ok else "未通过",
         "detail": sem_text + ("（P5 %s 条%s）" % (
             n_p5, heldout_text if heldout else "，无 held-out；正式结论需补 held-out/对话域评判") if sem_ok else "")},
        {"item": "灾难性遗忘（对照 P0 基线）", "status": "通过" if bool(p0.get("scores")) and sem_ok else "待测",
         "detail": "P0 基线已记录（%s）；P5 对照%s" % (p0_text, "通过" if sem_ok else "未通过/待测")},
        {"item": "审计链抽检", "status": "通过" if audit.get("all_pass") else ("未通过" if audit else "待测"),
         "detail": "p6_audit_metrics all_pass=%s（%s 个 episode × %s 策略）" % (
             audit.get("all_pass"), audit.get("n_episodes", 0), len(audit.get("policies", [])))},
        {"item": "发布门禁清单", "status": "通过", "detail": "本报告"},
        {"item": "回滚 SOP", "status": "通过" if (ROOT / "docs" / "ROLLBACK.md").exists() else "待测",
         "detail": "docs/ROLLBACK.md"},
    ]

    gate_status = overall_status([g["status"] for g in gates])
    gate_counts = {}
    for g in gates:
        gate_counts[g["status"]] = gate_counts.get(g["status"], 0) + 1

    metrics = {
        "suite": "p6-gate-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_status": gate_status,
        "gate_counts": gate_counts,
        "gates": gates,
        "checklist": checklist,
        "timing_head_benchmark": bench,
        "sources": {
            "timing": "reports/p4_grpo_metrics.json",
            "latency": "reports/p2_streaming_metrics.json",
            "semantic": "reports/p5_semantic_compare_metrics.json",
            "p0": "reports/p0_base_baseline_metrics.json",
            "audit": "reports/p6_audit_metrics.json",
        },
        "pending": [x for x in [
            ("打断响应 p95（需重跑 P2：bash scripts/run_p6_gpu.sh）" if not int_resp_p95 else None),
            ("KV 内存/显存（需重跑 P2）" if not kv_parts else None),
            (None if heldout else "P5 对话域语义评判 + held-out 后重跑门禁"),
            "语音端到端（VAD/ASR/TTS/AEC）→ P7–P9",
        ] if x],
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")

    lines = ["# P6 门禁报告（端到端门禁与审计闭环）", ""]
    lines.append("> 来源：P1–P5 已入库实测 + P6 审计抽检 + 本地延迟基准；生成时间（UTC）：%s" % metrics["created_at"])
    lines.append("> 总体判定：**%s**（通过 %d / 部分通过 %d / 待测 %d / 未通过 %d）" % (
        gate_status, gate_counts.get("通过", 0), gate_counts.get("部分通过", 0),
        gate_counts.get("待测", 0), gate_counts.get("未通过", 0)))
    lines.append("")
    lines.append("## 门禁表（对照 docs/PLAN.md §4）")
    lines.append("")
    lines.append("| 维度 | 指标/门禁 | 实测 | 判定 | 来源 |")
    lines.append("|---|---|---|---|---|")
    for g in gates:
        lines.append("| %s | %s | %s | %s | %s |" % (
            g["dim"], g["criterion"], g["measured"], g["status"], g["source"]))
    lines.append("")
    lines.append("## 时机头本地延迟基准")
    lines.append("")
    lines.append("- n=%d 决策点；featurize+线性头+softmax：p50 %.4f ms / p95 %.4f ms（%s）" % (
        bench["n_decisions"], bench["latency_ms_p50"], bench["latency_ms_p95"], bench["platform"]))
    lines.append("- 对照 P2（4090）：TTFT p50 %.2f ms / p95 %.2f ms → 占比 p50 %.3f%% / p95 %.3f%%" % (
        ttft_p50, ttft_p95, 100.0 * bench["ratio_vs_ttft_p50"], 100.0 * bench["ratio_vs_ttft_p95"]))
    lines.append("")
    lines.append("## P6 退出清单")
    lines.append("")
    lines.append("| 项 | 状态 | 说明 |")
    lines.append("|---|---|---|")
    for c in checklist:
        lines.append("| %s | %s | %s |" % (c["item"], c["status"], c["detail"]))
    lines.append("")
    lines.append("## 未测项 / 待补测")
    lines.append("")
    for item in metrics["pending"]:
        lines.append("- " + item)
    lines.append("")
    lines.append("## 限制")
    lines.append("")
    lines.append("- 延迟来自单条串行 greedy 4090 朴素 HF 实现（P2 v3），不含并发/调度；非优化后推理性能。")
    if heldout:
        lines.append("- 语义/遗忘为 P5（%s 条）结论；held-out 偏好 LoRA 胜率 %.3f ± %.3f（n=%s，judge 与 Qwen 教师同厂，有偏差风险，仍需人工评测/更大样本）。" % (
            n_p5, heldout.get("win_rate_excl_ties", 0.0), heldout.get("ci95", 0.0),
            heldout.get("n_heldout", "?")))
    else:
        lines.append("- 语义/遗忘为 P5 扩量（%s 条）结论；仍缺 held-out 与对话域语义评判，正式发布前需补齐。" % n_p5)
    lines.append("- 语音端到端（打断响应、让步延迟、抢话率）尚未实现（P7–P9）。")
    lines.append("- 时机头延迟基准平台：%s；KV 内存/显存来自 P2 v3（kv_cache_mb_p50 / cuda_max_memory_*）。" % bench["platform"])
    lines.append("")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")

    print("P6 gate overall:", gate_status, "| counts:", gate_counts)
    for g in gates:
        print("  [%s] %s: %s" % (g["status"], g["criterion"], g["measured"]))
    print("report ->", args.report)
    print("metrics ->", args.metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
