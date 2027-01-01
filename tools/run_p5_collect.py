"""P5：调用两位教师（DeepSeek + Qwen/DashScope，OpenAI 兼容）→ 兼容性诊断 → 动态加权 → 训练数据集。

安全：API key 只从环境变量读取（DEEPSEEK_API_KEY / DASHSCOPE_API_KEY），不打印、不落盘。
用法（主机上）：
  export DEEPSEEK_API_KEY=...   # 用 read -s 输入，不要发到对话
  export DASHSCOPE_API_KEY=...
  PYTHONPATH=.cache/vendor python3 tools/run_p5_collect.py --concurrency 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train.p5.diagnose import build_dataset  # noqa: E402
from train.p5.judge import AGREE_TEMPLATE, JudgeClient  # noqa: E402
from train.p5.prompts import prompt_hash  # noqa: E402
from train.p5.teacher_api import (  # noqa: E402
    DEFAULT_DEEPSEEK_BASE,
    DEFAULT_QWEN_BASE,
    TeacherError,
    call_teacher,
    record_matches_provider,
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_report(path: Path, prompts: list[dict], diagnostics: dict, records: list[dict],
                 providers: dict, args, judge_info: dict | None = None) -> None:
    lines = ["# P5 兼容性诊断与动态加权（pilot）", ""]
    lines.append("> 流程：域路由 → 兼容性诊断 → 逐样本动态加权；多教师禁止简单平均；推理期不调用教师。")
    lines.append("")
    lines.append("## 配置")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 教师模型 | deepseek 槽=%s；qwen 槽=%s（槽名仅为标签，实际以模型/端点为准） |" % (
        providers["deepseek"]["model"], providers["qwen"]["model"]))
    lines.append("| 教师端点 | deepseek=%s；qwen=%s |" % (
        providers["deepseek"]["base"], providers["qwen"]["base"]))
    lines.append("| 路由（主教师） | dialogue=%s；knowledge=%s；math=%s |" % (
        args.primary_dialogue, args.primary_knowledge, args.primary_math))
    lines.append("| 一致阈值 | dialogue 相似度 ≥ %.2f；knowledge 选项字母一致；math 最终数字一致 |" % args.conflict_threshold)
    lines.append("| 冲突权重 | %.2f；冲突率 > %.2f 时切断加权（单教师） |" % (
        args.conflict_weight, args.max_conflict_rate))
    lines.append("| prompt 数 | %d |" % len(prompts))
    lines.append("")
    # 调用统计
    ok = [r for r in records if not r.get("error")]
    err = [r for r in records if r.get("error")]
    usage: dict[str, dict[str, int]] = {}
    for r in ok:
        u = r.get("usage") or {}
        d = usage.setdefault(r["teacher"], {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
        d["calls"] += 1
        d["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        d["completion_tokens"] += int(u.get("completion_tokens") or 0)
    lines.append("## 调用统计")
    lines.append("")
    lines.append("| 教师 | 成功调用 | prompt tokens | completion tokens |")
    lines.append("|---|---|---|---|")
    for t in ("deepseek", "qwen"):
        d = usage.get(t, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        lines.append("| %s | %d | %d | %d |" % (t, d["calls"], d["prompt_tokens"], d["completion_tokens"]))
    lines.append("")
    if err:
        lines.append("- 失败调用 %d 次（重试后仍失败，已记录到 teacher_responses.jsonl 的 error 字段）。" % len(err))
        lines.append("")
    if judge_info:
        lines.append("## 语义裁判（对话域兼容性）")
        lines.append("")
        lines.append("- 裁判：%s @ %s；模板 %s；判定对数 %d（失败 %d）；一致率 %.3f（冲突率 %.3f）" % (
            judge_info.get("model"), judge_info.get("base"), judge_info.get("template"),
            judge_info.get("n_judged", 0), judge_info.get("n_errors", 0),
            judge_info.get("agreement_rate", 0.0), judge_info.get("conflict_rate", 0.0)))
        lines.append("- 裁判仅用于离线评估；默认 qwen3.8-flash 与 Qwen 教师同厂（有偏差风险，可设 P5_JUDGE_MODEL / P5_JUDGE_BASE 更换）。")
        lines.append("- 对话域一致率用裁判判定；字符 3-gram 代理一致率保留在表中作对照。")
        lines.append("")
    # 诊断表
    lines.append("## 兼容性诊断")
    lines.append("")
    h_a = "deepseek(%s)" % providers["deepseek"]["model"]
    h_b = "qwen(%s)" % providers["qwen"]["model"]
    lines.append("| 域 | n | 双答 | 一致口径 | 一致率 | 冲突率 | 代理一致率 | 平均相似度 | %s 准确率 | %s 准确率 | 主教师 | 主教师相对权重 | 加权 |" % (h_a, h_b))
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for domain, d in diagnostics.items():
        acc = d.get("teacher_accuracy", {})
        def fmt_acc(v):
            return "-" if v is None else "%.3f" % v
        lines.append("| %s | %d | %d | %s | %.3f | %.3f | %.3f | %.3f | %s | %s | %s | %.3f | %s |" % (
            domain, d["n_dataset"], d["n_both_answered"], d.get("agreement_mode", "proxy"),
            d["agreement_rate"], d["conflict_rate"], d.get("proxy_agreement_rate", 0.0),
            d["mean_similarity"],
            fmt_acc(acc.get("deepseek")), fmt_acc(acc.get("qwen")),
            d["primary"], d["primary_rel_weight"],
            "切断(单教师)" if d["weighting_disabled"] else "开"))
    lines.append("")
    lines.append("## 动态加权")
    lines.append("")
    lines.append("| 域 | 样本数 | 权重均值 | 最小 | 最大 | 主教师失败回退数 | 跳过 |")
    lines.append("|---|---|---|---|---|---|---|")
    for domain, d in diagnostics.items():
        lines.append("| %s | %d | %.3f | %.3f | %.3f | %d | %d |" % (
            domain, d["n_dataset"], d["weight_mean"], d["weight_min"],
            d["weight_max"], d["n_fallback"], d["n_skipped"]))
    lines.append("")
    # 冲突样例
    any_ex = False
    for domain, d in diagnostics.items():
        ex = d.get("conflict_examples") or []
        if ex:
            any_ex = True
    if any_ex:
        lines.append("## 冲突样例（截断到 200 字）")
        lines.append("")
        for domain, d in diagnostics.items():
            for ex in (d.get("conflict_examples") or [])[:2]:
                lines.append("- [%s] %s" % (domain, ex["prompt_id"]))
                lines.append("  - 主教师：%s" % ex["primary"].replace("\n", " "))
                lines.append("  - 副教师：%s" % ex["secondary"].replace("\n", " "))
        lines.append("")
    lines.append("## 说明与限制")
    lines.append("")
    if judge_info:
        lines.append("- 对话域一致率由 LLM 语义裁判判定（有裁判偏差风险；同厂模型）；代理 3-gram 相似度仅作对照列。knowledge/math 用 gold 更可靠。")
    else:
        lines.append("- 对话域“一致”用字符 3-gram Jaccard 相似度代理，不是语义/事实正确性判定；knowledge/math 用 gold 更可靠。")
    lines.append("- 路由按域固定主教师；诊断结果只用于动态加权/回退，不在本轮自动改路由。")
    lines.append("- 训练样本 = 路由主教师回复；权重归一化到域内均值 1；主教师缺失时回退副教师并降权。")
    lines.append("- 数据不入库；API 只走官方标准路由；key 不落盘。")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P5 双教师采集 + 兼容性诊断 + 动态加权")
    ap.add_argument("--prompts", default=str(ROOT / ".cache" / "p5" / "prompts.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / ".cache" / "p5"))
    ap.add_argument("--dataset", default="", help="默认 <out-dir>/dataset.jsonl")
    ap.add_argument("--report", default=str(ROOT / "reports" / "p5_compatibility_report.md"))
    ap.add_argument("--metrics", default=str(ROOT / "reports" / "p5_compatibility_metrics.json"))
    ap.add_argument("--deepseek-base", default=os.environ.get("P5_DEEPSEEK_BASE", DEFAULT_DEEPSEEK_BASE))
    ap.add_argument("--deepseek-model", default=os.environ.get("P5_DEEPSEEK_MODEL", "deepseek-chat"))
    ap.add_argument("--deepseek-key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--qwen-base", default=os.environ.get("P5_QWEN_BASE", DEFAULT_QWEN_BASE))
    ap.add_argument("--qwen-model", default=os.environ.get("P5_QWEN_MODEL", "qwen3.8-max"))
    ap.add_argument("--qwen-key-env", default="DASHSCOPE_API_KEY")
    ap.add_argument("--judge-dialogue", action="store_true",
                    help="对话域一致率改用 LLM 语义裁判（覆盖 3-gram 代理；复用已缓存教师响应）")
    ap.add_argument("--judge-base", default=os.environ.get(
        "P5_JUDGE_BASE", os.environ.get("P5_QWEN_BASE", DEFAULT_QWEN_BASE)))
    ap.add_argument("--judge-model", default=os.environ.get("P5_JUDGE_MODEL", "qwen3.8-flash"))
    ap.add_argument("--judge-key-env", default=os.environ.get("P5_JUDGE_KEY_ENV", "DASHSCOPE_API_KEY"))
    ap.add_argument("--judge-max-tokens", type=int, default=200)
    ap.add_argument("--judge-cache", default=str(ROOT / ".cache" / "p5" / "judge_cache.jsonl"))
    ap.add_argument("--judge-concurrency", type=int, default=4)
    ap.add_argument("--primary-dialogue", default="deepseek")
    ap.add_argument("--primary-knowledge", default="qwen")
    ap.add_argument("--primary-math", default="qwen")
    ap.add_argument("--conflict-threshold", type=float, default=0.30)
    ap.add_argument("--conflict-weight", type=float, default=0.5)
    ap.add_argument("--max-conflict-rate", type=float, default=0.50)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args(argv)

    t0 = time.time()
    prompts_path = Path(args.prompts)
    if not prompts_path.exists():
        raise SystemExit("缺少 prompts：%s（先运行 tools/run_p5_build_prompts.py）" % prompts_path)
    prompts = load_jsonl(prompts_path)
    if not prompts:
        raise SystemExit("prompts 为空：" + str(prompts_path))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "teacher_responses.jsonl"
    dataset_path = Path(args.dataset) if args.dataset else out_dir / "dataset.jsonl"

    providers = {
        "deepseek": {
            "base": args.deepseek_base, "model": args.deepseek_model,
            "key": os.environ.get(args.deepseek_key_env, ""),
            "key_env": args.deepseek_key_env,
        },
        "qwen": {
            "base": args.qwen_base, "model": args.qwen_model,
            "key": os.environ.get(args.qwen_key_env, ""),
            "key_env": args.qwen_key_env,
        },
    }
    missing = [v["key_env"] for v in providers.values() if not v["key"]]
    if missing:
        print("缺少 API key 环境变量：%s（在主机终端 export；不要写入仓库/对话）" % ", ".join(missing),
              file=sys.stderr)
        return 2

    # 已有缓存：按 prompt 内容哈希匹配（旧缓存无 prompt_hash 则忽略，避免扩量后错配）
    hashes = {p["prompt_id"]: prompt_hash(p) for p in prompts}
    cached: dict[tuple[str, str], dict] = {}
    for rec in load_jsonl(cache_path):
        ph = rec.get("prompt_hash")
        teacher = rec.get("teacher")
        if not ph or teacher not in providers:
            continue
        if not record_matches_provider(rec, providers[teacher]):
            continue  # 模型或端点变了就重查
        cached[(ph, teacher)] = rec
    print("已缓存成功响应 %d 条（按内容哈希）；prompts=%d" % (len(cached), len(prompts)), flush=True)

    tasks = []
    for p in prompts:
        ph = hashes[p["prompt_id"]]
        for teacher in ("deepseek", "qwen"):
            if (ph, teacher) not in cached:
                tasks.append((p, teacher))
    print("待调用 %d 次（并发出 %d）" % (len(tasks), args.concurrency), flush=True)

    lock = threading.Lock()

    def run_one(p: dict, teacher: str) -> dict:
        prov = providers[teacher]
        rec = {
            "prompt_id": p["prompt_id"], "prompt_hash": prompt_hash(p),
            "domain": p.get("domain"), "teacher": teacher,
            "model": prov["model"], "base_url": prov["base"],
            "temperature": args.temperature, "max_tokens": args.max_tokens,
        }
        try:
            res = call_teacher(
                prov["base"], prov["key"], prov["model"], p["messages"],
                temperature=args.temperature, max_tokens=args.max_tokens,
                timeout=args.timeout, retries=args.retries,
            )
            rec.update({"content": res["content"], "usage": res["usage"],
                        "latency_ms": res["latency_ms"], "attempts": res["attempts"],
                        "error": None})
        except Exception as exc:
            rec.update({"content": "", "usage": {}, "latency_ms": None,
                        "error": str(TeacherError(str(exc)))[:500], "attempts": args.retries})
        return rec

    done = 0
    if tasks:
        with open(cache_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(run_one, p, t): (p["prompt_id"], t) for p, t in tasks}
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    if not rec.get("error"):
                        cached[(rec["prompt_hash"], rec["teacher"])] = rec
                    done += 1
                if done % 20 == 0 or done == len(tasks):
                    print("  调用进度 %d/%d" % (done, len(tasks)), flush=True)

    # 重新读取完整缓存（含历史）用于诊断；只取与当前 prompt 内容哈希匹配的记录
    hash_to_pid = {v: k for k, v in hashes.items()}
    responses: dict[tuple[str, str], dict] = {}
    all_records = load_jsonl(cache_path)
    current_records: list[dict] = []
    for rec in all_records:
        teacher = rec.get("teacher")
        if teacher not in providers or not record_matches_provider(rec, providers[teacher]):
            continue
        ph = rec.get("prompt_hash")
        if not ph or ph not in hash_to_pid:
            continue
        current_records.append(rec)
        responses[(hash_to_pid[ph], teacher)] = rec

    primary = {
        "dialogue": args.primary_dialogue,
        "knowledge": args.primary_knowledge,
        "math": args.primary_math,
    }
    dialogue_agreement = None
    judge_info = None
    if args.judge_dialogue:
        judge_key = os.environ.get(args.judge_key_env, "")
        if not judge_key:
            print("缺少裁判 key 环境变量：%s" % args.judge_key_env, file=sys.stderr)
            return 2
        judge = JudgeClient(
            args.judge_base, judge_key, args.judge_model,
            cache_path=args.judge_cache, max_tokens=args.judge_max_tokens,
        )
        dialogue_agreement = {}
        n_judged = n_judge_err = 0
        pairs = []
        for p in prompts:
            if p.get("domain") != "dialogue":
                continue
            pid = p["prompt_id"]
            r1 = responses.get((pid, "deepseek"))
            r2 = responses.get((pid, "qwen"))
            if not r1 or not r2:
                continue
            user_text = next(
                (m.get("content", "") for m in reversed(p.get("messages", []))
                 if m.get("role") == "user"), "")
            pairs.append((pid, user_text, r1["content"], r2["content"]))
        print("教师调用完成；语义裁判待判定 %d 对（并发 %d，judge=%s @ %s）" % (
            len(pairs), args.judge_concurrency, args.judge_model, args.judge_base), flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.judge_concurrency)) as jex:
            futs = {jex.submit(judge.semantic_agreement, u, a, b): pid
                    for pid, u, a, b in pairs}
            for fut in as_completed(futs):
                pid = futs[fut]
                try:
                    out = fut.result()
                except Exception as exc:
                    out = {"agree": None, "error": str(exc)[:200]}
                if out.get("agree") is None:
                    n_judge_err += 1
                else:
                    dialogue_agreement[pid] = bool(out["agree"])
                    n_judged += 1
                done += 1
                if done % 20 == 0 or done == len(pairs):
                    print("  裁判进度 %d/%d（一致 %d，失败 %d）" % (
                        done, len(pairs), n_judged, n_judge_err), flush=True)
        vals = list(dialogue_agreement.values())
        rate = (sum(1 for v in vals if v) / len(vals)) if vals else 0.0
        judge_info = {
            "model": args.judge_model, "base": args.judge_base, "template": AGREE_TEMPLATE,
            "n_judged": n_judged, "n_errors": n_judge_err,
            "agreement_rate": rate, "conflict_rate": 1.0 - rate,
        }
        print("judge dialogue: judged=%d errors=%d agreement=%.3f" % (
            n_judged, n_judge_err, rate), flush=True)
    dataset, diagnostics = build_dataset(
        prompts, responses, primary_by_domain=primary,
        conflict_threshold=args.conflict_threshold,
        conflict_weight=args.conflict_weight,
        max_conflict_rate=args.max_conflict_rate,
        dialogue_agreement=dialogue_agreement,
    )
    with open(dataset_path, "w", encoding="utf-8") as fh:
        for item in dataset:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    metrics = {
        "suite": "p5-compat-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "providers": {
            t: {"model": v["model"], "base": v["base"]} for t, v in providers.items()
        },
        "routing": primary,
        "thresholds": {
            "conflict_threshold": args.conflict_threshold,
            "conflict_weight": args.conflict_weight,
            "max_conflict_rate": args.max_conflict_rate,
        },
        "n_prompts": len(prompts),
        "n_dataset": len(dataset),
        "judge": judge_info,
        "diagnostics": diagnostics,
        "elapsed_s": time.time() - t0,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    # 报告需要全部调用记录
    write_report(Path(args.report), prompts, diagnostics, current_records, providers, args,
                 judge_info=judge_info)
    print("dataset ->", dataset_path)
    print("report ->", args.report)
    print("metrics ->", args.metrics)
    for domain, d in diagnostics.items():
        print("%-9s n=%d agree=%.3f conflict=%.3f primary=%s weighting=%s" % (
            domain, d["n_dataset"], d["agreement_rate"], d["conflict_rate"],
            d["primary"], "disabled" if d["weighting_disabled"] else "on"))
    print("elapsed %.1fs" % metrics["elapsed_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
