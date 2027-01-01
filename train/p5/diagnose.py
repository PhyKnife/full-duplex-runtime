"""P5 兼容性诊断与动态加权（纯函数）。

流程：域路由（主教师）→ 兼容性诊断（一致率/相似度/gold 准确率）→ 逐样本动态加权。
"""
from __future__ import annotations

import re
from typing import Any

from tools.run_p0_baseline import extract_final_number, same_number

DEFAULT_PRIMARY = {"dialogue": "deepseek", "knowledge": "qwen", "math": "qwen"}
TEACHERS = ("deepseek", "qwen")


def normalize_text(text: str) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    s = normalize_text(text)
    if not s:
        return set()
    if len(s) < n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def similarity(a: str, b: str, n: int = 3) -> float:
    """字符 n-gram Jaccard（对中英文都适用）。"""
    sa, sb = char_ngrams(a, n), char_ngrams(b, n)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_letter(text: str) -> str | None:
    t = str(text or "")
    for pat in (
        r"(?i)answer\s*[:\-]?\s*\**\s*([ABCD])\b",
        r"\*\*\s*([ABCD])\s*\*\*",
        r"\b([ABCD])\b",
    ):
        m = re.search(pat, t)
        if m:
            return m.group(1).upper()
    return None


def agreement(domain: str, a: str, b: str, threshold: float = 0.30) -> bool:
    """两位教师是否一致（knowledge/math 用答案一致；dialogue 用字符 3-gram 相似度）。"""
    if domain == "knowledge":
        la, lb = extract_letter(a), extract_letter(b)
        if la and lb:
            return la == lb
    elif domain == "math":
        na, nb = extract_final_number(a), extract_final_number(b)
        if na is not None and nb is not None:
            return same_number(na, nb)
    elif domain == "dialogue":
        return similarity(a, b) >= threshold
    # knowledge/math 答案抽取失败时退化为相似度代理
    return similarity(a, b) >= threshold


def teacher_correct(domain: str, content: str, gold: Any) -> bool | None:
    if gold is None:
        return None
    if domain == "knowledge":
        return extract_letter(content) == str(gold).strip().upper()
    if domain == "math":
        return same_number(extract_final_number(content), str(gold).strip())
    return None


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def build_dataset(
    prompts: list[dict[str, Any]],
    responses: dict[tuple[str, str], dict[str, Any]],
    primary_by_domain: dict[str, str] | None = None,
    teachers: tuple[str, ...] = TEACHERS,
    conflict_threshold: float = 0.30,
    conflict_weight: float = 0.5,
    max_conflict_rate: float = 0.50,
    dialogue_agreement: dict[str, bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按域路由 + 诊断 + 动态加权，返回训练样本与诊断信息。

    responses[(prompt_id, teacher)] = {"content": "...", ...}（只放成功响应）。
    dialogue_agreement：可选，prompt_id → 语义裁判的一致判定；提供时覆盖对话域的
    字符 3-gram 代理判定（代理一致率仍会在 diagnostics.proxy_agreement_rate 记录）。
    """
    primary_by_domain = dict(DEFAULT_PRIMARY if primary_by_domain is None else primary_by_domain)
    dataset: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    domains = sorted({p.get("domain", "") for p in prompts})
    for domain in domains:
        plist = [p for p in prompts if p.get("domain") == domain]
        primary = primary_by_domain.get(domain, teachers[0])
        secondary = next((t for t in teachers if t != primary), None)
        texts: list[dict[str, Any]] = []
        skipped = 0
        for p in plist:
            pid = p["prompt_id"]
            rec = {}
            for t in teachers:
                r = responses.get((pid, t))
                if r and isinstance(r.get("content"), str) and r["content"].strip():
                    rec[t] = r["content"].strip()
            if not rec:
                skipped += 1
                continue
            chosen_teacher = primary if primary in rec else next(iter(rec))
            fallback = chosen_teacher != primary
            a = rec.get(primary)
            b = rec.get(secondary) if secondary else None
            if a is not None and b is not None:
                proxy_agree = agreement(domain, a, b, conflict_threshold)
                sim = similarity(a, b)
                if (domain == "dialogue" and dialogue_agreement is not None
                        and pid in dialogue_agreement):
                    agree = bool(dialogue_agreement[pid])
                else:
                    agree = proxy_agree
            else:
                agree = None
                proxy_agree = None
                sim = None
            gold = p.get("gold")
            texts.append({
                "prompt": p, "rec": rec, "chosen_teacher": chosen_teacher,
                "chosen_text": rec[chosen_teacher], "fallback": fallback,
                "agree": agree, "proxy_agree": proxy_agree, "sim": sim, "gold": gold,
            })

        # 教师相对可靠度
        rel: dict[str, float] = {}
        for t in teachers:
            if domain in ("knowledge", "math"):
                vals = [
                    bool(teacher_correct(domain, it["rec"][t], it["gold"]))
                    for it in texts
                    if t in it["rec"] and it["gold"] is not None
                ]
                rel[t] = _mean([1.0 if v else 0.0 for v in vals])
            else:
                sims = [
                    similarity(it["rec"][t], it["rec"][secondary])
                    for it in texts
                    if t in it["rec"] and secondary in it["rec"]
                ]
                rel[t] = _mean(sims)
        denom = rel.get(primary, 0.0) + (rel.get(secondary, 0.0) if secondary else 0.0)
        if denom > 0 and secondary is not None:
            rel_factor = 2.0 * rel[primary] / denom
        else:
            rel_factor = 1.0

        both = [it for it in texts if it["agree"] is not None]
        conflict_rate = (
            sum(1 for it in both if not it["agree"]) / len(both) if both else 0.0
        )
        mean_sim = _mean([it["sim"] for it in both if it["sim"] is not None])
        agree_rate = _mean([1.0 if it["agree"] else 0.0 for it in both]) if both else 0.0
        weighting_disabled = bool(both) and conflict_rate > max_conflict_rate

        # 逐样本权重
        for it in texts:
            if weighting_disabled:
                w = 1.0
            else:
                base = rel_factor if not it["fallback"] else conflict_weight
                if it["agree"] is False:
                    base = rel_factor * conflict_weight if not it["fallback"] else conflict_weight
                w = float(base)
            it["weight"] = w
        weights = [it["weight"] for it in texts]
        mean_w = _mean(weights)
        if mean_w > 0:
            for it in texts:
                it["weight"] = it["weight"] / mean_w

        for it in texts:
            p = it["prompt"]
            messages = list(p.get("messages", []))
            messages.append({"role": "assistant", "content": it["chosen_text"]})
            dataset.append({
                "prompt_id": p["prompt_id"],
                "domain": domain,
                "subtype": p.get("subtype"),
                "messages": messages,
                "weight": float(it["weight"]),
                "chosen_teacher": it["chosen_teacher"],
                "agreement": it["agree"],
                "similarity": it["sim"],
                "gold": it["gold"],
                "meta": {
                    **dict(p.get("meta", {})),
                    "primary": primary,
                    "fallback": bool(it["fallback"]),
                },
            })

        proxy_both = [it for it in texts if it.get("proxy_agree") is not None]
        proxy_agree_rate = _mean([1.0 if it["proxy_agree"] else 0.0 for it in proxy_both]) if proxy_both else 0.0
        judge_used = (domain == "dialogue" and dialogue_agreement is not None
                      and any(it["prompt"]["prompt_id"] in dialogue_agreement for it in texts))
        diagnostics[domain] = {
            "agreement_mode": "judge" if judge_used else "proxy",
            "proxy_agreement_rate": proxy_agree_rate,
            "n_proxy_both_answered": len(proxy_both),
            "n_prompts": len(plist),
            "n_dataset": len(texts),
            "n_skipped": skipped,
            "n_both_answered": len(both),
            "agreement_rate": agree_rate,
            "conflict_rate": conflict_rate,
            "mean_similarity": mean_sim,
            "teacher_accuracy": {
                t: (rel[t] if domain in ("knowledge", "math") else None) for t in teachers
            },
            "teacher_compat_proxy": {
                t: (None if domain in ("knowledge", "math") else rel[t]) for t in teachers
            },
            "primary": primary,
            "secondary": secondary,
            "primary_rel_weight": rel_factor,
            "weighting_disabled": weighting_disabled,
            "weight_mean": _mean([it["weight"] for it in texts]),
            "weight_min": min([it["weight"] for it in texts], default=0.0),
            "weight_max": max([it["weight"] for it in texts], default=0.0),
            "n_fallback": sum(1 for it in texts if it["fallback"]),
            "conflict_examples": [
                {
                    "prompt_id": it["prompt"]["prompt_id"],
                    "primary": str(it["rec"].get(primary, ""))[:200],
                    "secondary": str(it["rec"].get(secondary, ""))[:200] if secondary else "",
                }
                for it in both if not it["agree"]
            ][:3],
        }
    return dataset, diagnostics
