"""P5 语义裁判（LLM judge，OpenAI 兼容；带本地缓存）。

两类判断：
- 兼容性一致：两位教师对同一用户消息的回复是否语义一致（同意图/同立场/同关键事实）；
- 两两偏好：A/B 两条回复哪条更好（用于 held-out 对话质量对照）。

注意：裁判只用离线评估；不进入在线解码关键路径；key 只从环境变量读，不落盘打印。
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

from train.p5.teacher_api import call_teacher

AGREE_TEMPLATE = "p5-judge-agree-v1"
PAIR_TEMPLATE = "p5-judge-pair-v1"

AGREE_SYSTEM = (
    "You are an impartial evaluator of assistant replies. "
    "Judge semantic compatibility, not wording similarity. Be strict but fair."
)
PAIR_SYSTEM = (
    "You are an impartial evaluator comparing two assistant replies. "
    "Judge helpfulness, relevance, coherence, and naturalness. Be strict but fair."
)


def _extract_json(text: str) -> Any:
    t = str(text or "").strip()
    t = re.sub(r"```(?:json)?", "", t, flags=re.IGNORECASE).strip()
    t = t.replace("```", "").strip()
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(t[start:end + 1])
        except Exception:
            pass
    return None


def parse_agree(text: str) -> bool | None:
    obj = _extract_json(text)
    if isinstance(obj, dict):
        for k in ("agree", "compatible", "equivalent", "match", "consistent"):
            if k in obj:
                v = obj[k]
                if isinstance(v, bool):
                    return v
                if isinstance(v, (int, float)):
                    return bool(v)
                if isinstance(v, str):
                    s = v.strip().lower()
                    if s in ("true", "yes", "1", "agree", "compatible", "equivalent"):
                        return True
                    if s in ("false", "no", "0", "disagree", "incompatible"):
                        return False
    low = str(text or "").lower()
    if re.search(r"\b(disagree|incompatible|not compatible|not equivalent|no)\b", low):
        return False
    if re.search(r"\b(agree|compatible|equivalent|yes)\b", low):
        return True
    return None


def parse_winner(text: str) -> str | None:
    obj = _extract_json(text)
    if isinstance(obj, dict):
        for k in ("winner", "better", "choice", "preferred"):
            if k in obj:
                v = obj[k]
                if isinstance(v, str):
                    s = v.strip().lower()
                    if s in ("a", "response a", "reply a"):
                        return "A"
                    if s in ("b", "response b", "reply b"):
                        return "B"
                    if s in ("tie", "equal", "same", "draw"):
                        return "Tie"
    m = re.search(r"\b(response\s*)?([AB])\b|\b(tie|equal)\b", str(text or ""), flags=re.IGNORECASE)
    if m:
        g = (m.group(2) or m.group(3) or "").upper()
        if g in ("A", "B"):
            return g
        return "Tie"
    return None


def build_agree_messages(user_text: str, response_a: str, response_b: str) -> list[dict[str, str]]:
    user = (
        "User message:\n" + str(user_text).strip() + "\n\n"
        "Assistant reply A:\n" + str(response_a).strip() + "\n\n"
        "Assistant reply B:\n" + str(response_b).strip() + "\n\n"
        "Do A and B convey a compatible / semantically equivalent response to the user "
        "(same stance, key facts, and intent), even if wording differs?\n"
        'Reply ONLY with a JSON object: {"agree": true or false, "reason": "short"}.'
    )
    return [{"role": "system", "content": AGREE_SYSTEM}, {"role": "user", "content": user}]


def build_pair_messages(user_text: str, response_a: str, response_b: str) -> list[dict[str, str]]:
    user = (
        "User message:\n" + str(user_text).strip() + "\n\n"
        "Response A:\n" + str(response_a).strip() + "\n\n"
        "Response B:\n" + str(response_b).strip() + "\n\n"
        "Which response is better for a helpful conversational assistant "
        "(relevance, helpfulness, coherence, naturalness)?\n"
        'Reply ONLY with a JSON object: {"winner": "A" or "B" or "Tie", "reason": "short"}.'
    )
    return [{"role": "system", "content": PAIR_SYSTEM}, {"role": "user", "content": user}]


def judge_cache_key(kind: str, model: str, base_url: str, user_text: str,
                    response_a: str, response_b: str) -> str:
    payload = json.dumps(
        {"kind": kind, "model": model, "base": base_url.rstrip("/"),
         "user": str(user_text), "a": str(response_a), "b": str(response_b)},
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class JudgeClient:
    """带 JSONL 缓存的裁判客户端；缓存按 模板+模型+端点+内容 哈希。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        cache_path: str | Path | None = None,
        temperature: float = 0.0,
        max_tokens: int = 200,
        timeout: float = 120.0,
        retries: int = 3,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.cache_path = Path(cache_path) if cache_path else None
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    key = rec.get("key")
                    if key:
                        self._cache[str(key)] = rec

    def _call(self, kind: str, template: str, user_text: str, response_a: str,
              response_b: str, messages: list[dict[str, str]], parser) -> dict[str, Any]:
        key = judge_cache_key(kind, self.model, self.base_url, user_text, response_a, response_b)
        with self._lock:
            if key in self._cache:
                cached = self._cache[key]
                return {"parsed": cached.get("parsed"), "content": cached.get("content"),
                        "cached": True, "error": cached.get("error")}
        rec: dict[str, Any] = {
            "key": key, "kind": kind, "template": template, "model": self.model,
            "base_url": self.base_url, "temperature": self.temperature,
            "parsed": None, "content": "", "error": None, "usage": {}, "latency_ms": None,
        }
        try:
            res = call_teacher(
                self.base_url, self.api_key, self.model, messages,
                temperature=self.temperature, max_tokens=self.max_tokens,
                timeout=self.timeout, retries=self.retries,
            )
            rec["content"] = res["content"]
            rec["usage"] = res.get("usage") or {}
            rec["latency_ms"] = res.get("latency_ms")
            rec["parsed"] = parser(res["content"])
        except Exception as exc:
            rec["error"] = str(exc)[:300]
        with self._lock:
            self._cache[key] = rec
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"parsed": rec.get("parsed"), "content": rec.get("content"),
                "cached": False, "error": rec.get("error")}

    def semantic_agreement(self, user_text: str, response_a: str, response_b: str) -> dict[str, Any]:
        msgs = build_agree_messages(user_text, response_a, response_b)
        out = self._call("agree", AGREE_TEMPLATE, user_text, response_a, response_b, msgs, parse_agree)
        return {"agree": out.get("parsed"), "error": out.get("error"), "cached": out.get("cached")}

    def pairwise_winner(self, user_text: str, response_a: str, response_b: str) -> dict[str, Any]:
        msgs = build_pair_messages(user_text, response_a, response_b)
        out = self._call("pair", PAIR_TEMPLATE, user_text, response_a, response_b, msgs, parse_winner)
        return {"winner": out.get("parsed"), "error": out.get("error"), "cached": out.get("cached")}
