"""P5 教师 API 客户端（OpenAI 兼容 /chat/completions，标准库实现）。

安全：API key 只从环境变量/调用方传入，绝不写入日志或错误消息。
"""
from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.request

DEFAULT_DEEPSEEK_BASE = "https://api.deepseek.com"
DEFAULT_QWEN_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class TeacherError(RuntimeError):
    pass


def record_matches_provider(rec: dict, provider: dict) -> bool:
    """缓存记录是否对应当前 provider（模型名 + base_url 都要一致；换端点不能复用旧响应）。"""
    if not rec or rec.get("error") or not rec.get("content"):
        return False
    if rec.get("model") != provider.get("model"):
        return False
    return str(rec.get("base_url") or "").rstrip("/") == str(provider.get("base") or "").rstrip("/")


def chat_endpoint(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def build_payload(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> dict:
    return {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }


def _post_json(url: str, payload: dict, api_key: str, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "p5-teacher-client/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            body = ""
        raise TeacherError("HTTP %s: %s" % (exc.code, body)) from None
    except ssl.SSLError:
        req_ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=timeout, context=req_ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))


def call_teacher(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    retries: int = 3,
    backoff: float = 2.0,
) -> dict:
    """调用一次教师；返回 content/usage/latency_ms/attempts。失败抛 TeacherError。"""
    url = chat_endpoint(base_url)
    payload = build_payload(model, messages, temperature=temperature, max_tokens=max_tokens)
    last: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        t0 = time.time()
        try:
            resp = _post_json(url, payload, api_key, timeout)
            choices = resp.get("choices") or []
            if not choices:
                raise TeacherError("empty choices")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                raise TeacherError("empty content")
            return {
                "content": content.strip(),
                "usage": resp.get("usage") or {},
                "latency_ms": (time.time() - t0) * 1000.0,
                "attempts": attempt,
            }
        except Exception as exc:  # 重试（含 429/5xx/超时/空响应）
            last = exc
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise TeacherError(str(last))
