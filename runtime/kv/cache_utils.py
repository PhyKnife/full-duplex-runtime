"""KV Cache 打断/截断相关纯函数与工具（训练/运行时共用）。"""
from __future__ import annotations

from typing import Sequence


def _tensor_bytes(t) -> int:
    try:
        if t is not None and hasattr(t, "numel") and hasattr(t, "element_size"):
            return int(t.numel()) * int(t.element_size())
    except Exception:
        pass
    return 0


def cache_bytes(cache) -> int:
    """统计 KV cache 占用字节数（兼容 DynamicCache 新旧 API；无法识别返回 0）。"""
    if cache is None:
        return 0
    total = 0
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        try:
            for t in list(cache.key_cache) + list(cache.value_cache):
                total += _tensor_bytes(t)
        except Exception:
            pass
        if total:
            return total
    if hasattr(cache, "layers") and cache.layers:
        for layer in cache.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if isinstance(t, (list, tuple)):
                    total += sum(_tensor_bytes(x) for x in t)
                else:
                    total += _tensor_bytes(t)
        if total:
            return total
    return total

SENTENCE_END = frozenset("。！？!?.\n；;")


def find_commit_boundary(piece_texts: Sequence[str]) -> int:
    """给定逐 token 解码的文本片段，返回最后一个完整句子结束位置（含该 token 的索引 + 1）。

    返回 0 表示还没有可提交边界（全部未完成）。
    """
    boundary = 0
    for i, piece in enumerate(piece_texts):
        if any(ch in SENTENCE_END for ch in piece):
            boundary = i + 1
    return boundary


def cache_length(cache) -> int:
    """返回 KV cache 当前序列长度（兼容 DynamicCache 新旧 API）。"""
    if cache is None:
        return 0
    for attr in ("get_seq_length", "get_max_length"):
        fn = getattr(cache, attr, None)
        if callable(fn):
            try:
                n = fn()
            except Exception:
                n = None
            if isinstance(n, int) and n >= 0:
                return n
    if hasattr(cache, "key_cache") and cache.key_cache:
        t = cache.key_cache[0]
        return int(t.shape[-2]) if hasattr(t, "shape") else len(t)
    if hasattr(cache, "layers") and cache.layers:
        layer = cache.layers[0]
        for attr in ("keys", "values"):
            t = getattr(layer, attr, None)
            if t is not None:
                return int(t.shape[-2]) if hasattr(t, "shape") else len(t)
    return 0


def crop_cache(cache, max_length: int):
    """把 KV cache 截断到 max_length 个 token，返回截断后的 cache。"""
    if cache is None:
        return None
    crop = getattr(cache, "crop", None)
    if callable(crop):
        try:
            crop(max_length)
            return cache
        except Exception:
            pass
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            if cache.key_cache[i] is not None:
                cache.key_cache[i] = cache.key_cache[i][..., :max_length, :]
                cache.value_cache[i] = cache.value_cache[i][..., :max_length, :]
        return cache
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if t is not None:
                    setattr(layer, attr, t[..., :max_length, :])
        return cache
    raise TypeError("不支持的 cache 类型: " + str(type(cache)))
