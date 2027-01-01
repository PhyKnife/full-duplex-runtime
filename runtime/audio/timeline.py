"""统一会话时间轴（P7）。

约定：
- 会话时钟 t0 = 服务端收到 session_start 的时刻；所有记录用相对 t0 的毫秒。
- 每条记录都有 `seq`（从 1 递增）、`type`、`t_ms`（记录发生的会话时间，非递减）。
- 音频边界事件（vad / asr_committed）额外带 `event_t_ms`（真实声学边界时间，
  可能早于检测时间 `t_ms`），对齐核对用 `event_t_ms`。
- 会话结束写一条 `session_end`，其中 `log_hash` 覆盖此前所有记录的 canonical JSON，
  可复算、可审计（与 replay/audit 的 log_hash 口径一致）。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

TIMELINE_FILENAME = "timeline.jsonl"
SESSION_END = "session_end"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


class SessionClock:
    """单调会话时钟：返回相对 t0 的毫秒。可注入 fake 时钟用于测试。"""

    def __init__(self, t0: float | None = None):
        self.t0 = time.monotonic() if t0 is None else float(t0)

    def now_ms(self) -> int:
        return max(0, int(round((time.monotonic() - self.t0) * 1000.0)))

    def epoch_ms(self) -> int:
        return int(time.time() * 1000.0)

    def reset(self) -> None:
        self.t0 = time.monotonic()


class TimelineRecorder:
    """把时间轴记录写到 `<session_dir>/timeline.jsonl`（可选只存内存）。"""

    def __init__(
        self,
        session_dir: str | Path | None,
        session_id: str,
        write: bool = True,
    ):
        self.session_id = str(session_id)
        self.session_dir = Path(session_dir) if session_dir is not None else None
        self.records: list[dict[str, Any]] = []
        self.log_hash: str | None = None
        self.finalized = False
        self._fh = None
        if write and self.session_dir is not None:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.session_dir / TIMELINE_FILENAME, "w", encoding="utf-8")

    @property
    def path(self) -> Path | None:
        if self.session_dir is None:
            return None
        return self.session_dir / TIMELINE_FILENAME

    def record(self, record_type: str, t_ms: int, **fields: Any) -> dict[str, Any]:
        """追加一条记录。`t_ms` 必须非递减；`record_type` 写入 `type` 字段。"""
        if self.finalized:
            raise RuntimeError("时间轴已结束，不能再写入记录")
        t = int(t_ms)
        if self.records and t < int(self.records[-1]["t_ms"]):
            raise ValueError(
                "时间轴 t_ms 必须非递减：%d < 上一条 %d" % (t, int(self.records[-1]["t_ms"]))
            )
        for reserved in ("seq", "type", "t_ms"):
            if reserved in fields:
                raise ValueError("记录字段不能覆盖保留字段: " + reserved)
        rec: dict[str, Any] = {"seq": len(self.records) + 1, "type": record_type, "t_ms": t}
        rec.update(fields)
        self.records.append(rec)
        if self._fh is not None:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()
        return rec

    def finalize(self, t_ms: int) -> dict[str, Any]:
        """计算 log_hash 并写 session_end；返回摘要。重复调用返回同一结果。"""
        if self.finalized:
            return {"log_hash": self.log_hash, "n_records": len(self.records)}
        self.log_hash = canonical_hash(self.records)
        counts: dict[str, int] = {}
        for rec in self.records:
            counts[rec["type"]] = counts.get(rec["type"], 0) + 1
        end = {
            "seq": len(self.records) + 1,
            "type": SESSION_END,
            "t_ms": max(int(t_ms), int(self.records[-1]["t_ms"]) if self.records else 0),
            "session_id": self.session_id,
            "n_records": len(self.records),
            "counts": counts,
            "log_hash": self.log_hash,
        }
        self.records.append(end)
        if self._fh is not None:
            self._fh.write(json.dumps(end, ensure_ascii=False) + "\n")
            self._fh.flush()
            self._fh.close()
            self._fh = None
        self.finalized = True
        if self.session_dir is not None:
            summary = {
                "session_id": self.session_id,
                "n_records": len(self.records),
                "counts": counts,
                "log_hash": self.log_hash,
                "timeline": str(self.path),
                "verified": True,
            }
            (self.session_dir / "metrics.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        return {"log_hash": self.log_hash, "n_records": len(self.records), "counts": counts}


def load_timeline(path: str | Path) -> list[dict[str, Any]]:
    """读取 timeline.jsonl。"""
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError("第 %d 行不是合法 JSON: %s" % (lineno, exc)) from exc
    return records


def verify_timeline(records: list[dict[str, Any]]) -> tuple[bool, str]:
    """校验时间轴：seq/t_ms 顺序 + session_end.log_hash 可复算。"""
    if not records:
        return False, "空时间轴"
    for i, rec in enumerate(records):
        if rec.get("seq") != i + 1:
            return False, "第 %d 条 seq 应为 %d，实际 %r" % (i + 1, i + 1, rec.get("seq"))
        if i > 0 and int(rec.get("t_ms", -1)) < int(records[i - 1].get("t_ms", 0)):
            return False, "第 %d 条 t_ms 非递减" % (i + 1)
    if records[-1].get("type") != SESSION_END:
        return False, "缺少 session_end"
    body = records[:-1]
    expected = canonical_hash(body)
    got = records[-1].get("log_hash")
    if expected != got:
        return False, "log_hash 不可复算（期望 %s，实际 %s）" % (expected[:12], str(got)[:12])
    if records[-1].get("n_records") != len(body):
        return False, "session_end.n_records 与记录数不一致"
    return True, "ok"


def summarize_records(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        counts[str(rec.get("type"))] = counts.get(str(rec.get("type")), 0) + 1
    return counts


def timeline_dir(base: str | Path, session_id: str) -> Path:
    return Path(base) / str(session_id)
