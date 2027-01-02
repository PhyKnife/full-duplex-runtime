#!/usr/bin/env python3
"""本地 P7 会话数据清理（仅 `.cache/p7/sessions/<session_id>`；默认 dry-run）。

用途：P9 隐私/运维——本地会话目录会累积录音/时间轴/转录文本；本工具按会话名或天数列出/清理，
默认只打印计划，加 `--apply` 才删除；不会触碰仓库跟踪文件或 root 之外的内容。

安全约束：
- 只接受 `--root` 下**直接子目录**（单层 session 名）；拒绝路径分隔符/`..`/符号链接；
- `--apply` 必须配合 `--older-than-days` 或 `--session`（避免误删全部会话）；
- 仅删除目录内的会话目录；不删除 root 本身。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --older-than-days 14
  PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --older-than-days 14 --apply
  PYTHONPATH=.cache/vendor:. python3 tools/p7_cleanup_sessions.py --session <session_id> --apply
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / ".cache" / "p7" / "sessions"


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _safe_session_name(name: str) -> str:
    name = str(name)
    if not name or "/" in name or "\\" in name or name in (".", "..") or "\x00" in name:
        raise ValueError("非法 session 名称: %r" % (name,))
    return name


def plan_cleanup(
    root: str | Path,
    *,
    older_than_days: float | None = None,
    sessions: list[str] | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """返回待清理会话计划（不执行删除）。"""
    root_path = Path(root)
    if not root_path.exists():
        return []
    root_res = root_path.resolve()
    candidates: list[Path] = []
    if sessions:
        for sid in sessions:
            name = _safe_session_name(sid)
            d = root_res / name
            if d.is_symlink():
                raise ValueError("拒绝符号链接会话目录: %s" % d)
            if not d.is_dir():
                raise FileNotFoundError("会话目录不存在: %s" % d)
            if d.parent != root_res or not _within(d, root_res):
                raise ValueError("拒绝越界路径: %s" % d)
            candidates.append(d)
    else:
        for d in sorted(root_res.iterdir()):
            if d.is_dir() and not d.is_symlink():
                candidates.append(d)
    now_ts = time.time() if now is None else float(now)
    plan: list[dict[str, Any]] = []
    for d in candidates:
        age_days = max(0.0, (now_ts - d.stat().st_mtime) / 86400.0)
        if older_than_days is not None and age_days < float(older_than_days):
            continue
        files = [f for f in d.rglob("*") if f.is_file() or f.is_symlink()]
        size = sum(f.stat().st_size for f in files if f.is_file() and not f.is_symlink())
        plan.append(
            {
                "session_id": d.name,
                "path": str(d),
                "age_days": round(age_days, 2),
                "n_files": len(files),
                "bytes": size,
            }
        )
    return plan


def apply_cleanup(root: str | Path, plan: list[dict[str, Any]]) -> dict[str, Any]:
    """执行删除；再次校验目标仍在 root 下且不是 root 本身。"""
    root_res = Path(root).resolve()
    deleted: list[str] = []
    skipped: list[dict[str, Any]] = []
    for item in plan:
        d = Path(item["path"])
        if d.is_symlink() or not d.is_dir() or d.resolve().parent != root_res or not _within(d, root_res):
            skipped.append({"session_id": item.get("session_id"), "reason": "路径校验失败"})
            continue
        shutil.rmtree(d)
        deleted.append(d.name)
    return {"deleted": deleted, "skipped": skipped, "deleted_count": len(deleted)}


def _render(plan: list[dict[str, Any]], *, apply: bool, result: dict[str, Any] | None) -> str:
    lines: list[str] = []
    total_bytes = sum(int(p.get("bytes") or 0) for p in plan)
    lines.append(
        "会话清理%s：匹配 %d 个会话，共 %.1f MB"
        % ("（已执行删除）" if apply else "（dry-run，未删除任何文件）", len(plan), total_bytes / 1024 / 1024)
    )
    for p in plan:
        lines.append(
            "  - %s  age=%.2fd  files=%d  bytes=%d"
            % (p["session_id"], p["age_days"], p["n_files"], p["bytes"])
        )
    if result is not None:
        lines.append("已删除 %d 个会话目录" % result.get("deleted_count", 0))
        if result.get("skipped"):
            lines.append("跳过：%s" % result["skipped"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本地 P7 会话数据清理（默认 dry-run）")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="会话根目录（默认 .cache/p7/sessions）")
    ap.add_argument("--older-than-days", type=float, default=None, help="只选择修改时间早于 N 天的会话目录")
    ap.add_argument("--session", action="append", default=[], help="指定 session_id（可多次）")
    ap.add_argument("--apply", action="store_true", help="真正删除；必须给 --older-than-days 或 --session")
    ap.add_argument("--json", action="store_true", help="输出 JSON（计划 + 结果）")
    args = ap.parse_args(argv)
    if args.apply and args.older_than_days is None and not args.session:
        print("错误：--apply 需要 --older-than-days 或 --session（避免误删全部会话）", file=sys.stderr)
        return 2
    try:
        plan = plan_cleanup(args.root, older_than_days=args.older_than_days, sessions=args.session or None)
        result = apply_cleanup(args.root, plan) if args.apply else None
    except (ValueError, FileNotFoundError) as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"plan": plan, "result": result, "apply": bool(args.apply)}, ensure_ascii=False, indent=2))
    else:
        print(_render(plan, apply=bool(args.apply), result=result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
