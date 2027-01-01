#!/usr/bin/env python3
"""P9 隐私与安全自动审核（只读；不输出任何疑似凭据值/录音内容）。

检查：
1. 仓库已跟踪文件不含音频/模型二进制（P3 时机头 weights_backbone_*.npz 单独列示）。
2. 不含 .cache/、timeline.jsonl、server.log 等本地运行产物；.gitignore 覆盖 .cache/ 与 data/derived/。
3. 已跟踪文本文件不含疑似凭据值（只报告文件+行号，不输出值）。
4. 服务端默认只绑定 127.0.0.1。
5. 在线语音路径（runtime/audio/*.py、web/p7/*）无外部云 API 调用/URL。
6. 人工验收记录 reports/p7_1_manual_acceptance.md 为信息项（不读取/不判失败）。

用法：
  PYTHONPATH=.cache/vendor:. python3 -m audit.privacy_check \
      --report reports/p9_privacy_security_audit.md \
      --metrics reports/p9_privacy_security_audit.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".amr"}
MODEL_EXTS = {".onnx", ".safetensors", ".gguf", ".pt", ".pth", ".bin", ".ckpt", ".h5", ".tflite"}
SENSITIVE_NAME_PATTERNS = (
    re.compile(r"(^|/)\.env($|\.)"),
    re.compile(r"(^|/)(id_rsa|id_ed25519|id_ecdsa)(\.pub)?$"),
    re.compile(r"\.(pem|key|p12|pfx|crt)$", re.IGNORECASE),
)
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    (
        "api_key_assignment",
        re.compile(
            r"(?i)\b(?:DASHSCOPE_API_KEY|DEEPSEEK_API_KEY|OPENAI_API_KEY|QWEN_API_KEY|ANTHROPIC_API_KEY)"
            r"\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"
        ),
    ),
    ("bearer_token", re.compile(r"(?i)Authorization:\s*Bearer\s+[A-Za-z0-9._\-]{16,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
EXTERNAL_RE = re.compile(
    r"(https?://|api[_-]?key|Authorization\s*:|dashscope|deepseek\.com|openai\.com|token-plan|anthropic\.com)",
    re.IGNORECASE,
)
ALLOWED_NPZ_PREFIX = "runtime/timing_head/weights_backbone_"


def _git(root: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
    )
    if res.returncode != 0:
        raise RuntimeError("git %s 失败: %s" % (" ".join(args), res.stderr.strip()[:200]))
    return res.stdout


def tracked_files(root: Path) -> list[str]:
    out = _git(root, "ls-files", "-z")
    return [p for p in out.split("\x00") if p]


def scan_text_for_secrets(text: str) -> list[tuple[str, int]]:
    """返回 (pattern_name, line_no) 列表；不返回匹配值。"""
    hits: list[tuple[str, int]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for name, pat in SECRET_PATTERNS:
            if pat.search(line):
                hits.append((name, lineno))
    return hits


def _is_binary(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return True
    return b"\x00" in head


def _check(name: str, ok: bool, info: str, *, gate: bool = True,
           items: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "ok": bool(ok),
        "gate": bool(gate),
        "info": info,
        "items": (items or [])[:20],
    }


def run_privacy_audit(root: str | Path | None = None) -> dict[str, Any]:
    root_p = Path(root) if root else ROOT
    files = tracked_files(root_p)
    checks: list[dict[str, Any]] = []

    # 1) 音频/模型二进制
    bad_bin = [
        f for f in files
        if Path(f).suffix.lower() in (AUDIO_EXTS | MODEL_EXTS)
    ]
    npz = [f for f in files if f.lower().endswith(".npz")]
    unexpected_npz = [f for f in npz if not f.startswith(ALLOWED_NPZ_PREFIX)]
    checks.append(_check(
        "no_audio_or_model_binaries_tracked",
        not bad_bin and not unexpected_npz,
        "已跟踪音频/模型扩展名文件 %d 个；非 P3 时机头 .npz %d 个（P3 时机头 npz %d 个：%s）" % (
            len(bad_bin), len(unexpected_npz), len(npz) - len(unexpected_npz),
            ", ".join(f for f in npz if f.startswith(ALLOWED_NPZ_PREFIX)) or "-"),
        items=bad_bin + unexpected_npz,
    ))

    # 2) .cache / 时间轴 / gitignore
    cache_like = [
        f for f in files
        if f.startswith(".cache/") or f.endswith("timeline.jsonl") or f.endswith("server.log")
    ]
    try:
        gitignore = (root_p / ".gitignore").read_text(encoding="utf-8")
    except OSError:
        gitignore = ""
    gi_ok = ".cache/" in gitignore and "data/derived/" in gitignore
    checks.append(_check(
        "no_cache_or_timeline_tracked",
        not cache_like and gi_ok,
        "已跟踪 .cache/时间轴/日志 %d 个；.gitignore 覆盖 .cache/ 与 data/derived/：%s" % (
            len(cache_like), "是" if gi_ok else "否"),
        items=cache_like,
    ))

    # 3) 凭据值/敏感文件名
    secret_hits: list[str] = []
    sensitive_names: list[str] = []
    scanned = 0
    for f in files:
        p = root_p / f
        if any(pat.search(f) for pat in SENSITIVE_NAME_PATTERNS):
            sensitive_names.append(f)
        if not p.is_file() or _is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned += 1
        for name, lineno in scan_text_for_secrets(text):
            secret_hits.append("%s:%d（%s）" % (f, lineno, name))
    checks.append(_check(
        "no_secret_values_tracked",
        not secret_hits and not sensitive_names,
        "扫描已跟踪文本文件 %d 个；疑似凭据值命中 %d 处、敏感文件名 %d 个（只报文件/行号，不输出值）" % (
            scanned, len(secret_hits), len(sensitive_names)),
        items=secret_hits + sensitive_names,
    ))

    # 4) 服务端默认仅本机
    try:
        server_text = (root_p / "runtime" / "audio" / "server.py").read_text(encoding="utf-8")
    except OSError:
        server_text = ""
    local_default = bool(re.search(r'--host",\s*default="127\.0\.0\.1"', server_text))
    checks.append(_check(
        "server_default_local_bind",
        local_default,
        "runtime/audio/server.py 的 --host 默认为 127.0.0.1：%s" % ("是" if local_default else "否"),
    ))

    # 5) 在线语音路径无外部云 API
    online_files: list[str] = []
    for f in files:
        if f.startswith("runtime/audio/") or f.startswith("web/p7/"):
            online_files.append(f)
    external_hits: list[str] = []
    for f in online_files:
        p = root_p / f
        if not p.is_file() or _is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if EXTERNAL_RE.search(line):
                external_hits.append("%s:%d" % (f, lineno))
    checks.append(_check(
        "online_audio_no_external_cloud",
        not external_hits,
        "在线语音路径文件 %d 个；外部 URL/云 API 命中 %d 处（离线评估脚本如 P5/P7.2 语义对照需显式 key，不在在线路径）" % (
            len(online_files), len(external_hits)),
        items=external_hits,
    ))

    # 6) 人工验收记录（信息项，不读取内容）
    manual_path = "reports/p7_1_manual_acceptance.md"
    try:
        status = _git(root_p, "status", "--porcelain", "--", manual_path).strip()
    except Exception:
        status = ""
    checks.append(_check(
        "manual_acceptance_record_untouched",
        True,
        "人工验收记录 %s 由用户本地维护；自动审核不读取其内容、不纳入自动提交（当前未提交改动：%s）" % (
            manual_path, "是" if status else "否"),
        gate=False,
    ))

    gate_checks = [c for c in checks if c["gate"]]
    all_pass = all(c["ok"] for c in gate_checks)
    return {
        "suite": "p9-privacy-security-audit-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root_p),
        "n_tracked_files": len(files),
        "all_pass": bool(all_pass),
        "checks": checks,
        "limitations": [
            "本审核为仓库级自动检查，不代替人工隐私/合规评审，也不覆盖运行时日志/录音设备的本地治理。",
            "凭据检测基于模式匹配，不能保证发现所有秘密；报告不输出任何疑似凭据值。",
            "未做公网部署/网络边界/渗透测试；端口默认仅本机，隧道/HTTPS 使用规则见 docs/P7.md §6。",
        ],
    }


def render_report(metrics: dict[str, Any]) -> str:
    lines = ["# P9 隐私与安全自动审核", ""]
    lines.append("> 生成：%s；仓库：`%s`；已跟踪文件 %d 个；**总体：%s**" % (
        metrics.get("created_at"), metrics.get("root"), int(metrics.get("n_tracked_files", 0)),
        "通过" if metrics.get("all_pass") else "未通过"))
    lines.append("")
    lines.append("| 检查 | 判定 | 说明 |")
    lines.append("|---|---|---|")
    for c in metrics.get("checks", []):
        status = "通过" if c.get("ok") else "未通过"
        if not c.get("gate"):
            status = "信息项"
        lines.append("| %s | %s | %s |" % (c.get("name"), status, c.get("info", "")))
    lines.append("")
    bad = [c for c in metrics.get("checks", []) if c.get("gate") and not c.get("ok")]
    if bad:
        lines.append("## 未通过明细")
        lines.append("")
        for c in bad:
            lines.append("- **%s**" % c.get("name"))
            for item in c.get("items", []):
                lines.append("  - `%s`" % item)
        lines.append("")
    lines.append("## 限制")
    lines.append("")
    for note in metrics.get("limitations", []):
        lines.append("- " + note)
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("bash scripts/run_p9_gate.sh")
    lines.append("PYTHONPATH=.cache/vendor:. python3 -m audit.privacy_check \\")
    lines.append("  --report reports/p9_privacy_security_audit.md \\")
    lines.append("  --metrics reports/p9_privacy_security_audit.json")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P9 隐私与安全自动审核")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--report", default=None)
    ap.add_argument("--metrics", default=None)
    args = ap.parse_args(argv)
    metrics = run_privacy_audit(args.root)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_report(metrics), encoding="utf-8")
    print("P9 隐私/安全审核:", "PASS" if metrics["all_pass"] else "FAIL")
    for c in metrics["checks"]:
        status = "通过" if c["ok"] else "未通过"
        if not c["gate"]:
            status = "信息项"
        print("  %-38s %s" % (c["name"], status))
        if c["gate"] and not c["ok"]:
            for item in c["items"]:
                print("    -", item)
    if args.report:
        print("report ->", args.report)
    if args.metrics:
        print("metrics ->", args.metrics)
    return 0 if metrics["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
