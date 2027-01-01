#!/usr/bin/env python3
"""P7 浏览器伪媒体自动端到端（headless Chromium + fake audio capture）。

覆盖（无需人工/真实设备）：
- browser_ptt：真实浏览器采集 getUserMedia(fake) → AudioWorklet → WebSocket → 服务端 stub VAD/ASR/LLM
  → committed/决定/TTS 回显/回合完成；并用 `--idle-timeout-s 7` + 等待 9s 验证客户端心跳保活。
- browser_aec_duplex：duplex 模式下点击“AEC 回环检查”，验证 aec_probe/aec_result 协议与 UI 更新
  （伪媒体音频下通过/失败均可，只验证协议与记录，不代表真实声学 AEC 效果）。
- browser_disconnect：连接后终止服务端，验证客户端停播清队列、提示“连接已断开”、**不自动重连**。

**限制**：headless Chromium + 伪音频设备（合成 440Hz WAV），不是真实麦克风/扬声器/AEC/Android/iPhone；
不能替代 P7.1 人工验收与 P7.2 真实设备正式门禁。浏览器/Playwright 在 `.cache`（不入库）。

用法：
  PLAYWRIGHT_BROWSERS_PATH=.cache/ms-playwright PYTHONPATH=.cache/vendor:. \
    python3 tools/p7_browser_e2e.py \
      --metrics reports/p7_browser_e2e_metrics.json --report reports/p7_browser_e2e_report.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.audio_session import audit_timeline  # noqa: E402
from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402
from tools.align_audio_timeline import check_timeline, overall  # noqa: E402
from tools.p7_smoke import free_port, wait_health  # noqa: E402

SCENARIOS = ("browser_ptt", "browser_aec_duplex", "browser_disconnect")
LIMITATIONS = [
    "本报告是 headless Chromium + 伪麦克风（合成 440Hz WAV）+ 服务端 stub VAD/ASR/LLM 的自动端到端结果；"
    "不是真实桌面 Chrome 麦克风/扬声器、安静房间 AEC、Android/iPhone 人工验收。",
    "浏览器 AEC 回环检查在伪音频下只验证协议/记录/UI 更新；通过与否不代表真实声学回声消除效果。",
    "浏览器以 SpeechSynthesis/TTS 协议自动回执；真实设备播放、停播波形时刻与人工听感仍需 P7.1 人工验收。",
    "仍不能替代 P7.1/P7.2 真实设备正式门禁；不得用本报告声明语音 MVP 门禁通过。",
]


def _make_fake_wav(path: Path, ms: int = 2500, freq: float = 440.0, amp: float = 0.3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(16000 * ms / 1000.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        frames = b"".join(
            struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / 16000)))
            for i in range(n)
        )
        w.writeframes(frames)
    return path


def _http_json(port: int, path: str) -> dict[str, Any]:
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _server_args(scenario: str, port: int, session_dir: Path) -> list[str]:
    cmd = [
        sys.executable, "-m", "runtime.audio.server",
        "--host", "127.0.0.1", "--port", str(port),
        "--session-dir", str(session_dir),
        "--llm", "stub", "--asr", "stub", "--vad", "stub", "--tts", "browser",
        "--policy", "rule",
        "--stub-asr-phrase", "你好，请介绍一下你自己。",
    ]
    if scenario == "browser_ptt":
        cmd += [
            "--mode", "ptt", "--idle-timeout-s", "7",
            "--llm-reply", "好的，我听到了。",
            "--llm-chunk-delay-ms", "10", "--llm-chunk-chars", "2",
        ]
    elif scenario == "browser_aec_duplex":
        cmd += [
            "--mode", "duplex", "--aec-check",
            "--llm-reply", "好的。", "--llm-chunk-delay-ms", "0", "--llm-chunk-chars", "2",
        ]
    elif scenario == "browser_disconnect":
        cmd += [
            "--mode", "ptt",
            "--llm-reply", "好的，我听到了。",
            "--llm-chunk-delay-ms", "10", "--llm-chunk-chars", "2",
        ]
    return cmd


def _start_server(port: int, session_dir: Path, log_path: Path,
                  cmd: list[str]) -> tuple[subprocess.Popen, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, log_fh


def _stop_server(proc: subprocess.Popen | None, log_fh: Any) -> None:
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception:
        pass
    try:
        if log_fh is not None:
            log_fh.close()
    except Exception:
        pass


def _session_id_from_pill(page: Any) -> str:
    text = page.inner_text("#pillConn")
    return text.split("已连接", 1)[1].strip() if "已连接" in text else ""


def _run_browser_scenario(scenario: str, port: int, wav: Path,
                          state: dict[str, Any]) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    errors: list[str] = []
    result: dict[str, Any] = {"page_errors": errors}
    launch_args = [
        "--use-fake-device-for-media-stream",
        "--use-fake-ui-for-media-stream",
        "--use-file-for-fake-audio-capture=" + str(wav),
        "--autoplay-policy=no-user-gesture-required",
        "--no-sandbox",
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=launch_args)
        result["browser_version"] = browser.version
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://127.0.0.1:%d/" % port)
        page.click("#btnConnect")
        page.wait_for_function(
            "document.getElementById('pillConn').textContent.includes('已连接')", timeout=20000
        )
        result["session_id"] = _session_id_from_pill(page)
        result["connected"] = True
        if scenario == "browser_ptt":
            # 心跳保活：服务端 --idle-timeout-s 7；客户端每 5s ping；静默 9s 后应仍连接
            page.wait_for_timeout(9000)
            result["connected_after_idle"] = "已连接" in page.inner_text("#pillConn")
            result["metrics_after_idle"] = _http_json(port, "/metrics")
            page.dispatch_event("#btnTalk", "pointerdown")
            page.wait_for_timeout(1400)
            page.dispatch_event("#btnTalk", "pointerup")
            page.wait_for_function(
                "document.getElementById('transcript').textContent.includes('你好，请介绍一下你自己。')",
                timeout=15000,
            )
            page.wait_for_function(
                "document.getElementById('assistant').textContent.includes('好的，我听到了。')",
                timeout=15000,
            )
            page.wait_for_timeout(600)
            result["transcript"] = page.inner_text("#transcript")
            result["assistant"] = page.inner_text("#assistant")
            result["log"] = page.inner_text("#log")
        elif scenario == "browser_aec_duplex":
            result["mode_pill"] = page.inner_text("#pillMode")
            result["aec_pill_before"] = page.inner_text("#pillAec")
            page.click("#btnAec")
            page.wait_for_function(
                "document.getElementById('log').textContent.includes('aec_result')", timeout=20000
            )
            page.wait_for_timeout(500)
            result["aec_pill_after"] = page.inner_text("#pillAec")
            result["log"] = page.inner_text("#log")
        elif scenario == "browser_disconnect":
            state["stop_server"]()
            page.wait_for_function(
                "document.getElementById('hint').textContent.includes('连接已断开')", timeout=15000
            )
            result["hint"] = page.inner_text("#hint")
            result["pill_after_disconnect"] = page.inner_text("#pillConn")
            page.wait_for_timeout(2500)
            result["pill_after_wait"] = page.inner_text("#pillConn")
            result["log"] = page.inner_text("#log")
        page.wait_for_timeout(300)
        try:
            page.click("#btnEnd", timeout=1000)
        except Exception:
            pass
        browser.close()
    return result


def analyze_e2e(scenario: str, session_dir: Path, browser_result: dict[str, Any],
                error: str | None) -> dict[str, Any]:
    timeline_path = session_dir / "timeline.jsonl"
    row: dict[str, Any] = {
        "scenario": scenario,
        "session_id": session_dir.name,
        "session_dir": str(session_dir),
        "timeline": str(timeline_path),
        "error": error,
        "valid": timeline_path.exists(),
        "browser": {k: v for k, v in browser_result.items() if k not in ("log", "transcript", "assistant")},
        "log_tail": str(browser_result.get("log", ""))[-1200:],
    }
    records: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    if timeline_path.exists():
        records = load_timeline(timeline_path)
        for r in records:
            counts[str(r.get("type"))] = counts.get(str(r.get("type")), 0) + 1
        verified, verify_msg = verify_timeline(records)
        audit = audit_timeline(session_dir)
        align_checks = check_timeline(records)
        row.update({
            "timeline_verified": bool(verified),
            "timeline_verify_message": verify_msg,
            "audit_ok": bool(audit.get("ok")),
            "audit_errors": audit.get("errors", [])[:5],
            "align_status": overall(align_checks),
            "align_checks": [{"name": c.get("name"), "status": c.get("status")} for c in align_checks],
            "counts": counts,
            "n_records": len(records),
            "log_hash": records[-1].get("log_hash") if records else None,
        })
    else:
        row.update({"timeline_verified": False, "audit_ok": False, "align_status": "未通过",
                    "counts": {}, "n_records": 0, "log_hash": None})
    b = browser_result
    checks: list[tuple[str, bool]] = [
        ("no_page_error", not b.get("page_errors")),
        ("connected", bool(b.get("connected"))),
        ("timeline_exists", bool(row["valid"])),
        ("timeline_verified", bool(row.get("timeline_verified"))),
        ("session_audit_ok", bool(row.get("audit_ok"))),
        ("align_not_failed", row.get("align_status") != "未通过"),
    ]
    if scenario == "browser_ptt":
        log = str(b.get("log", ""))
        metrics = b.get("metrics_after_idle") or {}
        checks += [
            ("audio_capture_started", "音频采集已启动" in log),
            ("heartbeat_kept_alive", bool(b.get("connected_after_idle"))
             and int(metrics.get("active_sessions", 0)) == 1),
            ("vad_events", int(counts.get("vad", 0)) >= 2),
            ("asr_committed", int(counts.get("asr_committed", 0)) >= 1),
            ("transcript_visible", "你好，请介绍一下你自己。" in str(b.get("transcript", ""))),
            ("assistant_reply_visible", "好的，我听到了。" in str(b.get("assistant", ""))),
            ("agent_turn_completed", int((counts.get("agent_turn_start", 0))) >= 1
             and int(counts.get("agent_turn_end", 0)) >= 1),
        ]
    elif scenario == "browser_aec_duplex":
        log = str(b.get("log", ""))
        checks += [
            ("mode_duplex", "duplex" in str(b.get("mode_pill", ""))),
            ("aec_probe_recorded", int(counts.get("aec_probe_start", 0)) == 1),
            ("aec_result_recorded", int(counts.get("aec_result", 0)) == 1),
            ("aec_result_logged", "aec_result" in log),
            ("aec_pill_updated", str(b.get("aec_pill_after", "")) not in ("", "AEC 待检查")),
        ]
    elif scenario == "browser_disconnect":
        hint = str(b.get("hint", ""))
        checks += [
            ("disconnect_hint_shown", "连接已断开" in hint),
            ("playback_queue_cleared_hint", "清空缓冲队列" in hint),
            ("no_auto_retry_hint", "不会自动重试" in hint),
            ("stays_disconnected", "未连接" in str(b.get("pill_after_wait", ""))),
        ]
    row["checks"] = [{"name": n, "ok": bool(ok)} for n, ok in checks]
    row["ok"] = all(ok for _, ok in checks)
    return row


def run_scenario(scenario: str, args: argparse.Namespace, wav: Path, ts: str) -> dict[str, Any]:
    session_root = Path(args.session_dir)
    session_root.mkdir(parents=True, exist_ok=True)
    port = free_port()
    log_path = session_root / ("server-%s-%s.log" % (scenario, ts))
    cmd = _server_args(scenario, port, session_root)
    proc, log_fh = _start_server(port, session_root, log_path, cmd)
    holder: dict[str, Any] = {"proc": proc, "log_fh": log_fh, "stopped": False}

    def stop_server() -> None:
        if holder["stopped"]:
            return
        holder["stopped"] = True
        _stop_server(holder["proc"], holder["log_fh"])

    state: dict[str, Any] = {"stop_server": stop_server}
    browser_result: dict[str, Any] = {}
    error: str | None = None
    try:
        wait_health(port, proc, timeout=30.0)
        browser_result = _run_browser_scenario(scenario, port, wav, state)
    except Exception as exc:
        error = repr(exc)
    finally:
        stop_server()
    time.sleep(0.5)
    session_id = str(browser_result.get("session_id") or "")
    session_dir = session_root / session_id if session_id else session_root
    if not session_id:
        # 未拿到 session：尝试取本次新建的最新目录
        dirs = sorted(
            [d for d in session_root.iterdir() if d.is_dir() and d.name.startswith("p7-")],
            key=lambda d: d.stat().st_mtime, reverse=True,
        )
        if dirs:
            session_dir = dirs[0]
    row = analyze_e2e(scenario, session_dir, browser_result, error)
    row["server_log"] = str(log_path)
    return row


def render_report(metrics: dict[str, Any]) -> str:
    lines = ["# P7 浏览器伪媒体自动端到端报告（headless Chromium + fake audio）", ""]
    lines.append("> 生成：%s；浏览器：%s；Playwright：%s；场景：%s；**总体：%s**" % (
        metrics.get("created_at"), metrics.get("browser_version") or "-",
        metrics.get("playwright_version") or "-",
        " / ".join(SCENARIOS), "通过" if metrics.get("all_pass") else "未通过"))
    lines.append("> 定位：无需人工/真实设备的浏览器链路自动验证；**不替代** P7.1 人工验收与 P7.2 真实设备正式门禁。")
    lines.append("")
    lines.append("## 限制（务必阅读）")
    lines.append("")
    for note in metrics.get("limitations", []):
        lines.append("- " + note)
    lines.append("")
    lines.append("## 场景检查")
    lines.append("")
    lines.append("| 场景 | 判定 | 时间轴/审计/对齐 | 检查项 |")
    lines.append("|---|---|---|---|")
    for row in metrics.get("sessions", []):
        checks = "；".join(
            "%s=%s" % (c["name"], "通过" if c["ok"] else "未通过") for c in row.get("checks", []))
        tl = "%s/%s/%s" % (
            "通过" if row.get("timeline_verified") else "未通过",
            "通过" if row.get("audit_ok") else "未通过",
            row.get("align_status", "-"))
        lines.append("| %s | %s | %s | %s |" % (
            row.get("scenario"), "通过" if row.get("ok") else "未通过", tl, checks))
    lines.append("")
    lines.append("## 会话明细")
    lines.append("")
    lines.append("| 场景 | session_id | 记录数 | 错误 |")
    lines.append("|---|---|---|---|")
    for row in metrics.get("sessions", []):
        lines.append("| %s | %s | %d | %s |" % (
            row.get("scenario"), row.get("session_id"), int(row.get("n_records", 0)),
            (row.get("error") or "")[:100]))
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("bash scripts/run_p7_browser_e2e.sh")
    lines.append("# 依赖在 .cache（不入库）：pip install --target .cache/vendor playwright && \\")
    lines.append("#   PLAYWRIGHT_BROWSERS_PATH=.cache/ms-playwright python3 -m playwright install chromium")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7 浏览器伪媒体自动端到端（headless Chromium）")
    ap.add_argument("--scenario", action="append", choices=list(SCENARIOS), default=None,
                    help="可多次指定；默认全部场景")
    ap.add_argument("--session-dir", default=str(ROOT / ".cache" / "p7" / "sessions"))
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    started = time.monotonic()
    ts = time.strftime("%Y%m%d-%H%M%S")
    scenarios = args.scenario or list(SCENARIOS)
    base = ROOT / ".cache" / "p7" / "browser_e2e"
    wav = _make_fake_wav(base / "fake_440hz.wav")
    sessions: list[dict[str, Any]] = []
    browser_version = None
    for scenario in scenarios:
        row = run_scenario(scenario, args, wav, ts)
        sessions.append(row)
        browser_version = browser_version or row.get("browser", {}).get("browser_version")
    all_pass = all(s.get("ok") for s in sessions)
    try:
        from importlib.metadata import version as _pkg_version
        playwright_version = _pkg_version("playwright")
    except Exception:
        playwright_version = None
    metrics = {
        "suite": "p7-browser-e2e-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "browser_version": browser_version,
        "playwright_version": playwright_version,
        "scenarios": scenarios,
        "all_pass": bool(all_pass),
        "sessions": sessions,
        "limitations": LIMITATIONS,
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    text = render_report(metrics)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("P7 浏览器伪媒体端到端: %s（%d 场景，%.1fs）" % (
        "PASS" if all_pass else "FAIL", len(sessions), metrics["elapsed_s"]))
    for s in sessions:
        print("  %-22s %s" % (s.get("scenario"), "通过" if s.get("ok") else "未通过"))
        for c in s.get("checks", []):
            if not c["ok"]:
                print("    未通过:", c["name"])
        if s.get("error"):
            print("    error:", s["error"][:200])
    if args.metrics:
        print("  metrics ->", args.metrics)
    if args.report:
        print("  report  ->", args.report)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
