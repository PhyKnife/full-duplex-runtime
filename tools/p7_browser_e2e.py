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

SCENARIOS = ("browser_ptt", "browser_aec_duplex", "browser_disconnect", "browser_pcm_playback", "browser_network_drop")
LIMITATIONS = [
    "本报告是 headless Chromium + 伪麦克风（合成 440Hz WAV）+ 服务端 stub VAD/ASR/LLM 的自动端到端结果；"
    "不是真实桌面 Chrome 麦克风/扬声器、安静房间 AEC、Android/iPhone 人工验收。",
    "浏览器 AEC 回环检查在伪音频下只验证协议/记录/UI 更新；通过与否不代表真实声学回声消除效果。",
    "浏览器以 SpeechSynthesis/TTS 协议自动回执；真实设备播放、停播波形时刻与人工听感仍需 P7.1 人工验收。",
    "`browser_pcm_playback` 使用服务端 Piper PCM + WebAudio（`ServerPcmPlayer`）；headless Chromium 下仍不是真实扬声器听感/真实网络，`playback_wall`/`playback_gap` 仅作相对比较（含调度/运行时开销）。",
    "`browser_network_drop` 通过本地代理在 `--net-cut-after-ms`（默认 2500ms）后主动断开 WebSocket（模拟网络中断，非真实网络丢包/断网）；随后手动重连并用新会话跑 1 轮 PTT，验证降级与重连恢复。",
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
    tts = "piper" if scenario == "browser_pcm_playback" else "browser"
    cmd = [
        sys.executable, "-m", "runtime.audio.server",
        "--host", "127.0.0.1", "--port", str(port),
        "--session-dir", str(session_dir),
        "--llm", "stub", "--asr", "stub", "--vad", "stub", "--tts", tts,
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
    elif scenario == "browser_pcm_playback":
        cmd += [
            "--mode", "ptt",
            "--llm-reply", "Hello. This is a local streaming text to speech test.",
            "--llm-chunk-delay-ms", "0", "--llm-chunk-chars", "64",
        ]
    elif scenario == "browser_network_drop":
        cmd += [
            "--mode", "ptt",
            "--llm-reply", "好的，我听到了。",
            "--llm-chunk-delay-ms", "10", "--llm-chunk-chars", "2",
        ]
    return cmd


def _net_active(args: argparse.Namespace) -> bool:
    return any(
        float(getattr(args, name, 0) or 0) > 0
        for name in ("net_delay_ms", "net_jitter_ms", "net_burst_pause_ms", "net_cut_after_ms")
    )


def _net_profile(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "active": _net_active(args),
        "delay_ms": float(getattr(args, "net_delay_ms", 0.0) or 0.0),
        "jitter_ms": float(getattr(args, "net_jitter_ms", 0.0) or 0.0),
        "burst_every_ms": float(getattr(args, "net_burst_every_ms", 0.0) or 0.0),
        "burst_pause_ms": float(getattr(args, "net_burst_pause_ms", 0.0) or 0.0),
        "cut_after_ms": float(getattr(args, "net_cut_after_ms", 0.0) or 0.0),
    }


def _wait_port(port: int, proc: subprocess.Popen, timeout: float = 10.0) -> None:
    import socket as _socket
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("抖动代理提前退出 code=%s" % proc.returncode)
        try:
            with _socket.create_connection(("127.0.0.1", int(port)), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError("抖动代理端口未就绪: %s" % port)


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
        ws_override = (state or {}).get("ws_url")
        if ws_override:
            page.add_init_script("window.P7_WS_URL = %s;" % json.dumps(str(ws_override)))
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
        elif scenario == "browser_pcm_playback":
            page.wait_for_timeout(400)
            page.dispatch_event("#btnTalk", "pointerdown")
            page.wait_for_timeout(1400)
            page.dispatch_event("#btnTalk", "pointerup")
            page.wait_for_function(
                "document.getElementById('transcript').textContent.includes('你好，请介绍一下你自己。')",
                timeout=20000,
            )
            page.wait_for_function(
                "document.getElementById('assistant').textContent.includes('Hello')",
                timeout=20000,
            )
            page.wait_for_function(
                "document.getElementById('log').textContent.includes('agent_turn_end')",
                timeout=30000,
            )
            page.wait_for_timeout(600)
            result["transcript"] = page.inner_text("#transcript")
            result["assistant"] = page.inner_text("#assistant")
            result["playback_status_after"] = page.inner_text("#playbackStatus")
            result["log"] = page.inner_text("#log")
        elif scenario == "browser_network_drop":
            old_sid = result["session_id"]
            page.wait_for_function(
                "document.getElementById('hint').textContent.includes('连接已断开')", timeout=15000
            )
            result["drop_hint"] = page.inner_text("#hint")
            result["pill_after_drop"] = page.inner_text("#pillConn")
            page.wait_for_timeout(2500)
            result["pill_after_wait"] = page.inner_text("#pillConn")
            page.click("#btnConnect")
            page.wait_for_function(
                "old => document.getElementById('pillConn').textContent.includes('已连接')"
                " && !document.getElementById('pillConn').textContent.includes(old)",
                arg=old_sid, timeout=20000,
            )
            result["reconnected"] = True
            result["session_id_before_drop"] = old_sid
            result["session_id"] = _session_id_from_pill(page)
            page.wait_for_timeout(400)
            page.dispatch_event("#btnTalk", "pointerdown")
            page.wait_for_timeout(1400)
            page.dispatch_event("#btnTalk", "pointerup")
            page.wait_for_function(
                "document.getElementById('transcript').textContent.includes('你好，请介绍一下你自己。')",
                timeout=20000,
            )
            page.wait_for_function(
                "document.getElementById('assistant').textContent.includes('好的，我听到了。')",
                timeout=20000,
            )
            page.wait_for_function(
                "document.getElementById('log').textContent.includes('agent_turn_end')",
                timeout=30000,
            )
            page.wait_for_timeout(600)
            result["transcript"] = page.inner_text("#transcript")
            result["assistant"] = page.inner_text("#assistant")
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
            # 等客户端收到服务端 session_end 再关页面（避免网络延迟/立刻关页导致服务端记为 transport_lost）
            page.wait_for_function(
                "document.getElementById('log').textContent.includes('session_end')", timeout=3000
            )
            result["session_end_seen"] = True
        except Exception:
            result["session_end_seen"] = False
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
    if scenario == "browser_pcm_playback" and records:
        chunk_bytes = sum(int(r.get("n_bytes") or 0) for r in records if r.get("type") == "tts_chunk")
        audio_ms = chunk_bytes / 2 / 16000.0 * 1000.0
        starts = [r for r in records if r.get("type") == "playback_event" and r.get("event") == "started"]
        ends = [r for r in records if r.get("type") == "playback_event" and r.get("event") in ("ended", "stopped")]
        row["server_tts_audio_ms"] = round(audio_ms, 1)
        if starts and ends:
            wall = int(ends[-1]["t_ms"]) - int(starts[0]["t_ms"])
            row["playback_wall_ms"] = wall
            row["playback_gap_ms"] = round(wall - audio_ms, 1)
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
    elif scenario == "browser_pcm_playback":
        log = str(b.get("log", ""))
        play_events = [r for r in records if r.get("type") == "playback_event"]
        align_checks = row.get("align_checks", [])
        checks += [
            ("tts_mode_piper", "tts=piper" in log),
            ("transcript_visible", "你好，请介绍一下你自己。" in str(b.get("transcript", ""))),
            ("assistant_reply_visible", "Hello" in str(b.get("assistant", ""))),
            ("tts_text", int(counts.get("tts_text", 0)) >= 1),
            ("tts_chunks_present", int(counts.get("tts_chunk", 0)) >= 1),
            ("agent_turn_completed", "agent_turn_end" in log and "status=completed" in log),
            ("playback_started_reported", any(p.get("event") == "started" for p in play_events)),
            ("playback_ended_reported", any(p.get("event") in ("ended", "stopped") for p in play_events)),
            ("playback_position_pass",
             any(c.get("name") == "playback_position" and c.get("status") == "通过" for c in align_checks)),
        ]
    if scenario == "browser_network_drop":
        log = str(b.get("log", ""))
        drop_hint = str(b.get("drop_hint", ""))
        checks += [
            ("disconnect_hint_shown", "连接已断开" in drop_hint),
            ("playback_queue_cleared_hint", "清空缓冲队列" in drop_hint),
            ("no_auto_retry_hint", "不会自动重试" in drop_hint),
            ("stays_disconnected", "未连接" in str(b.get("pill_after_wait", ""))),
            ("manual_reconnect_new_session",
             bool(b.get("reconnected"))
             and bool(b.get("session_id")) and b.get("session_id") != b.get("session_id_before_drop")),
            ("recovered_audio_capture_started", "音频采集已启动" in log),
            ("recovered_vad_events", int(counts.get("vad", 0)) >= 2),
            ("recovered_asr_committed", int(counts.get("asr_committed", 0)) >= 1),
            ("recovered_transcript_visible", "你好，请介绍一下你自己。" in str(b.get("transcript", ""))),
            ("recovered_assistant_reply_visible", "好的，我听到了。" in str(b.get("assistant", ""))),
            ("recovered_agent_turn_completed", "agent_turn_end" in log and "status=completed" in log),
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
    net_profile = _net_profile(args)
    if scenario == "browser_network_drop":
        if net_profile["cut_after_ms"] <= 0:
            net_profile["cut_after_ms"] = 2500.0
        net_profile["active"] = True
    proxy_proc: subprocess.Popen | None = None
    proxy_log_fh: Any = None
    try:
        wait_health(port, proc, timeout=30.0)
        if net_profile["active"]:
            proxy_port = free_port()
            proxy_log_path = session_root / ("proxy-%s-%s.log" % (scenario, ts))
            proxy_log_fh = open(proxy_log_path, "w", encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            proxy_proc = subprocess.Popen(
                [
                    sys.executable, str(ROOT / "tools" / "p8_jitter_proxy.py"),
                    "--listen-port", str(proxy_port), "--upstream-port", str(port),
                    "--delay-ms", str(net_profile["delay_ms"]),
                    "--jitter-ms", str(net_profile["jitter_ms"]),
                    "--burst-every-ms", str(net_profile["burst_every_ms"] or 2000.0),
                    "--burst-pause-ms", str(net_profile["burst_pause_ms"]),
                    "--cut-after-ms", str(net_profile.get("cut_after_ms") or 0.0),
                ],
                cwd=str(ROOT), env=env, stdout=proxy_log_fh, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _wait_port(proxy_port, proxy_proc, timeout=10.0)
            state["ws_url"] = "ws://127.0.0.1:%d/ws" % proxy_port
            state["net_profile"] = net_profile
        browser_result = _run_browser_scenario(scenario, port, wav, state)
    except Exception as exc:
        error = repr(exc)
    finally:
        if proxy_proc is not None:
            try:
                if proxy_proc.poll() is None:
                    proxy_proc.terminate()
                    try:
                        proxy_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proxy_proc.kill()
                        proxy_proc.wait(timeout=5)
            except Exception:
                pass
        if proxy_log_fh is not None:
            try:
                proxy_log_fh.close()
            except Exception:
                pass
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
    row["net_profile"] = net_profile
    return row


def render_report(metrics: dict[str, Any]) -> str:
    lines = ["# P7 浏览器伪媒体自动端到端报告（headless Chromium + fake audio）", ""]
    lines.append("> 生成：%s；浏览器：%s；Playwright：%s；场景：%s；**总体：%s**" % (
        metrics.get("created_at"), metrics.get("browser_version") or "-",
        metrics.get("playwright_version") or "-",
        " / ".join(SCENARIOS), "通过" if metrics.get("all_pass") else "未通过"))
    lines.append("> 定位：无需人工/真实设备的浏览器链路自动验证；**不替代** P7.1 人工验收与 P7.2 真实设备正式门禁。")
    net = metrics.get("net_profile") or {}
    if net.get("active"):
        lines.append("> **网络注入（本地模拟，非真实网络）**：浏览器 WebSocket 经 `tools/p8_jitter_proxy.py` 注入单向 delay=%sms + jitter=0..%sms + 每 %sms 停顿 %sms（WebSocket/TCP 不丢消息）；检查项/口径不变，未通过用于量化余量，不作正式门禁结论。" % (
            net.get("delay_ms"), net.get("jitter_ms"), net.get("burst_every_ms"), net.get("burst_pause_ms")))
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
    ap.add_argument("--net-delay-ms", type=float, default=0.0, help="本地抖动代理单方向固定延迟（毫秒；>0 才启用注入）")
    ap.add_argument("--net-jitter-ms", type=float, default=0.0, help="本地抖动代理单方向随机抖动上限（毫秒）")
    ap.add_argument("--net-burst-every-ms", type=float, default=2000.0, help="突发停顿周期（毫秒）")
    ap.add_argument("--net-burst-pause-ms", type=float, default=0.0, help="每个周期的突发停顿窗口（毫秒）")
    ap.add_argument("--net-cut-after-ms", type=float, default=0.0,
                    help="代理建立连接后 N ms 主动断开（模拟网络中断；browser_network_drop 默认 2500）")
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
    net_profile = _net_profile(args)
    limitations = list(LIMITATIONS)
    if net_profile["active"]:
        limitations.insert(
            0,
            "**本地网络注入（非真实网络）**：浏览器 WebSocket 经 `tools/p8_jitter_proxy.py` 注入单向延迟 %sms + 抖动 0..%sms + 每 %sms 停顿 %sms（WebSocket/TCP 不丢消息）；"
            "检查项/口径不变；注入下未通过用于量化余量，不能当作正式门禁结论。" % (
                net_profile["delay_ms"], net_profile["jitter_ms"],
                net_profile["burst_every_ms"], net_profile["burst_pause_ms"]),
        )
    metrics = {
        "suite": "p7-browser-e2e-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "browser_version": browser_version,
        "playwright_version": playwright_version,
        "scenarios": scenarios,
        "net_profile": net_profile,
        "all_pass": bool(all_pass),
        "sessions": sessions,
        "limitations": limitations,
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
