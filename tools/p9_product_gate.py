#!/usr/bin/env python3
"""P9.0 产品化门禁（本地可自动化部分）：并发会话、超限保护、监控埋点、隐私审核摘要、汇总报告。

只做 stub VAD/ASR/LLM + 浏览器 TTS 协议的并发/协议/指标验证；**不**声称语音 MVP 门禁通过
（真实设备人工验收、P7.2 真实设备门禁、真实 4B/网络抖动仍阻塞，见 docs/P9.md）。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/p9_product_gate.py --clients 4 --turns 2 \
      --metrics reports/p9_gate_metrics.json --report reports/p9_gate_report.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.audio_session import audit_timeline  # noqa: E402
from audit.privacy_check import run_privacy_audit  # noqa: E402
from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402
from tools.align_audio_timeline import check_timeline, overall  # noqa: E402
from tools.p7_latency_report import aggregate, analyze_session  # noqa: E402
from tools.p7_smoke import (  # noqa: E402
    WsClient,
    _auto_ack_tts,
    _wait_count,
    free_port,
    silence_frames,
    tone_frames,
    wait_health,
)
import websockets  # noqa: E402

BLOCKERS = [
    "P7.1 人工/设备验收（桌面 Chrome 真实麦克风/扬声器、安静房间 AEC 回环、Android/iPhone）未完成。",
    "P7.2 真实设备正式门禁与更多样本未完成（不得用 stub/模拟数字代替）。",
    "真实网络抖动/丢包测量与 WebRTC/Opus 评估延后（需真实设备与网络样本）。",
    "公网部署/隐私合规人工评审未做（本审核仅仓库级自动检查）。",
]
LIMITATIONS = [
    "并发/超限/监控用 stub VAD/ASR/LLM 与本地回环网络验证，不代表 4090 真实 4B 的吞吐/显存/延迟，也不代表真实网络条件。",
    "隐私/安全为仓库级自动检查（模式匹配+git 跟踪文件清单），不代替人工合规评审。",
    "延迟拆账复用 P7/P8 的 CPU/stub 基线；真实设备与真实 4B 网络抖动仍阻塞。",
]


def _http_json(port: int, path: str) -> dict[str, Any]:
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _nvidia_smi_memory() -> list[str] | None:
    """可选：采样 GPU 显存（仅 nvidia-smi 可用时有值；失败返回 None）。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
    except Exception:
        return None
    rows = [r.strip() for r in out.splitlines() if r.strip()]
    return rows or None


async def run_ptt_client(port: int, session_id: str, turns: int,
                         concurrency: int) -> dict[str, Any]:
    uri = "ws://127.0.0.1:%d/ws" % port
    async with websockets.connect(uri, max_size=None) as ws:
        client = WsClient(ws)
        await client.start()
        hello = await client.wait_for(lambda m: m.get("type") == "hello", 10)
        if hello is None:
            raise RuntimeError("未收到 hello")
        await client.send_json(
            {"type": "session_start", "session_id": session_id,
             "client": {"p9": True, "concurrency": concurrency}}
        )
        ready = await client.wait_any(lambda m: m.get("type") == "session_ready", 15)
        if ready is None:
            raise RuntimeError("未收到 session_ready")
        stop_ack = asyncio.Event()
        ack_task = asyncio.create_task(_auto_ack_tts(client, stop_ack))
        try:
            for i in range(1, turns + 1):
                await client.send_audio(tone_frames(640) + silence_frames(360))
                await client.send_json({"type": "ptt_up"})
                committed = await _wait_count(client, "asr_committed", i, 20)
                if committed is None:
                    raise RuntimeError("第 %d 轮未收到 asr_committed" % i)
                start = await _wait_count(client, "agent_turn_start", i, 20)
                if start is None:
                    raise RuntimeError("第 %d 轮未开始代理回合" % i)
                end = await _wait_count(client, "agent_turn_end", i, 20, status="completed")
                if end is None:
                    raise RuntimeError("第 %d 轮代理回合未完成" % i)
            await client.send_json({"type": "session_end"})
            end_msg = await client.wait_any(lambda m: m.get("type") == "session_end", 10)
            if end_msg is None:
                raise RuntimeError("未收到 session_end")
            return {"session_id": session_id, "turns": turns,
                    "log_hash": end_msg.get("log_hash")}
        finally:
            stop_ack.set()
            ack_task.cancel()
            try:
                await ack_task
            except (asyncio.CancelledError, Exception):
                pass
            await client.stop()


def _start_server(port: int, session_dir: Path, log_path: Path, args: argparse.Namespace,
                  extra_args: list[str] | None = None) -> tuple[subprocess.Popen, Any, dict[str, Any]]:
    llm_mode = str(getattr(args, "llm", "stub"))
    cmd = [
        sys.executable, "-m", "runtime.audio.server",
        "--host", "127.0.0.1", "--port", str(port),
        "--session-dir", str(session_dir),
        "--llm", llm_mode, "--asr", "stub", "--vad", "stub", "--tts", "browser",
        "--mode", "ptt", "--policy", "rule",
        "--stub-asr-phrase", "你好，请介绍一下你自己。",
        "--tick-ms", "80",
    ]
    if llm_mode == "stub":
        cmd += ["--llm-reply", "好的，我听到了。", "--llm-chunk-delay-ms", "5", "--llm-chunk-chars", "2"]
    else:
        cmd += [
            "--llm-model", str(getattr(args, "llm_model", "")),
            "--llm-device", str(getattr(args, "llm_device", "cuda")),
            "--llm-dtype", str(getattr(args, "llm_dtype", "bfloat16")),
            "--llm-adapter", str(getattr(args, "llm_adapter", "") or ""),
            "--llm-max-new-tokens", str(int(getattr(args, "llm_max_new_tokens", 64))),
        ]
    if extra_args:
        cmd += extra_args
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
    return proc, log_fh, {}


def _stop_server(proc: subprocess.Popen, log_fh: Any) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception:
        pass
    try:
        log_fh.close()
    except Exception:
        pass


def _wait_active_zero(port: int, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            last = _http_json(port, "/metrics")
            if int(last.get("active_sessions", 0)) == 0:
                return last
        except Exception:
            pass
        time.sleep(0.1)
    return last


async def _run_concurrent(port: int, session_root: Path, ts: str, clients: int,
                          turns: int) -> tuple[list[dict[str, Any]], dict[str, str]]:
    results: list[dict[str, Any]] = []
    errors: dict[str, str] = {}

    async def one(i: int) -> None:
        sid = "p9-conc-%s-c%d" % (ts, i)
        try:
            results.append(await run_ptt_client(port, sid, turns, clients))
        except Exception as exc:
            errors[sid] = repr(exc)

    await asyncio.gather(*(one(i) for i in range(clients)))
    return results, errors


def _analyze_sessions(session_root: Path, session_ids: list[str], turns: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sid in session_ids:
        session_dir = session_root / sid
        timeline_path = session_dir / "timeline.jsonl"
        row: dict[str, Any] = {
            "session_id": sid, "session_dir": str(session_dir), "exists": timeline_path.exists(),
        }
        if not timeline_path.exists():
            row.update({"ok": False, "timeline_verified": False, "audit_ok": False,
                        "align_status": "未通过", "n_turns": 0, "log_hash": None})
            out.append(row)
            continue
        records = load_timeline(timeline_path)
        verified, verify_msg = verify_timeline(records)
        audit = audit_timeline(session_dir)
        latency = analyze_session(session_dir)
        row.update({
            "ok": True,
            "timeline_verified": bool(verified),
            "timeline_verify_message": verify_msg,
            "audit_ok": bool(audit.get("ok")),
            "audit_errors": audit.get("errors", [])[:5],
            "align_status": overall(check_timeline(records)),
            "n_turns": latency.get("n_turns", 0),
            "turn_status": latency.get("turn_status", {}),
            "log_hash": latency.get("log_hash"),
            "n_records": len(records),
            "metrics": latency.get("metrics", {}),
            "n_bargein": latency.get("n_bargein", 0),
            "n_guard_yields": latency.get("n_guard_yields", 0),
            "n_user_speech_starts": latency.get("n_user_speech_starts", 0),
        })
        out.append(row)
    return out


def _monitoring_checks(metrics: dict[str, Any], health: dict[str, Any], clients: int,
                       llm: str = "stub") -> list[tuple[str, bool]]:
    required = [
        "ok", "service", "uptime_s", "active_sessions", "max_active_sessions",
        "sessions_started", "sessions_closed", "sessions_rejected", "sessions_degraded",
        "transport_lost", "close_reasons", "llm_preloaded", "llm_load_ms", "llm_warmup_ms",
        "mode", "policy", "vad", "asr", "tts", "llm",
    ]
    forbidden = ("text", "transcript", "words", "audio", "token", "tokens", "reply", "messages")
    flat_keys = set(metrics.keys())
    no_sensitive = not any(k in flat_keys for k in forbidden)
    health_ok = all(k in health for k in ("ok", "active_sessions", "max_active_sessions", "sessions_started"))
    config_echo = (
        metrics.get("mode") == "ptt"
        and metrics.get("policy") == "rule"
        and metrics.get("llm") == llm
    )
    return [
        ("metrics_fields_present", all(k in metrics for k in required)),
        ("metrics_no_transcript_audio_fields", no_sensitive),
        ("health_compat_fields", health_ok),
        ("metrics_config_echo", config_echo),
        ("metrics_sessions_started", int(metrics.get("sessions_started", -1)) == clients),
        ("metrics_sessions_closed", int(metrics.get("sessions_closed", -1)) == clients),
    ]


def run_gate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    ts = time.strftime("%Y%m%d-%H%M%S")
    session_root = Path(args.session_dir)
    session_root.mkdir(parents=True, exist_ok=True)
    clients = max(2, int(args.clients))
    turns = max(1, int(args.turns))
    llm_mode = str(getattr(args, "llm", "stub"))
    if llm_mode != "stub":
        if not (Path(args.llm_model) / "config.json").exists():
            raise SystemExit("缺少本地模型目录: %s" % args.llm_model)
        if getattr(args, "llm_adapter", "") and not Path(args.llm_adapter).exists():
            raise SystemExit("缺少 LoRA adapter: %s" % args.llm_adapter)
    gpu_memory: dict[str, Any] = {"before": _nvidia_smi_memory(), "with_llm": None, "after": None}

    # ---- 并发会话 ----
    port = free_port()
    log_path = session_root / ("server-p9-concurrency-%s.log" % ts)
    proc, log_fh, _ = _start_server(port, session_root, log_path, args)
    conc_errors: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    health: dict[str, Any] = {}
    conc_metrics: dict[str, Any] = {}
    try:
        health = wait_health(port, proc, timeout=args.timeout)
        results, conc_errors = asyncio.run(
            asyncio.wait_for(_run_concurrent(port, session_root, ts, clients, turns), timeout=args.timeout)
        )
        conc_metrics = _wait_active_zero(port, timeout=10.0)
        health_after = _http_json(port, "/health")
        gpu_memory["with_llm"] = _nvidia_smi_memory()
    except Exception as exc:
        conc_errors["server"] = repr(exc)
        health_after = {}
    finally:
        _stop_server(proc, log_fh)
    gpu_memory["after"] = _nvidia_smi_memory()

    session_ids = ["p9-conc-%s-c%d" % (ts, i) for i in range(clients)]
    sessions = _analyze_sessions(session_root, session_ids, turns)
    conc_checks: list[tuple[str, bool]] = [
        ("no_client_error", not conc_errors),
        ("all_sessions_returned", len(results) == clients),
        ("unique_session_ids", len({r["session_id"] for r in results}) == clients),
        ("sessions_have_timeline", all(s["exists"] for s in sessions)),
        ("all_timelines_verified", all(s.get("timeline_verified") for s in sessions)),
        ("all_session_audits_ok", all(s.get("audit_ok") for s in sessions)),
        ("all_align_not_failed", all(s.get("align_status") != "未通过" for s in sessions)),
        ("turns_completed", all(int((s.get("turn_status") or {}).get("completed", 0)) == turns for s in sessions)),
        ("active_sessions_zero", int(conc_metrics.get("active_sessions", -1)) == 0),
        ("sessions_started_match", int(conc_metrics.get("sessions_started", -1)) == clients),
        ("sessions_closed_match", int(conc_metrics.get("sessions_closed", -1)) == clients),
        ("no_transport_lost", int(conc_metrics.get("transport_lost", -1)) == 0),
        ("no_rejections_in_normal_run", int(conc_metrics.get("sessions_rejected", -1)) == 0),
    ]
    monitoring = _monitoring_checks(conc_metrics, health_after if health_after else health, clients, llm=llm_mode)

    # ---- 超限保护（--max-active-sessions 1，2 个并发会话）----
    port2 = free_port()
    log_path2 = session_root / ("server-p9-overload-%s.log" % ts)
    proc2, log_fh2, _ = _start_server(
        port2, session_root, log_path2, args, extra_args=["--max-active-sessions", "1"]
    )
    overload: dict[str, Any] = {
        "first_session_completed": False,
        "busy_error_received": False,
        "busy_code": None,
        "timeout": False,
        "error": None,
    }
    try:
        wait_health(port2, proc2, timeout=args.timeout)

        async def overload_run() -> dict[str, Any]:
            out: dict[str, Any] = {}
            uri = "ws://127.0.0.1:%d/ws" % port2
            async with websockets.connect(uri, max_size=None) as ws_a:
                ca = WsClient(ws_a)
                await ca.start()
                await ca.wait_for(lambda m: m.get("type") == "hello", 10)
                sid_a = "p9-overload-%s-a" % ts
                await ca.send_json({"type": "session_start", "session_id": sid_a,
                                    "client": {"p9": True}})
                ready_a = await ca.wait_any(lambda m: m.get("type") == "session_ready", 10)
                if ready_a is None:
                    raise RuntimeError("first session not ready")
                # 第二个连接应被拒绝
                async with websockets.connect(uri, max_size=None) as ws_b:
                    cb = WsClient(ws_b)
                    await cb.start()
                    await cb.wait_for(lambda m: m.get("type") == "hello", 10)
                    await cb.send_json({"type": "session_start", "session_id": "p9-overload-%s-b" % ts,
                                        "client": {"p9": True}})
                    err = await cb.wait_any(
                        lambda m: m.get("type") == "error" and m.get("code") == "server_busy", 10
                    )
                    out["busy_error_received"] = err is not None
                    out["busy_code"] = (err or {}).get("code")
                    await cb.stop()
                # 第一个会话应仍正常完成
                stop_ack = asyncio.Event()
                ack_task = asyncio.create_task(_auto_ack_tts(ca, stop_ack))
                try:
                    await ca.send_audio(tone_frames(640) + silence_frames(360))
                    await ca.send_json({"type": "ptt_up"})
                    committed = await _wait_count(ca, "asr_committed", 1, 15)
                    end = await _wait_count(ca, "agent_turn_end", 1, 15, status="completed")
                    out["first_session_completed"] = bool(committed and end)
                    await ca.send_json({"type": "session_end"})
                    end_msg = await ca.wait_any(lambda m: m.get("type") == "session_end", 10)
                    out["first_log_hash"] = (end_msg or {}).get("log_hash")
                finally:
                    stop_ack.set()
                    ack_task.cancel()
                    try:
                        await ack_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    await ca.stop()
            return out

        overload.update(asyncio.run(asyncio.wait_for(overload_run(), timeout=args.timeout)))
        time.sleep(0.3)
        over_metrics = _wait_active_zero(port2, timeout=10.0)
    except Exception as exc:
        overload["error"] = repr(exc)
        over_metrics = {}
    finally:
        _stop_server(proc2, log_fh2)
    overload_checks: list[tuple[str, bool]] = [
        ("no_error", not overload.get("error")),
        ("busy_error_received", bool(overload.get("busy_error_received"))),
        ("busy_code_server_busy", overload.get("busy_code") == "server_busy"),
        ("first_session_completed", bool(overload.get("first_session_completed"))),
        ("sessions_rejected_counter", int(over_metrics.get("sessions_rejected", 0)) >= 1),
        ("sessions_started_one", int(over_metrics.get("sessions_started", -1)) == 1),
        ("active_sessions_zero", int(over_metrics.get("active_sessions", -1)) == 0),
    ]
    overload_timeline = session_root / ("p9-overload-%s-a" % ts) / "timeline.jsonl"
    overload_timeline_ok = False
    if overload_timeline.exists():
        ok, _ = verify_timeline(load_timeline(overload_timeline))
        overload_timeline_ok = bool(ok)
    overload_checks.append(("first_timeline_verified", overload_timeline_ok))

    # ---- 隐私/安全审核 ----
    privacy = run_privacy_audit(ROOT)
    privacy_checks = [
        (c["name"], bool(c["ok"])) for c in privacy.get("checks", []) if c.get("gate")
    ]

    # ---- 延迟拆账（并发会话；stub/CPU 基线）----
    agg = aggregate([
        {
            "metrics": s.get("metrics", {}),
            "n_turns": s.get("n_turns", 0),
            "n_bargein": s.get("n_bargein", 0),
            "n_guard_yields": s.get("n_guard_yields", 0),
            "n_user_speech_starts": s.get("n_user_speech_starts", 0),
        }
        for s in sessions if s.get("exists")
    ])

    def _pack(items: list[tuple[str, bool]]) -> list[dict[str, Any]]:
        return [{"name": n, "ok": bool(ok)} for n, ok in items]

    concurrency_pass = all(ok for _, ok in conc_checks)
    overload_pass = all(ok for _, ok in overload_checks)
    monitoring_pass = all(ok for _, ok in monitoring)
    privacy_pass = bool(privacy.get("all_pass"))
    auto_pass = concurrency_pass and overload_pass and monitoring_pass and privacy_pass
    metrics: dict[str, Any] = {
        "suite": "p9-product-gate-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clients": clients,
        "turns": turns,
        "llm_config": {
            "mode": llm_mode,
            "model": args.llm_model if llm_mode != "stub" else "",
            "device": args.llm_device if llm_mode != "stub" else "",
            "dtype": args.llm_dtype if llm_mode != "stub" else "",
            "adapter": getattr(args, "llm_adapter", "") if llm_mode != "stub" else "",
            "max_new_tokens": args.llm_max_new_tokens if llm_mode != "stub" else None,
        },
        "gpu_memory": gpu_memory,
        "auto_pass": bool(auto_pass),
        "concurrency": {
            "ok": concurrency_pass,
            "checks": _pack(conc_checks),
            "results": results,
            "errors": conc_errors,
            "server_health": health,
            "server_metrics": conc_metrics,
            "sessions": [{k: v for k, v in s.items() if k != "metrics"} for s in sessions],
        },
        "overload": {
            "ok": overload_pass,
            "checks": _pack(overload_checks),
            "result": overload,
            "metrics": over_metrics,
        },
        "monitoring": {"ok": monitoring_pass, "checks": _pack(monitoring),
                       "metrics": conc_metrics, "health": health_after if health_after else health},
        "privacy": {
            "ok": privacy_pass,
            "checks": privacy.get("checks", []),
            "all_pass": privacy_pass,
        },
        "latency": agg,
        "blockers": BLOCKERS,
        "voice_mvp_exit": "阻塞（不宣称通过；需完成阻塞项）",
        "limitations": (
            list(LIMITATIONS)
            if llm_mode == "stub"
            else [
                "本报告为**真实本地 Transformers LLM（%s）+ stub VAD/ASR + 浏览器 TTS 协议**的并发自动测量；"
                "仍不是真实设备或正式门禁（真实设备播放/打断/AEC、网络抖动仍待）。" % llm_mode,
                "并发/超限/监控用真实本地 LLM + stub VAD/ASR + 浏览器 TTS 协议与本地回环网络验证；"
                "不代表真实网络条件或真实设备门禁。",
                "隐私/安全为仓库级自动检查（模式匹配+git 跟踪文件清单），不代替人工合规评审。",
                "延迟拆账为真实 4B 自动基线；真实设备与真实网络抖动仍阻塞。",
            ]
        ),
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    return metrics


def render_report(metrics: dict[str, Any]) -> str:
    llm_cfg = metrics.get("llm_config") or {}
    llm_mode = str(llm_cfg.get("mode") or "stub")
    title_kind = "P9.0 本地自动部分" if llm_mode == "stub" else (
        "真实本地 LLM（%s）并发自动；非正式门禁" % llm_mode)
    scope = "stub VAD/ASR/LLM + 浏览器 TTS 协议" if llm_mode == "stub" else (
        "真实本地 Transformers LLM（model=%s device=%s dtype=%s）+ stub VAD/ASR + 浏览器 TTS 协议" % (
            llm_cfg.get("model") or "-", llm_cfg.get("device") or "-", llm_cfg.get("dtype") or "-"))
    lines = ["# P9 产品化门禁报告（%s）" % title_kind, ""]
    lines.append("> 生成：%s；**自动部分：%s**；**语音 MVP 退出判定：%s**" % (
        metrics.get("created_at"),
        "通过" if metrics.get("auto_pass") else "未通过",
        metrics.get("voice_mvp_exit", "-")))
    lines.append("> 配置：clients=%d（并发会话）、turns=%d、%s、"
                 "本地回环网络；耗时 %.1fs。" % (
                     int(metrics.get("clients", 0)), int(metrics.get("turns", 0)), scope,
                     float(metrics.get("elapsed_s", 0.0))))
    lines.append("")
    lines.append("## 限制（务必阅读）")
    lines.append("")
    for note in metrics.get("limitations", []):
        lines.append("- " + note)
    lines.append("")
    lines.append("## 自动门禁判定")
    lines.append("")
    lines.append("| 维度 | 判定 | 检查项 |")
    lines.append("|---|---|---|")
    groups = [
        ("并发会话", metrics.get("concurrency", {})),
        ("超限保护", metrics.get("overload", {})),
        ("监控埋点", metrics.get("monitoring", {})),
        ("隐私/安全", metrics.get("privacy", {})),
    ]
    for title, group in groups:
        if title == "隐私/安全":
            items = group.get("checks", [])
            checks_txt = "；".join(
                "%s=%s" % (c.get("name"), "通过" if c.get("ok") else "未通过")
                for c in items if c.get("gate", True))
            ok = group.get("ok")
        else:
            checks_txt = "；".join(
                "%s=%s" % (c["name"], "通过" if c["ok"] else "未通过")
                for c in group.get("checks", []))
            ok = group.get("ok")
        lines.append("| %s | %s | %s |" % (title, "通过" if ok else "未通过", checks_txt))
    lines.append("")
    lines.append("## 并发会话明细")
    lines.append("")
    lines.append("| session_id | 记录 | 回合(完成/取消) | 时间轴 | 审计 | 对齐 | 错误 |")
    lines.append("|---|---|---|---|---|---|---|")
    err_map = metrics.get("concurrency", {}).get("errors", {})
    for s in metrics.get("concurrency", {}).get("sessions", []):
        ts = s.get("turn_status") or {}
        lines.append("| %s | %d | %d/%d | %s | %s | %s | %s |" % (
            s.get("session_id"), int(s.get("n_records", 0)),
            int(ts.get("completed", 0)), int(ts.get("cancelled", 0)),
            "通过" if s.get("timeline_verified") else "未通过",
            "通过" if s.get("audit_ok") else "未通过",
            s.get("align_status", "-"),
            (err_map.get(s.get("session_id")) or "")[:60]))
    lines.append("")
    lines.append("## 监控埋点（`/metrics`）")
    lines.append("")
    mon = metrics.get("monitoring", {}).get("metrics", {})
    lines.append("```json")
    lines.append(json.dumps(mon, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    gpu_mem = metrics.get("gpu_memory") or {}
    if any(gpu_mem.get(k) for k in ("before", "with_llm", "after")):
        lines.append("## GPU 显存采样（nvidia-smi；仅参考）")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(gpu_mem, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
    lines.append("## 隐私/安全审核")
    lines.append("")
    lines.append("| 检查 | 判定 | 说明 |")
    lines.append("|---|---|---|")
    for c in metrics.get("privacy", {}).get("checks", []):
        status = "通过" if c.get("ok") else "未通过"
        if not c.get("gate"):
            status = "信息项"
        lines.append("| %s | %s | %s |" % (c.get("name"), status, c.get("info", "")))
    lines.append("")
    lines.append("## 延迟拆账（%s；非真实设备/正式门禁）" % (
        "stub/CPU 基线" if llm_mode == "stub" else "真实本地 LLM 自动基线"))
    lines.append("")
    rows = (metrics.get("latency") or {}).get("metrics", {})
    if rows:
        lines.append("| 指标 | n | p50 | p95 | max |")
        lines.append("|---|---|---|---|---|")
        for key in sorted(rows):
            row = rows[key]
            lines.append("| %s | %d | %s | %s | %s |" % (
                key, int(row.get("n", 0)), row.get("p50"), row.get("p95"), row.get("max")))
    else:
        lines.append("（无指标）")
    lines.append("")
    lines.append("## 阻塞项（语音 MVP 退出未完成，不伪造成通过）")
    lines.append("")
    for b in metrics.get("blockers", []):
        lines.append("- " + b)
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("bash scripts/run_p9_gate.sh")
    lines.append("bash scripts/run_p8_gate.sh")
    lines.append("PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P9.0 产品化门禁（并发/超限/监控/隐私摘要）")
    ap.add_argument("--clients", type=int, default=4, help="并发会话数（默认 4）")
    ap.add_argument("--turns", type=int, default=2, help="每会话 ptt 轮数（默认 2）")
    ap.add_argument("--session-dir", default=str(ROOT / ".cache" / "p7" / "sessions"))
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--llm", choices=["stub", "transformers"], default="stub",
                    help="LLM 适配器：stub（默认，CPU）或 transformers（真实本地模型；需 4090 + 模型目录）")
    ap.add_argument("--llm-model", default=str(ROOT / ".cache" / "models" / "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--llm-device", default="cuda")
    ap.add_argument("--llm-dtype", default="bfloat16")
    ap.add_argument("--llm-adapter", default="", help="可选 LoRA adapter 路径（仅 transformers）")
    ap.add_argument("--llm-max-new-tokens", type=int, default=64)
    args = ap.parse_args(argv)
    metrics = run_gate(args)
    text = render_report(metrics)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("P9.0 产品化自动门禁: %s（并发 %d×%d 轮，%.1fs）" % (
        "PASS" if metrics["auto_pass"] else "FAIL",
        int(args.clients), int(args.turns), float(metrics["elapsed_s"])))
    for title, group in (
        ("concurrency", metrics["concurrency"]),
        ("overload", metrics["overload"]),
        ("monitoring", metrics["monitoring"]),
    ):
        print("  %-12s %s" % (title, "通过" if group["ok"] else "未通过"))
        for c in group["checks"]:
            if not c["ok"]:
                print("    未通过:", c["name"])
    print("  privacy      %s" % ("通过" if metrics["privacy"]["ok"] else "未通过"))
    print("  语音 MVP 退出：%s" % metrics["voice_mvp_exit"])
    if args.metrics:
        print("  metrics ->", args.metrics)
    if args.report:
        print("  report  ->", args.report)
    return 0 if metrics["auto_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
