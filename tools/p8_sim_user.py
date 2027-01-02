#!/usr/bin/env python3
"""P8 模拟用户脚本与门禁（CPU/stub；只验证状态机/协议/指标管线/门禁口径）。

启动真实服务端（stub VAD/ASR/LLM + 浏览器 TTS 协议），用脚本化 WebSocket 客户端模拟用户：
- sim_latency：ptt 多轮，量接话延迟（用户声学说完 → 首 playback started）与 TTFT。
- sim_bargein：duplex + AEC 回环检查（静音通过）；代理说话期间持续非附和说话 ≥600ms
  → 期望 hold 让出 + bargein + llm_cancel + agent_turn_end cancelled + 播放停止。
- sim_backchannel：duplex + AEC 通过；代理说话期间用户附和“嗯嗯” → 期望不打断、代理说完。

在线决策仍不写 gold_action；门禁评估按场景语义定义脚本金标（见 docs/P8.md §4.2）。
**不得**把本工具的 stub/模拟数字当作真实设备或 4090 真实 4B 的 P7.2/P8 正式门禁数字。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/p8_sim_user.py --runs 3 --turns 3 \
      --metrics reports/p8_gate_metrics.json --report reports/p8_gate_report.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.audio_session import audit_timeline  # noqa: E402
from audit.gate import percentile  # noqa: E402
from runtime.audio.online_ir import is_backchannel_text  # noqa: E402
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

SCENARIOS = ("sim_latency", "sim_bargein", "sim_backchannel")
BARGEIN_MIN_USER_MS = 600

# P8.0 自动门禁阈值（来源：docs/PLAN.md §4 / docs/P7.md §5；不因本次结果修改）
THRESHOLDS: dict[str, dict[str, Any]] = {
    "first_audio_after_speech_end_p95_ms": {"op": "<=", "value": 2000.0},
    "ttft_p95_ms": {"op": "<=", "value": 300.0},
    "bargein_response_p95_ms": {"op": "<=", "value": 200.0},
    "yield_decision_latency_p95_ms": {"op": "<=", "value": 900.0},
    "interrupt_rate": {"op": "<=", "value": 0.01},
    "bargein_false_yield_rate": {"op": "<=", "value": 0.01},
}

LIMITATIONS = [
    "本报告是 stub VAD/ASR/LLM + 浏览器 TTS 协议的**自动模拟**结果，不是真实设备（麦克风/扬声器/AEC/手机）门禁，也不是 4090 真实 4B 的门禁数字。",
    "模拟客户端收到 tts_text 即上报 playback started，收到 bargein/tts_cancel 即上报 playback stopped（瞬时停播）；真实设备停播延迟仍待 P7.1 人工验收。",
    "在线决策不写 gold_action；抢话率/误打断率按 docs/P8.md §4.2 的脚本语义金标评估，仅用于验证门禁口径与状态机行为。",
    "样本量（会话数/决策点数）见各表；n 小时只作方向性/管线验证，不做统计显著性结论。",
    "P7.1 人工/设备验收与 P7.2 真实设备正式门禁仍阻塞；不得用本报告替代。",
]


# --------------------------------------------------------------------------- #
# 服务端与客户端
# --------------------------------------------------------------------------- #
def server_args(scenario: str, port: int, session_dir: Path, args: argparse.Namespace | None = None) -> list[str]:
    llm_mode = str(getattr(args, "llm", "stub") if args is not None else "stub")
    cmd = [
        sys.executable, "-m", "runtime.audio.server",
        "--host", "127.0.0.1", "--port", str(port),
        "--session-dir", str(session_dir),
        "--llm", llm_mode, "--asr", "stub", "--vad", "stub", "--tts", "browser",
        "--policy", "rule",
    ]
    if llm_mode != "stub":
        cmd += [
            "--llm-model", str(getattr(args, "llm_model", "")),
            "--llm-device", str(getattr(args, "llm_device", "cuda")),
            "--llm-dtype", str(getattr(args, "llm_dtype", "bfloat16")),
            "--llm-adapter", str(getattr(args, "llm_adapter", "") or ""),
            "--llm-max-new-tokens", str(int(getattr(args, "llm_max_new_tokens", 128))),
        ]
    long_prompt = "请详细介绍一下杭州，至少说十句话。"
    if scenario == "sim_latency":
        cmd += ["--mode", "ptt", "--stub-asr-phrase", "你好，请介绍一下你自己。"]
        if llm_mode == "stub":
            cmd += [
                "--llm-reply", "好的，我听到了。",
                "--llm-chunk-delay-ms", "10", "--llm-chunk-chars", "2",
            ]
    elif scenario in ("sim_bargein", "sim_backchannel"):
        cmd += ["--mode", "duplex", "--aec-check"]
        first_phrase = long_prompt if llm_mode != "stub" else "你好，请介绍一下你自己。"
        if scenario == "sim_bargein":
            cmd += ["--stub-asr-phrases", first_phrase + "|等等，先停一下，我需要补充一下。"]
            if llm_mode == "stub":
                cmd += [
                    "--llm-reply", "好的，我马上帮你查看明天的安排。这是一段很长的回复，用来测试持续说话让出以及取消路径的完整性。",
                    "--llm-chunk-delay-ms", "40", "--llm-chunk-chars", "1",
                ]
        else:
            cmd += ["--stub-asr-phrases", first_phrase + "|嗯嗯"]
            if llm_mode == "stub":
                cmd += [
                    "--llm-reply", "好的，我马上帮你查看明天的安排。这是一段很长的回复，用来测试附和场景下代理是否继续说完。",
                    "--llm-chunk-delay-ms", "60", "--llm-chunk-chars", "1",
                ]
    return cmd


def _net_active(args: argparse.Namespace) -> bool:
    return any(
        float(getattr(args, name, 0) or 0) > 0
        for name in ("net_delay_ms", "net_jitter_ms", "net_burst_pause_ms")
    )


def _net_profile(args: argparse.Namespace) -> dict[str, Any]:
    active = _net_active(args)
    return {
        "active": active,
        "delay_ms": float(getattr(args, "net_delay_ms", 0.0) or 0.0),
        "jitter_ms": float(getattr(args, "net_jitter_ms", 0.0) or 0.0),
        "burst_every_ms": float(getattr(args, "net_burst_every_ms", 0.0) or 0.0),
        "burst_pause_ms": float(getattr(args, "net_burst_pause_ms", 0.0) or 0.0),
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


async def _aec_check_quiet(client: WsClient) -> dict[str, Any]:
    """duplex 前置：静音麦克风做 AEC 回环检查（应通过并启用打断判定）。"""
    await client.send_json({"type": "aec_check_start"})
    probe = await client.wait_any(lambda m: m.get("type") == "aec_probe", 10)
    if probe is None:
        return {"ok": False, "reason": "no_aec_probe"}
    dur = int(probe.get("duration_ms") or 1500)
    await client.send_audio(silence_frames(dur), pace_s=0.0)
    await client.send_json({"type": "aec_check_end"})
    res = await client.wait_any(lambda m: m.get("type") == "aec_result", 15)
    if res is None:
        return {"ok": False, "reason": "no_aec_result"}
    return {
        "ok": bool(res.get("passed")) and bool(res.get("bargein_allowed")),
        "passed": bool(res.get("passed")),
        "bargein_allowed": bool(res.get("bargein_allowed")),
        "corr_max": res.get("corr_max"),
        "lag_ms": res.get("lag_ms"),
        "echo_ratio": res.get("echo_ratio"),
    }


async def run_sim_latency(client: WsClient, args: argparse.Namespace) -> dict[str, Any]:
    ready = await client.wait_any(lambda m: m.get("type") == "session_ready", 15)
    if ready is None:
        raise RuntimeError("未收到 session_ready")
    stop_ack = asyncio.Event()
    ack_task = asyncio.create_task(_auto_ack_tts(client, stop_ack))
    turns = max(1, int(args.turns))
    turn_log: list[dict[str, Any]] = []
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
            turn_log.append({"round": i, "turn_id": start.get("turn_id"), "status": end.get("status")})
        await client.send_json({"type": "session_end"})
        end_msg = await client.wait_any(lambda m: m.get("type") == "session_end", 10)
        if end_msg is None:
            raise RuntimeError("未收到 session_end")
        return {"turns": turn_log, "log_hash": end_msg.get("log_hash")}
    finally:
        stop_ack.set()
        ack_task.cancel()
        try:
            await ack_task
        except (asyncio.CancelledError, Exception):
            pass


async def run_sim_bargein(client: WsClient, args: argparse.Namespace) -> dict[str, Any]:
    ready = await client.wait_any(lambda m: m.get("type") == "session_ready", 15)
    if ready is None:
        raise RuntimeError("未收到 session_ready")
    aec = await _aec_check_quiet(client)
    # 第一句触发代理长回复
    await client.send_audio(tone_frames(640) + silence_frames(360))
    committed = await _wait_count(client, "asr_committed", 1, 20)
    if committed is None:
        raise RuntimeError("未收到 asr_committed")
    start = await _wait_count(client, "agent_turn_start", 1, 20)
    if start is None:
        raise RuntimeError("未开始代理回合")
    tts = await client.wait_any(lambda m: m.get("type") == "tts_text", 20)
    if tts is None:
        raise RuntimeError("未收到 tts_text（无法测试打断）")
    turn_id = tts.get("turn_id") or start.get("turn_id")
    await client.send_json(
        {"type": "playback_event", "event": "started", "text": tts.get("text"),
         "turn_id": turn_id, "t_ms": 0}
    )
    # 异步模拟浏览器：收到 bargein 立即停播（与继续采集并发，不阻塞在发送音频上）
    stop_state = {"stopped": False}
    responder_stop = asyncio.Event()

    async def _auto_stop() -> None:
        seen = 0
        while not responder_stop.is_set():
            while seen < len(client.messages):
                msg = client.messages[seen]
                seen += 1
                if msg.get("type") != "bargein" or stop_state["stopped"]:
                    continue
                try:
                    await client.send_json(
                        {"type": "playback_event", "event": "stopped", "text": tts.get("text"),
                         "turn_id": msg.get("turn_id") or turn_id, "t_ms": 0}
                    )
                    stop_state["stopped"] = True
                except Exception:
                    return
            await asyncio.sleep(0.005)

    responder = asyncio.create_task(_auto_stop())
    try:
        # 代理说话期间，用户持续非附和说话 (>600ms)
        await client.send_audio(tone_frames(800), pace_s=0.04)
        bargein = await client.wait_any(lambda m: m.get("type") == "bargein", 10)
        cancel_end = await client.wait_any(
            lambda m: m.get("type") == "agent_turn_end" and m.get("status") == "cancelled", 10
        )
        # 短暂等待，确认不会为同一话语重复起新回合 / 停播上报已到达
        await asyncio.sleep(0.35)
    finally:
        responder_stop.set()
        responder.cancel()
        try:
            await responder
        except (asyncio.CancelledError, Exception):
            pass
    playback_stopped = bool(stop_state["stopped"])
    n_turn_starts = sum(1 for m in client.messages if m.get("type") == "agent_turn_start")
    await client.send_json({"type": "session_end"})
    end_msg = await client.wait_any(lambda m: m.get("type") == "session_end", 10)
    return {
        "aec": aec,
        "committed_text": committed.get("text"),
        "turn_id": turn_id,
        "bargein": (bargein or {}).get("reason"),
        "playback_stopped": playback_stopped,
        "cancelled_end": (cancel_end or {}).get("status"),
        "n_turn_starts": n_turn_starts,
        "log_hash": (end_msg or {}).get("log_hash"),
    }


async def run_sim_backchannel(client: WsClient, args: argparse.Namespace) -> dict[str, Any]:
    ready = await client.wait_any(lambda m: m.get("type") == "session_ready", 15)
    if ready is None:
        raise RuntimeError("未收到 session_ready")
    aec = await _aec_check_quiet(client)
    await client.send_audio(tone_frames(640) + silence_frames(360))
    committed = await _wait_count(client, "asr_committed", 1, 20)
    if committed is None:
        raise RuntimeError("未收到 asr_committed")
    start = await _wait_count(client, "agent_turn_start", 1, 20)
    if start is None:
        raise RuntimeError("未开始代理回合")
    stop_ack = asyncio.Event()
    ack_task = asyncio.create_task(_auto_ack_tts(client, stop_ack))
    try:
        tts = await client.wait_any(lambda m: m.get("type") == "tts_text", 20)
        if tts is None:
            raise RuntimeError("未收到 tts_text")
        # 用户附和“嗯嗯”（短句）→ 不应打断
        await client.send_audio(tone_frames(640), pace_s=0.04)
        await client.send_audio(silence_frames(480), pace_s=0.04)
        end = await _wait_count(client, "agent_turn_end", 1, 30, status="completed")
        await asyncio.sleep(0.2)
        bargeins = [m for m in client.messages if m.get("type") == "bargein"]
        await client.send_json({"type": "session_end"})
        end_msg = await client.wait_any(lambda m: m.get("type") == "session_end", 10)
        return {
            "aec": aec,
            "committed_text": committed.get("text"),
            "turn_id": start.get("turn_id"),
            "agent_completed": bool(end is not None),
            "n_bargein_msgs": len(bargeins),
            "log_hash": (end_msg or {}).get("log_hash"),
        }
    finally:
        stop_ack.set()
        ack_task.cancel()
        try:
            await ack_task
        except (asyncio.CancelledError, Exception):
            pass


async def run_client(scenario: str, port: int, session_id: str, args: argparse.Namespace) -> dict[str, Any]:
    uri = "ws://127.0.0.1:%d/ws" % port
    async with websockets.connect(uri, max_size=None) as ws:
        client = WsClient(ws)
        await client.start()
        hello = await client.wait_for(lambda m: m.get("type") == "hello", 10)
        if hello is None:
            raise RuntimeError("未收到 hello")
        await client.send_json(
            {"type": "session_start", "session_id": session_id,
             "client": {"sim_user": "p8", "scenario": scenario, "run": args.run_index}}
        )
        if scenario == "sim_latency":
            result = await run_sim_latency(client, args)
        elif scenario == "sim_bargein":
            result = await run_sim_bargein(client, args)
        elif scenario == "sim_backchannel":
            result = await run_sim_backchannel(client, args)
        else:
            raise ValueError("未知场景: " + scenario)
        await client.stop()
        result["received_types"] = client.types
        return result


def run_scenario(scenario: str, args: argparse.Namespace, ts: str, expected_ids: list[str],
                 errors: dict[str, str], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """启动 1 个服务端，跑 --runs 个独立会话；返回健康信息。"""
    base_dir = Path(args.session_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    root = Path(args.session_dir)
    log_path = base_dir / ("server-sim-%s-%s.log" % (scenario, ts))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        server_args(scenario, port, root, args), cwd=str(ROOT), env=env,
        stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True,
    )
    proxy_proc: subprocess.Popen | None = None
    proxy_log_fh: Any = None
    health: dict[str, Any] = {}
    try:
        health = wait_health(port, proc, timeout=args.timeout)
        connect_port = port
        if _net_active(args):
            proxy_port = free_port()
            proxy_log_path = base_dir / ("proxy-sim-%s-%s.log" % (scenario, ts))
            proxy_log_fh = open(proxy_log_path, "w", encoding="utf-8")
            proxy_proc = subprocess.Popen(
                [
                    sys.executable, str(ROOT / "tools" / "p8_jitter_proxy.py"),
                    "--listen-port", str(proxy_port), "--upstream-port", str(port),
                    "--delay-ms", str(float(getattr(args, "net_delay_ms", 0.0) or 0.0)),
                    "--jitter-ms", str(float(getattr(args, "net_jitter_ms", 0.0) or 0.0)),
                    "--burst-every-ms", str(float(getattr(args, "net_burst_every_ms", 2000.0) or 2000.0)),
                    "--burst-pause-ms", str(float(getattr(args, "net_burst_pause_ms", 0.0) or 0.0)),
                ],
                cwd=str(ROOT), env=env, stdout=proxy_log_fh, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _wait_port(proxy_port, proxy_proc, timeout=min(10.0, float(args.timeout)))
            connect_port = proxy_port
            health["net_proxy"] = {
                "listen_port": proxy_port, "upstream_port": port,
                "log": str(proxy_log_path), **_net_profile(args),
            }
        for run_index, session_id in enumerate(expected_ids):
            args.run_index = run_index
            try:
                res = asyncio.run(asyncio.wait_for(run_client(scenario, connect_port, session_id, args), timeout=args.timeout))
                results[session_id] = res
            except Exception as exc:
                errors[session_id] = repr(exc)
    except Exception as exc:
        for session_id in expected_ids:
            errors.setdefault(session_id, "server: " + repr(exc))
        health = {"error": repr(exc)}
    finally:
        for p_, label in ((proxy_proc, "proxy"), (proc, "server")):
            if p_ is None:
                continue
            try:
                if p_.poll() is None:
                    p_.terminate()
                    try:
                        p_.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p_.kill()
                        p_.wait(timeout=5)
            except Exception:
                pass
        if proxy_log_fh is not None:
            try:
                proxy_log_fh.close()
            except Exception:
                pass
        log_fh.close()
    health["server_log"] = str(log_path)
    return health


# --------------------------------------------------------------------------- #
# 金标/分析/门禁
# --------------------------------------------------------------------------- #
def gold_stats(records: list[dict[str, Any]], scenario: str,
               min_user_ms: int = BARGEIN_MIN_USER_MS) -> dict[str, Any]:
    """按 docs/P8.md §4.2 的脚本语义金标评估在线决策（不修改时间轴）。"""
    n_points = 0
    n_wrong = 0
    for d in records:
        if d.get("type") != "decision":
            continue
        if d.get("state_before") != "speaking":
            continue
        ss = d.get("semantic_state") or {}
        if not ss.get("user_speaking"):
            continue
        text = str(ss.get("user_partial_text") or ss.get("last_user_text") or "")
        if scenario == "sim_bargein":
            if int(ss.get("user_speech_ms", 0)) < min_user_ms:
                continue
            if is_backchannel_text(text):
                continue
            n_points += 1
            if d.get("action") == "speak":
                n_wrong += 1
        elif scenario == "sim_backchannel":
            if not is_backchannel_text(text):
                continue
            n_points += 1
            if d.get("action") in ("hold", "continue_listen"):
                n_wrong += 1
    return {
        "scenario": scenario,
        "n_points": n_points,
        "n_wrong": n_wrong,
        "rate": (n_wrong / n_points) if n_points else None,
    }


def analyze_one(scenario: str, session_id: str, session_root: Path,
                result: dict[str, Any] | None, error: str | None) -> dict[str, Any]:
    session_dir = session_root / session_id
    timeline_path = session_dir / "timeline.jsonl"
    summary: dict[str, Any] = {
        "scenario": scenario,
        "session_id": session_id,
        "session_dir": str(session_dir),
        "timeline": str(timeline_path),
        "error": error,
        "result": result or {},
        "valid": False,
    }
    if not timeline_path.exists():
        summary["valid"] = False
        summary["timeline_verified"] = False
        summary["audit_ok"] = False
        summary["align_status"] = "未通过"
        summary["counts"] = {}
        summary["n_records"] = 0
        summary["n_turns"] = 0
        summary["n_bargein"] = 0
        summary["n_guard_yields"] = 0
        summary["n_user_speech_starts"] = 0
        summary["turn_status"] = {}
        summary["metrics"] = {}
        summary["gold"] = gold_stats([], scenario)
        summary["n_yield_decisions"] = 0
        return summary
    records = load_timeline(timeline_path)
    verified, verify_msg = verify_timeline(records)
    counts: dict[str, int] = {}
    for r in records:
        counts[str(r.get("type"))] = counts.get(str(r.get("type")), 0) + 1
    raw = analyze_session(session_dir)
    audit = audit_timeline(session_dir)
    align_checks = check_timeline(records)
    n_yield = sum(
        1 for d in records
        if d.get("type") == "decision" and d.get("state_before") == "speaking"
        and d.get("action") in ("hold", "continue_listen")
    )
    vad_starts = [
        r for r in records if r.get("type") == "vad" and r.get("kind") == "speech_start"
    ]
    stops = [
        r for r in records if r.get("type") == "playback_event" and r.get("event") == "stopped"
    ]
    hold_to_stop: list[float] = []
    hold_after_start: list[float] = []
    for d in records:
        if d.get("type") != "decision" or d.get("state_before") != "speaking":
            continue
        if d.get("action") not in ("hold", "continue_listen"):
            continue
        t_hold = int(d.get("t_ms", 0))
        next_stop = next((int(r["t_ms"]) for r in stops if int(r.get("t_ms", 0)) >= t_hold), None)
        if next_stop is not None:
            hold_to_stop.append(float(next_stop - t_hold))
        prev_starts = [
            int(r.get("detect_t_ms", r.get("t_ms", 0))) for r in vad_starts
            if int(r.get("detect_t_ms", r.get("t_ms", 0))) <= t_hold
        ]
        if prev_starts:
            hold_after_start.append(float(t_hold - max(prev_starts)))
    summary.update({
        "valid": True,
        "timeline_verified": bool(verified),
        "timeline_verify_message": verify_msg,
        "log_hash": raw.get("log_hash"),
        "n_records": len(records),
        "counts": counts,
        "audit_ok": bool(audit.get("ok")),
        "audit_errors": audit.get("errors", [])[:5],
        "align_status": overall(align_checks),
        "align_checks": [{"name": c.get("name"), "status": c.get("status")} for c in align_checks],
        "n_turns": raw.get("n_turns", 0),
        "turn_status": raw.get("turn_status", {}),
        "n_bargein": raw.get("n_bargein", 0),
        "n_guard_yields": raw.get("n_guard_yields", 0),
        "n_user_speech_starts": raw.get("n_user_speech_starts", 0),
        "metrics": raw.get("metrics", {}),
        "gold": gold_stats(records, scenario),
        "n_yield_decisions": n_yield,
        "hold_to_stop_ms": hold_to_stop,
        "hold_after_speech_start_detect_ms": hold_after_start,
        "n_llm_cancel": counts.get("llm_cancel", 0),
        "n_agent_turn_start": counts.get("agent_turn_start", 0),
        "n_state_interrupted": sum(
            1 for r in records
            if r.get("type") == "state_update" and r.get("state_next") == "interrupted"
        ),
    })
    return summary


def _vals(sessions: list[dict[str, Any]], metric: str) -> list[float]:
    out: list[float] = []
    for s in sessions:
        for x in (s.get("metrics") or {}).get(metric, []) or []:
            try:
                out.append(float(x))
            except (TypeError, ValueError):
                continue
    return out


def _p95(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(percentile(vals, 0.95), 1)


def _gate(gate_id: str, name: str, metric: str, value: float | None, threshold: float,
          n: int, scenario: str, note: str = "") -> dict[str, Any]:
    spec = THRESHOLDS[gate_id]
    if value is None:
        status = "未通过"
        note = (note + "；" if note else "") + "无样本/金标点，无法判定"
    else:
        if spec["op"] == "<=":
            ok = value <= threshold
        else:
            ok = value >= threshold
        status = "通过" if ok else "未通过"
    return {
        "gate_id": gate_id,
        "name": name,
        "metric": metric,
        "scenario": scenario,
        "value": value,
        "threshold": threshold,
        "op": spec["op"],
        "n": n,
        "status": status,
        "note": note,
    }


def compute_gates(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def pick(scenario: str) -> list[dict[str, Any]]:
        return [s for s in sessions if s.get("scenario") == scenario and s.get("valid")]

    lat = pick("sim_latency")
    barge = pick("sim_bargein")
    back = pick("sim_backchannel")

    audio_vals = _vals(lat, "first_audio_after_speech_end_event_ms")
    ttft_vals = _vals(lat, "ttft_ms")
    hold_to_stop_vals = [x for s in barge for x in (s.get("hold_to_stop_ms") or [])]
    hold_latency_vals = [
        x for s in barge for x in (s.get("hold_after_speech_start_detect_ms") or [])
    ]

    barge_points = sum(int(s["gold"]["n_points"]) for s in barge)
    barge_wrong = sum(int(s["gold"]["n_wrong"]) for s in barge)
    back_points = sum(int(s["gold"]["n_points"]) for s in back)
    back_wrong = sum(int(s["gold"]["n_wrong"]) for s in back)

    gates = [
        _gate(
            "first_audio_after_speech_end_p95_ms", "接话延迟（用户声学说完→首音频）p95",
            "first_audio_after_speech_end_event_ms", _p95(audio_vals), 2000.0,
            len(audio_vals), "sim_latency",
        ),
        _gate(
            "ttft_p95_ms", "首 token（TTFT）p95", "ttft_ms", _p95(ttft_vals), 300.0,
            len(ttft_vals), "sim_latency",
        ),
        _gate(
            "bargein_response_p95_ms", "打断响应（hold 让出决策→停播上报）p95",
            "hold_to_stop_ms", _p95(hold_to_stop_vals), 200.0,
            len(hold_to_stop_vals), "sim_bargein",
        ),
        _gate(
            "yield_decision_latency_p95_ms", "让出判定延迟（用户开口检测→hold 决策，含 600ms 护栏）p95",
            "hold_after_speech_start_detect_ms", _p95(hold_latency_vals), 900.0,
            len(hold_latency_vals), "sim_bargein",
        ),
        _gate(
            "interrupt_rate", "抢话率（金标 hold 而输出 speak）",
            "gold hold → speak", (barge_wrong / barge_points) if barge_points else None,
            0.01, barge_points, "sim_bargein",
        ),
        _gate(
            "bargein_false_yield_rate", "误打断率（附和金标 speak 而输出 hold/让出）",
            "gold speak → hold/continue_listen", (back_wrong / back_points) if back_points else None,
            0.01, back_points, "sim_backchannel",
        ),
    ]
    return gates


def compute_scenario_checks(sessions: list[dict[str, Any]], runs: int, turns: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        ss = [s for s in sessions if s.get("scenario") == scenario]
        valid = [s for s in ss if s.get("valid")]

        def all_of(fn: Any) -> bool:
            return bool(ss) and all(fn(s) for s in ss)

        checks: list[tuple[str, bool]] = [
            ("all_runs_completed", len(ss) == runs and all(s.get("valid") for s in ss)),
            ("no_client_error", all_of(lambda s: not s.get("error"))),
            ("timeline_verified", all_of(lambda s: bool(s.get("timeline_verified")))),
            ("session_audit_ok", all_of(lambda s: bool(s.get("audit_ok")))),
            ("align_not_failed", all_of(lambda s: s.get("align_status") != "未通过")),
        ]
        if scenario == "sim_latency":
            checks += [
                ("turns_started", all_of(lambda s: int(s.get("n_agent_turn_start", 0)) == turns)),
                ("turns_completed", all_of(
                    lambda s: int((s.get("turn_status") or {}).get("completed", 0)) == turns)),
                ("no_cancelled_turns", all_of(
                    lambda s: int((s.get("turn_status") or {}).get("cancelled", 0)) == 0)),
            ]
        elif scenario == "sim_bargein":
            checks += [
                ("aec_passed", all_of(lambda s: bool((s.get("result", {}).get("aec") or {}).get("ok")))),
                ("bargein_recorded", all_of(lambda s: int(s.get("n_bargein", 0)) >= 1)),
                ("yield_decision_present", all_of(lambda s: int(s.get("n_yield_decisions", 0)) >= 1)),
                ("llm_cancelled", all_of(lambda s: int(s.get("n_llm_cancel", 0)) >= 1)),
                ("turn_cancelled", all_of(
                    lambda s: int((s.get("turn_status") or {}).get("cancelled", 0)) >= 1)),
                ("no_duplicate_turn_start", all_of(lambda s: int(s.get("n_agent_turn_start", 0)) == 1)),
                ("playback_stopped_reported", all_of(
                    lambda s: bool(s.get("result", {}).get("playback_stopped")))),
            ]
        elif scenario == "sim_backchannel":
            checks += [
                ("aec_passed", all_of(lambda s: bool((s.get("result", {}).get("aec") or {}).get("ok")))),
                ("no_bargein", all_of(lambda s: int(s.get("n_bargein", 0)) == 0)),
                ("agent_completed", all_of(
                    lambda s: int((s.get("turn_status") or {}).get("completed", 0)) >= 1)),
                ("no_cancelled_turns", all_of(
                    lambda s: int((s.get("turn_status") or {}).get("cancelled", 0)) == 0)),
                ("gold_points_present", sum(
                    int(s.get("gold", {}).get("n_points", 0)) for s in valid) > 0),
            ]
        out.append({
            "scenario": scenario,
            "ok": all(ok for _, ok in checks),
            "checks": [{"name": n, "ok": bool(ok)} for n, ok in checks],
        })
    return out


def render_report(metrics: dict[str, Any]) -> str:
    llm_cfg = metrics.get("llm_config") or {}
    llm_mode = str(llm_cfg.get("mode") or "stub")
    title_kind = "CPU/stub" if llm_mode == "stub" else "真实本地 LLM（%s）+ stub VAD/ASR；自动，非正式门禁" % llm_mode
    scope = "stub VAD/ASR/LLM + 浏览器 TTS 协议" if llm_mode == "stub" else (
        "真实本地 Transformers LLM（model=%s device=%s dtype=%s）+ stub VAD/ASR + 浏览器 TTS 协议" % (
            llm_cfg.get("model") or "-", llm_cfg.get("device") or "-", llm_cfg.get("dtype") or "-"))
    lines = ["# P8 模拟用户门禁报告（%s）" % title_kind, ""]
    lines.append("> 生成：%s；范围：模拟用户脚本 `tools/p8_sim_user.py`（%s）；"
                 "场景：%s；每场景会话数 r=%d，sim_latency 每会话轮数 turns=%d。" % (
                     metrics.get("created_at"), scope, " / ".join(SCENARIOS), int(metrics.get("runs", 0)),
                     int(metrics.get("turns_per_session", 0))))
    lines.append("> **总体：%s**" % ("通过" if metrics.get("all_pass") else "未通过"))
    net = metrics.get("net_profile") or {}
    if net.get("active"):
        lines.append("> **网络注入（本地模拟，非真实网络）**：单向 delay=%sms + jitter=0..%sms + 每 %sms 停顿 %sms（WebSocket/TCP 不丢消息）；"
                     "门禁阈值不变，注入下未通过用于量化余量，不能作为正式门禁结论。" % (
                         net.get("delay_ms"), net.get("jitter_ms"),
                         net.get("burst_every_ms"), net.get("burst_pause_ms")))
    lines.append("")
    lines.append("## 限制（务必阅读）")
    lines.append("")
    for note in metrics.get("limitations", []):
        lines.append("- " + note)
    lines.append("")
    lines.append("## 门禁判定")
    lines.append("")
    lines.append("| 门禁 | 场景 | 指标 | 实测 | 阈值 | n | 判定 |")
    lines.append("|---|---|---|---|---|---|---|")
    for g in metrics.get("gates", []):
        value = g.get("value")
        val_txt = "—" if value is None else (
            "%.1f ms" % value if str(g.get("metric", "")).endswith("_ms")
            or "p95" in str(g.get("gate_id")) else "%.1f%%" % (float(value) * 100.0))
        th = g.get("threshold")
        th_txt = "%.0f ms" % float(th) if not str(g.get("gate_id", "")).endswith("_rate") else "%.1f%%" % (float(th) * 100.0)
        lines.append("| %s | %s | %s | %s | %s | %d | %s |" % (
            g.get("name"), g.get("scenario"), g.get("metric"), val_txt, th_txt,
            int(g.get("n", 0)), g.get("status")))
    lines.append("")
    lines.append("## 场景检查")
    lines.append("")
    lines.append("| 场景 | 判定 | 检查项 |")
    lines.append("|---|---|---|")
    for sc in metrics.get("scenario_checks", []):
        items = "；".join(
            "%s=%s" % (c["name"], "通过" if c["ok"] else "未通过") for c in sc.get("checks", []))
        lines.append("| %s | %s | %s |" % (sc.get("scenario"), "通过" if sc.get("ok") else "未通过", items))
    lines.append("")
    lines.append("## 指标拆账（pooled；见 `%s`）" % (
        metrics.get("metrics_path") or "reports/p8_gate_metrics.json"))
    lines.append("")
    agg = metrics.get("aggregate", {})
    rows = agg.get("metrics", {})
    if rows:
        lines.append("| 指标 | n | p50 | p95 | min | max |")
        lines.append("|---|---|---|---|---|---|")
        for key in sorted(rows):
            row = rows[key]
            lines.append("| %s | %d | %s | %s | %s | %s |" % (
                key, int(row.get("n", 0)), row.get("p50"), row.get("p95"),
                row.get("min"), row.get("max")))
    else:
        lines.append("（无指标）")
    lines.append("")
    lines.append("## 会话明细")
    lines.append("")
    lines.append("| 场景 | session_id | 记录 | 回合(完成/取消) | bargein | 金标点/错 | 审计 | 对齐 | 错误 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in metrics.get("sessions", []):
        ts = s.get("turn_status") or {}
        gold = s.get("gold") or {}
        lines.append("| %s | %s | %d | %d/%d | %d | %d/%d | %s | %s | %s |" % (
            s.get("scenario"), s.get("session_id"), int(s.get("n_records", 0)),
            int(ts.get("completed", 0)), int(ts.get("cancelled", 0)),
            int(s.get("n_bargein", 0)), int(gold.get("n_points", 0)), int(gold.get("n_wrong", 0)),
            "通过" if s.get("audit_ok") else "未通过", s.get("align_status", "-"),
            (s.get("error") or "")[:60]))
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("bash scripts/run_p8_gate.sh")
    lines.append("PYTHONPATH=.cache/vendor:. python3 -m unittest discover -s tests -t .")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P8 模拟用户门禁（CPU/stub，或 4090 真实 4B 自动）")
    ap.add_argument("--runs", type=int, default=3, help="每个场景的独立会话数（默认 3）")
    ap.add_argument("--turns", type=int, default=3, help="sim_latency 每会话轮数（默认 3）")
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
    ap.add_argument("--llm-max-new-tokens", type=int, default=128)
    ap.add_argument("--net-delay-ms", type=float, default=0.0,
                    help="本地抖动代理单方向固定延迟（毫秒；>0 才启用网络注入）")
    ap.add_argument("--net-jitter-ms", type=float, default=0.0, help="本地抖动代理单方向随机抖动上限（毫秒）")
    ap.add_argument("--net-burst-every-ms", type=float, default=2000.0, help="突发停顿周期（毫秒）")
    ap.add_argument("--net-burst-pause-ms", type=float, default=0.0, help="每个周期的突发停顿窗口（毫秒）")
    args = ap.parse_args(argv)
    if args.llm != "stub":
        if not (Path(args.llm_model) / "config.json").exists():
            print("缺少本地模型目录: %s（需 --llm-model 指向含 config.json 的模型目录）" % args.llm_model, file=sys.stderr)
            return 2
        if args.llm_adapter and not Path(args.llm_adapter).exists():
            print("缺少 LoRA adapter: %s" % args.llm_adapter, file=sys.stderr)
            return 2
    args.run_index = 0
    started = time_monotonic()
    ts = time.strftime("%Y%m%d-%H%M%S")
    session_root = Path(args.session_dir)
    errors: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    health: dict[str, dict[str, Any]] = {}
    session_ids_by_scenario: dict[str, list[str]] = {}
    for scenario in SCENARIOS:
        ids = ["sim-%s-%s-r%d" % (scenario, ts, i) for i in range(int(args.runs))]
        session_ids_by_scenario[scenario] = ids
        health[scenario] = run_scenario(scenario, args, ts, ids, errors, results)
    sessions: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for session_id in session_ids_by_scenario[scenario]:
            sessions.append(analyze_one(
                scenario, session_id, session_root, results.get(session_id), errors.get(session_id)))
    gates = compute_gates(sessions)
    scenario_checks = compute_scenario_checks(sessions, int(args.runs), int(args.turns))
    all_pass = all(g.get("status") == "通过" for g in gates) and all(sc.get("ok") for sc in scenario_checks)
    agg = aggregate([
        {
            "metrics": s.get("metrics", {}),
            "n_turns": s.get("n_turns", 0),
            "n_bargein": s.get("n_bargein", 0),
            "n_guard_yields": s.get("n_guard_yields", 0),
            "n_user_speech_starts": s.get("n_user_speech_starts", 0),
        }
        for s in sessions if s.get("valid")
    ])
    if args.llm != "stub":
        limitations = [
            "本报告为**真实本地 Transformers LLM（%s）+ stub VAD/ASR + 浏览器 TTS 协议**的自动模拟；"
            "仍不是真实设备门禁，也不替代 P7.2 真实设备正式门禁。" % args.llm,
            *[x for x in LIMITATIONS if "stub VAD/ASR/LLM" not in x],
        ]
    else:
        limitations = list(LIMITATIONS)
    net_profile = _net_profile(args)
    if net_profile["active"]:
        limitations.insert(
            0,
            "**本地网络注入模拟（非真实网络样本）**：经 `tools/p8_jitter_proxy.py` 注入单向延迟 %sms + 抖动 0..%sms + 每 %sms 停顿 %sms（WebSocket/TCP 不丢消息）；"
            "门禁阈值按原口径不变，注入下未通过用于量化余量，不能当作正式门禁结论。" % (
                net_profile["delay_ms"], net_profile["jitter_ms"],
                net_profile["burst_every_ms"], net_profile["burst_pause_ms"]),
        )
    metrics = {
        "suite": "p8-sim-gate-v0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs": int(args.runs),
        "turns_per_session": int(args.turns),
        "metrics_path": args.metrics or "",
        "llm_config": {
            "mode": args.llm,
            "model": args.llm_model if args.llm != "stub" else "",
            "device": args.llm_device if args.llm != "stub" else "",
            "dtype": args.llm_dtype if args.llm != "stub" else "",
            "adapter": args.llm_adapter if args.llm != "stub" else "",
            "max_new_tokens": args.llm_max_new_tokens if args.llm != "stub" else None,
        },
        "thresholds": THRESHOLDS,
        "net_profile": net_profile,
        "bargein_min_user_ms": BARGEIN_MIN_USER_MS,
        "gates": gates,
        "scenario_checks": scenario_checks,
        "all_pass": bool(all_pass),
        "sessions": sessions,
        "aggregate": agg,
        "server_health": health,
        "limitations": limitations,
        "elapsed_s": round(time_monotonic() - started, 1),
    }
    text = render_report(metrics)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("P8 模拟用户门禁: %s（%d 会话，%.1fs）" % (
        "PASS" if all_pass else "FAIL", len(sessions), metrics["elapsed_s"]))
    for g in gates:
        print("  %-32s %s (value=%s, n=%s)" % (g["gate_id"], g["status"], g["value"], g["n"]))
    for sc in scenario_checks:
        print("  scenario %-16s %s" % (sc["scenario"], "通过" if sc["ok"] else "未通过"))
        for c in sc["checks"]:
            if not c["ok"]:
                print("    未通过: " + c["name"])
    if args.metrics:
        print("  metrics ->", args.metrics)
    if args.report:
        print("  report  ->", args.report)
    return 0 if all_pass else 1


def time_monotonic() -> float:
    return time.monotonic()


if __name__ == "__main__":
    sys.exit(main())
