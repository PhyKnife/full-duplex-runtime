#!/usr/bin/env python3
"""P7.0 端到端冒烟：启动本地服务端子进程 + WebSocket 脚本化客户端。

场景：
- stub_ptt：stub VAD/ASR/LLM + 浏览器 TTS 协议 + ptt；验证 partial→committed 词时间戳、
  决策日志、tts_text→playback_event、时间轴与对齐核对。
- duplex_cancel：duplex + AEC 通过；代理流式生成中由客户端“停止播放/打断”取消；
  验证 bargein/tts_cancel/llm_cancel（dropped）/agent_turn_end=cancelled。
- real：Silero VAD + faster-whisper base(CPU) + 样本音频（需先下载模型与样本）；
  验证真实 VAD/ASR 词时间戳、时间轴与对齐核对。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/p7_smoke.py --scenario stub_ptt \
      --metrics reports/p7_smoke_stub_ptt.json --report reports/p7_smoke_stub_ptt.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import socket
import struct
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

import websockets  # noqa: E402

from tools.align_audio_timeline import render_markdown as align_markdown  # noqa: E402
from tools.align_audio_timeline import run as align_run  # noqa: E402
from runtime.audio.timeline import load_timeline, verify_timeline  # noqa: E402

SAMPLE_RATE = 16000
FRAME_SAMPLES = 640
FRAME_BYTES = FRAME_SAMPLES * 2


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def tone_frames(ms: int, amp: float = 0.3, freq: float = 440.0) -> list[bytes]:
    frames: list[bytes] = []
    n_total = int(SAMPLE_RATE * ms / 1000)
    t = 0
    while n_total > 0:
        n = min(FRAME_SAMPLES, n_total)
        samples = []
        for i in range(n):
            v = amp * math.sin(2.0 * math.pi * freq * (t + i) / SAMPLE_RATE)
            samples.append(int(max(-1.0, min(1.0, v)) * 32767))
        frames.append(struct.pack("<" + "h" * n, *samples))
        t += n
        n_total -= n
    return frames


def silence_frames(ms: int) -> list[bytes]:
    n_total = int(SAMPLE_RATE * ms / 1000)
    frames = []
    while n_total > 0:
        n = min(FRAME_SAMPLES, n_total)
        frames.append(b"\x00\x00" * n)
        n_total -= n
    return frames


def pcm16_to_frames(pcm: bytes) -> list[bytes]:
    frames = []
    for i in range(0, len(pcm), FRAME_BYTES):
        chunk = pcm[i : i + FRAME_BYTES]
        if len(chunk) < FRAME_BYTES:
            chunk = chunk + b"\x00" * (FRAME_BYTES - len(chunk))
        frames.append(chunk)
    return frames


def decode_audio_file(path: str | Path, seconds: float | None = None) -> bytes:
    """用 faster-whisper 的 decode_audio 解码任意音频为 16k mono float32 → PCM16。"""
    import numpy as np
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    if seconds:
        audio = audio[: int(SAMPLE_RATE * seconds)]
    pcm = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    return pcm16.tobytes()


class WsClient:
    def __init__(self, ws: Any):
        self.ws = ws
        self.messages: list[dict[str, Any]] = []
        self.types: list[str] = []
        self.n_binary = 0
        self.cursor = 0
        self._event = asyncio.Event()
        self._reader: asyncio.Task | None = None

    async def start(self) -> None:
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                if isinstance(raw, (bytes, bytearray)):
                    self.n_binary += 1
                else:
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    self.messages.append(msg)
                    self.types.append(str(msg.get("type")))
                self._event.set()
        except Exception:
            pass

    async def wait_for(self, predicate: Any, timeout: float = 15.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        while True:
            while self.cursor < len(self.messages):
                msg = self.messages[self.cursor]
                self.cursor += 1
                if predicate(msg):
                    return msg
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._event.clear()
            if self.cursor < len(self.messages):
                continue
            try:
                await asyncio.wait_for(self._event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return None

    async def wait_any(self, predicate: Any, timeout: float = 15.0) -> dict[str, Any] | None:
        """等待任意一条历史/新到消息满足条件（不推进游标；用于乱序到达的里程碑）。"""
        deadline = time.monotonic() + timeout
        idx = 0
        while True:
            while idx < len(self.messages):
                msg = self.messages[idx]
                idx += 1
                if predicate(msg):
                    return msg
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._event.clear()
            if idx < len(self.messages):
                continue
            try:
                await asyncio.wait_for(self._event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return None

    async def send_json(self, obj: dict[str, Any]) -> None:
        await self.ws.send(json.dumps(obj, ensure_ascii=False))

    async def send_audio(self, frames: list[bytes], pace_s: float = 0.04) -> None:
        for frame in frames:
            await self.ws.send(frame)
            if pace_s > 0:
                await asyncio.sleep(pace_s)

    async def stop(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            try:
                await self._reader
            except (asyncio.CancelledError, Exception):
                pass


async def run_stub_ptt(ws: Any, client: WsClient, args: argparse.Namespace) -> dict[str, Any]:
    ready = await client.wait_for(lambda m: m.get("type") == "session_ready", 15)
    if ready is None:
        raise RuntimeError("未收到 session_ready")
    # 按住说话：0.72s 语音 + 0.40s 静音后松开
    await client.send_audio(tone_frames(720) + silence_frames(400))
    await client.send_json({"type": "ptt_up"})
    committed = await client.wait_for(lambda m: m.get("type") == "asr_committed", 15)
    if committed is None:
        raise RuntimeError("未收到 asr_committed")
    if not committed.get("words"):
        raise RuntimeError("committed 缺少词时间戳")
    decision = await client.wait_for(
        lambda m: m.get("type") == "decision" and m.get("action") == "speak", 10
    )
    if decision is None:
        raise RuntimeError("未收到 speak 决策")
    # 浏览器 TTS：对每个 tts_text 上报 started/ended
    tts_texts: list[str] = []
    turn_end: dict[str, Any] | None = None
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        msg = await client.wait_for(
            lambda m: m.get("type") in ("tts_text", "agent_turn_end", "error", "session_end"), 10
        )
        if msg is None:
            break
        if msg["type"] == "tts_text":
            tts_texts.append(msg.get("text"))
            for ev in ("started", "ended"):
                await client.send_json(
                    {
                        "type": "playback_event",
                        "event": ev,
                        "text": msg.get("text"),
                        "turn_id": msg.get("turn_id"),
                        "t_ms": 0,
                    }
                )
        elif msg["type"] == "agent_turn_end":
            turn_end = msg
            break
        elif msg["type"] in ("error", "session_end"):
            break
    if turn_end is None or turn_end.get("status") != "completed":
        raise RuntimeError("代理回合未正常结束: %r" % (turn_end,))
    if not tts_texts:
        raise RuntimeError("未收到 tts_text")
    await client.send_json({"type": "session_end"})
    end = await client.wait_for(lambda m: m.get("type") == "session_end", 10)
    if end is None:
        raise RuntimeError("未收到 session_end")
    return {
        "committed_text": committed.get("text"),
        "n_words": len(committed.get("words") or []),
        "decision": {
            "decision_id": decision.get("decision_id"),
            "action": decision.get("action"),
            "state_before": decision.get("state_before"),
            "confidence": decision.get("confidence"),
        },
        "tts_texts": tts_texts,
        "log_hash": end.get("log_hash"),
    }


async def run_duplex_cancel(ws: Any, client: WsClient, args: argparse.Namespace) -> dict[str, Any]:
    ready = await client.wait_for(lambda m: m.get("type") == "session_ready", 15)
    if ready is None:
        raise RuntimeError("未收到 session_ready")
    if not ready.get("bargein_allowed"):
        raise RuntimeError("duplex+AEC 通过时应允许打断判定")
    # 用户说完一句 → 触发代理回复
    await client.send_audio(tone_frames(640) + silence_frames(480))
    committed = await client.wait_for(lambda m: m.get("type") == "asr_committed", 15)
    if committed is None:
        raise RuntimeError("未收到 asr_committed")
    decision = await client.wait_for(
        lambda m: m.get("type") == "decision" and m.get("action") == "speak", 10
    )
    if decision is None:
        raise RuntimeError("未收到 speak 决策")
    tts = await client.wait_for(lambda m: m.get("type") == "tts_text", 20)
    if tts is None:
        raise RuntimeError("未收到 tts_text（无法测试取消）")
    await client.send_json(
        {
            "type": "playback_event",
            "event": "started",
            "text": tts.get("text"),
            "turn_id": tts.get("turn_id"),
            "t_ms": 0,
        }
    )
    # 客户端“停止播放/打断”
    await client.send_json({"type": "bargein", "reason": "client_stop"})
    bargein = await client.wait_for(lambda m: m.get("type") == "bargein", 10)
    tts_cancel = await client.wait_for(lambda m: m.get("type") == "tts_cancel", 10)
    turn_end = await client.wait_for(lambda m: m.get("type") == "agent_turn_end", 10)
    if bargein is None or tts_cancel is None or turn_end is None:
        raise RuntimeError("取消路径消息不完整")
    await client.send_json({"type": "session_end"})
    end = await client.wait_for(lambda m: m.get("type") == "session_end", 10)
    if end is None:
        raise RuntimeError("未收到 session_end")
    return {
        "committed_text": committed.get("text"),
        "cancelled_turn": turn_end.get("turn_id"),
        "turn_end_status": turn_end.get("status"),
        "bargein": bargein.get("reason"),
        "tts_cancel": tts_cancel.get("reason"),
        "log_hash": end.get("log_hash"),
    }


async def run_real(ws: Any, client: WsClient, args: argparse.Namespace) -> dict[str, Any]:
    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise RuntimeError("缺少样本音频: %s（见 scripts/setup_p7_env.sh）" % audio_path)
    ready = await client.wait_any(lambda m: m.get("type") == "session_ready", 15)
    if ready is None:
        raise RuntimeError("未收到 session_ready")
    stop_ack = asyncio.Event()

    async def auto_ack_tts() -> None:
        # 真实 ASR 下服务端可能基于 partial 先开口；对每个 tts_text 立即上报 started/ended
        seen = 0
        while not stop_ack.is_set():
            while seen < len(client.messages):
                msg = client.messages[seen]
                seen += 1
                if msg.get("type") != "tts_text":
                    continue
                for ev in ("started", "ended"):
                    try:
                        await client.send_json({
                            "type": "playback_event", "event": ev,
                            "text": msg.get("text"), "turn_id": msg.get("turn_id"), "t_ms": 0,
                        })
                    except Exception:
                        return
            await asyncio.sleep(0.01)

    ack_task = asyncio.create_task(auto_ack_tts())
    pcm = decode_audio_file(audio_path, seconds=args.audio_seconds)
    frames = pcm16_to_frames(pcm)
    try:
        await client.send_audio(frames + silence_frames(400))
        await client.send_json({"type": "ptt_up"})
        committed = await client.wait_any(lambda m: m.get("type") == "asr_committed", 120)
        if committed is None:
            raise RuntimeError("未收到 asr_committed（faster-whisper 超时）")
        if not committed.get("text"):
            raise RuntimeError("faster-whisper committed 文本为空")
        decision = await client.wait_any(
            lambda m: m.get("type") == "decision" and m.get("action") == "speak", 30
        )
        if decision is None:
            raise RuntimeError("未收到 speak 决策")
        turn_end = await client.wait_any(
            lambda m: m.get("type") == "agent_turn_end"
            and m.get("status") in ("completed", "cancelled", "error"),
            30,
        )
        if turn_end is None or turn_end.get("status") != "completed":
            raise RuntimeError("代理回合未正常结束: %r" % (turn_end,))
        await client.send_json({"type": "session_end"})
        end = await client.wait_any(lambda m: m.get("type") == "session_end", 10)
        if end is None:
            raise RuntimeError("未收到 session_end")
        tts_texts = [m.get("text") for m in client.messages if m.get("type") == "tts_text"]
        return {
            "committed_text": committed.get("text"),
            "n_words": len(committed.get("words") or []),
            "words_sample": (committed.get("words") or [])[:5],
            "tts_texts": tts_texts,
            "log_hash": end.get("log_hash"),
        }
    finally:
        stop_ack.set()
        ack_task.cancel()
        try:
            await ack_task
        except (asyncio.CancelledError, Exception):
            pass


async def run_client(args: argparse.Namespace, port: int, session_id: str) -> dict[str, Any]:
    uri = "ws://127.0.0.1:%d/ws" % port
    async with websockets.connect(uri, max_size=None) as ws:
        client = WsClient(ws)
        await client.start()
        hello = await client.wait_for(lambda m: m.get("type") == "hello", 10)
        if hello is None:
            raise RuntimeError("未收到 hello")
        await client.send_json(
            {"type": "session_start", "session_id": session_id, "client": {"smoke": args.scenario}}
        )
        if args.scenario == "stub_ptt":
            result = await run_stub_ptt(ws, client, args)
        elif args.scenario == "duplex_cancel":
            result = await run_duplex_cancel(ws, client, args)
        elif args.scenario == "real":
            result = await run_real(ws, client, args)
        else:
            raise ValueError("未知场景: " + args.scenario)
        await client.stop()
        result["received_types"] = client.types
        result["n_binary_messages"] = client.n_binary
        return result


def server_args(args: argparse.Namespace, port: int, session_dir: Path) -> list[str]:
    cmd = [
        sys.executable, "-m", "runtime.audio.server",
        "--host", "127.0.0.1", "--port", str(port),
        "--session-dir", str(session_dir),
    ]
    if args.scenario == "stub_ptt":
        cmd += [
            "--llm", "stub", "--asr", "stub", "--vad", "stub", "--tts", "browser",
            "--mode", "ptt", "--policy", "sft",
            "--stub-asr-phrase", "你好，请介绍一下你自己。",
            "--llm-reply", "好的，我听到了。", "--llm-chunk-delay-ms", "20",
            "--llm-chunk-chars", "2",
        ]
    elif args.scenario == "duplex_cancel":
        cmd += [
            "--llm", "stub", "--asr", "stub", "--vad", "stub", "--tts", "browser",
            "--mode", "duplex", "--aec-ok", "--policy", "sft",
            "--stub-asr-phrase", "帮我订一下明天的会议。",
            "--llm-reply", "好的，我马上帮你查看明天的会议安排并给出建议。",
            "--llm-chunk-delay-ms", "60", "--llm-chunk-chars", "1",
        ]
    elif args.scenario == "real":
        cmd += [
            "--llm", "stub", "--asr", "faster-whisper", "--asr-model", args.asr_model,
            "--asr-language", args.asr_language, "--asr-partial-ms", str(args.asr_partial_ms),
            "--vad", "silero", "--tts", "browser",
            "--mode", "ptt", "--policy", "rule",
            "--llm-reply", "Okay.", "--llm-chunk-delay-ms", "0", "--llm-chunk-chars", "2",
        ]
    return cmd


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("服务端提前退出（code=%s）" % proc.returncode)
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError("服务端健康检查超时: %r" % (last_err,))


def summarize(scenario: str, session_dir: Path, timeline_path: Path, result: dict[str, Any], started: float) -> dict[str, Any]:
    records = load_timeline(timeline_path)
    verified, verify_msg = verify_timeline(records)
    counts: dict[str, int] = {}
    for r in records:
        counts[str(r.get("type"))] = counts.get(str(r.get("type")), 0) + 1
    align_result = align_run(session_dir)
    checks: list[tuple[str, bool]] = [("timeline_verified", verified)]
    if scenario == "stub_ptt":
        checks += [
            ("has_asr_committed", "asr_committed" in result.get("received_types", [])),
            ("has_decision_speak", bool(result.get("decision"))),
            ("has_tts_text", counts.get("tts_text", 0) > 0),
            ("has_playback_events", counts.get("playback_event", 0) >= 2),
            ("agent_turn_completed", result.get("turn_end_status", "completed") == "completed"),
        ]
    elif scenario == "duplex_cancel":
        checks += [
            ("has_bargein", counts.get("bargein", 0) >= 1),
            ("has_llm_cancel", counts.get("llm_cancel", 0) >= 1),
            ("has_tts_cancel_msg", "tts_cancel" in result.get("received_types", [])),
            ("turn_end_cancelled", result.get("turn_end_status") == "cancelled"),
        ]
    elif scenario == "real":
        checks += [
            ("has_committed_words", int(result.get("n_words", 0)) > 0),
            ("has_vad_events", counts.get("vad", 0) >= 2),
            ("has_tts_text", counts.get("tts_text", 0) > 0),
        ]
    align_fail = align_result["status"] == "未通过"
    if scenario == "real":
        # P7.0 只要求时间轴记录齐全并对齐项“如实报数”；150ms 对齐门禁属 P7.1
        checks.append(("align_reported", bool(align_result.get("checks"))))
    else:
        checks.append(("align_not_failed", not align_fail))
    passed = all(ok for _, ok in checks)
    return {
        "scenario": scenario,
        "status": "pass" if passed else "fail",
        "checks": [{"name": n, "ok": bool(ok)} for n, ok in checks],
        "session_id": result.get("log_hash") and session_dir.name,
        "session_dir": str(session_dir),
        "timeline": str(timeline_path),
        "n_records": len(records),
        "counts": counts,
        "timeline_verified": verified,
        "timeline_verify_message": verify_msg,
        "align": align_result,
        "result": {k: v for k, v in result.items() if k != "received_types"},
        "received_types": result.get("received_types", []),
        "elapsed_s": round(time.monotonic() - started, 2),
    }


def render_report(metrics: dict[str, Any]) -> str:
    lines = ["# P7.0 冒烟结果（%s）" % metrics.get("scenario"), ""]
    lines.append("- 判定：**%s**；耗时 %.1fs" % ("通过" if metrics.get("status") == "pass" else "未通过", float(metrics.get("elapsed_s", 0.0))))
    lines.append("- 会话：`%s`；时间轴：`%s`（%d 条记录）" % (
        metrics.get("session_id"), metrics.get("timeline", "-"), int(metrics.get("n_records", 0))))
    lines.append("- 时间轴完整性：%s（%s）" % (
        "通过" if metrics.get("timeline_verified") else "未通过", metrics.get("timeline_verify_message", "-")))
    if metrics.get("error"):
        lines.append("- 错误：`%s`；服务端日志：`%s`" % (metrics.get("error"), metrics.get("server_log", "-")))
    lines.append("")
    lines.append("## 检查项")
    lines.append("")
    lines.append("| 检查 | 结果 |")
    lines.append("|---|---|")
    for c in metrics["checks"]:
        lines.append("| %s | %s |" % (c["name"], "通过" if c["ok"] else "未通过"))
    lines.append("")
    lines.append("## 接收/记录类型计数")
    lines.append("")
    lines.append("- 服务端→客户端消息类型：`%s`" % json.dumps(
        {t: metrics.get("received_types", []).count(t) for t in sorted(set(metrics.get("received_types", [])))}, ensure_ascii=False))
    lines.append("- 时间轴记录类型：`%s`" % json.dumps(metrics.get("counts", {}), ensure_ascii=False))
    lines.append("")
    lines.append("## 时间轴对齐核对")
    lines.append("")
    align_text = align_markdown(metrics.get("align", {"status": "未通过", "checks": [], "timeline": "-", "n_records": 0}))
    if metrics.get("scenario") == "real" and metrics.get("align", {}).get("status") == "未通过":
        lines.append("> 说明：P7.0 只要求时间轴记录齐全并如实报数；150ms 对齐门禁属 P7.1。本次偏差见下表。")
        lines.append("")
    lines.append(align_text.split("\n", 2)[2] if align_text.count("\n") >= 2 else "")
    lines.append("")
    lines.append("## 关键结果")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(metrics.get("result", {}), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P7.0 端到端冒烟")
    ap.add_argument("--scenario", choices=["stub_ptt", "duplex_cancel", "real"], default="stub_ptt")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--session-dir", default=str(ROOT / ".cache" / "p7" / "sessions"))
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--audio", default=str(ROOT / ".cache" / "p7" / "samples" / "asr_dummy.flac"))
    ap.add_argument("--audio-seconds", type=float, default=0.0, help="0 表示使用整段样本音频")
    ap.add_argument("--asr-model", default="base")
    ap.add_argument("--asr-language", default="en")
    ap.add_argument("--asr-partial-ms", type=int, default=1500)
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args(argv)

    started = time.monotonic()
    session_id = args.session_id or ("smoke-%s-%s" % (args.scenario, time.strftime("%Y%m%d-%H%M%S")))
    session_dir = Path(args.session_dir) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    cmd = server_args(args, port, Path(args.session_dir))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    log_path = session_dir / "server.log"
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    error: str | None = None
    result: dict[str, Any] = {}
    try:
        wait_health(port, proc, timeout=args.timeout if args.scenario == "real" else 30.0)
        result = asyncio.run(asyncio.wait_for(run_client(args, port, session_id), timeout=args.timeout))
    except Exception as exc:
        error = repr(exc)
    finally:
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
        log_fh.close()

    timeline_path = session_dir / "timeline.jsonl"
    metrics: dict[str, Any] = {
        "scenario": args.scenario,
        "session_id": session_id,
        "session_dir": str(session_dir),
        "error": error,
        "server_log": str(log_path),
    }
    if error is not None or not timeline_path.exists():
        metrics.update({
            "status": "fail",
            "checks": [{"name": "client_or_server", "ok": False}],
            "timeline": str(timeline_path),
            "timeline_verified": False,
            "timeline_verify_message": "时间轴不存在或客户端失败",
            "align": {"status": "未通过", "checks": [], "timeline": str(timeline_path), "n_records": 0},
            "counts": {},
            "n_records": 0,
            "received_types": [],
            "result": result,
            "elapsed_s": round(time.monotonic() - started, 2),
        })
    else:
        try:
            metrics = summarize(args.scenario, session_dir, timeline_path, result, started)
            metrics["session_id"] = session_id
            metrics["session_dir"] = str(session_dir)
            metrics["server_log"] = str(log_path)
        except Exception as exc:
            metrics.update({
                "status": "fail",
                "error": repr(exc),
                "checks": [{"name": "summarize", "ok": False}],
                "timeline": str(timeline_path),
                "timeline_verified": False,
                "timeline_verify_message": "汇总失败",
                "counts": {},
                "n_records": 0,
                "received_types": result.get("received_types", []),
                "result": result,
                "align": {"status": "未通过", "checks": [], "timeline": str(timeline_path), "n_records": 0},
                "elapsed_s": round(time.monotonic() - started, 2),
            })
    text = render_report(metrics)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    print("P7.0 冒烟 %s: %s（session=%s，%.1fs）" % (
        args.scenario, "PASS" if metrics["status"] == "pass" else "FAIL", session_id, metrics["elapsed_s"]))
    for c in metrics["checks"]:
        print("  %-24s %s" % (c["name"], "通过" if c["ok"] else "未通过"))
    if error:
        print("  error:", error)
        print("  server_log:", log_path)
    if args.metrics:
        print("  metrics ->", args.metrics)
    if args.report:
        print("  report  ->", args.report)
    return 0 if metrics["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
