"""P7.0 语音 I/O 服务端：FastAPI + WebSocket + 静态页 web/p7。

协议（JSON 控制 + 二进制 PCM16 音频帧）：
  客户端 → 服务端：
    {"type":"session_start","session_id"?,"client"?}   握手（第一条消息）
    二进制帧：16kHz mono PCM16（40ms）
    {"type":"audio_end"} / {"type":"ptt_up"}            按键抬起/音频流结束
    {"type":"playback_event","event":"started|ended|stopped","text"?,"t_ms"?}
    {"type":"bargein","reason"?} / {"type":"stop"}      客户端打断（清播放队列）
    {"type":"session_end"} / {"type":"ping"}
  服务端 → 客户端：
    {"type":"hello"} → {"type":"session_ready"} → {"type":"vad|asr_partial|asr_committed|decision|llm_token|tts_text|bargein|tts_cancel|agent_turn_start|agent_turn_end|session_end|error|pong"}
    二进制帧：服务端 TTS（--tts stub/local 时）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from runtime.audio.adapters import (
    ASRAdapter,
    FasterWhisperASR,
    Transport,
    create_asr,
    create_llm,
    create_tts,
    create_vad,
    warmup_silero_vad,
)
from runtime.audio.session import SessionConfig, SessionOrchestrator
from runtime.audio.timeline import SessionClock

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web" / "p7"


class WSTransport(Transport):
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self._lock = asyncio.Lock()

    async def send_json(self, obj: dict[str, Any]) -> None:
        async with self._lock:
            await self.ws.send_json(obj)

    async def send_binary(self, data: bytes) -> None:
        async with self._lock:
            await self.ws.send_bytes(data)


def _safe_session_id(raw: str | None) -> str:
    if raw:
        cleaned = "".join(ch for ch in str(raw) if ch.isalnum() or ch in "-_.")
        cleaned = cleaned.strip("._-")
        if cleaned:
            return cleaned[:80]
    return "p7-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), secrets.token_hex(3))


def preload_tts_adapter(tts: Any) -> bool:
    """建会话前预加载服务端 TTS（Piper 声音模型冷加载约 1–1.5s）。

    把冷加载移到 session_ready 之前（与 Silero/ASR 预加载同一思路），避免占用首轮回复的
    首音频延迟；失败不阻断（首次合成时再按需加载）。返回是否完成预加载。
    """
    if tts is None or not hasattr(tts, "_load"):
        return False
    try:
        tts._load()
        return True
    except Exception as exc:
        print("[P7] TTS 会话预加载失败（首次合成时按需加载）: %r" % (exc,), flush=True)
        return False


class ServerState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.session_root = Path(args.session_dir)
        self.session_root.mkdir(parents=True, exist_ok=True)
        self.shared_whisper: Any | None = None
        self.shared_llm: Any | None = None
        self.llm_load_ms: float | None = None
        self.llm_warmup_ms: float | None = None
        self.active: dict[str, SessionOrchestrator] = {}
        self.started_monotonic = time.monotonic()
        self.counters: dict[str, int] = {
            "sessions_started": 0,
            "sessions_closed": 0,
            "sessions_rejected": 0,
            "sessions_degraded": 0,
            "transport_lost": 0,
        }
        self.close_reasons: dict[str, int] = {}

    def preload(self) -> None:
        """预加载真实组件（避免首个请求阻塞事件循环太久）。"""
        if self.args.vad in ("silero", "silero-vad"):
            try:
                t0 = time.monotonic()
                warmup_silero_vad()
                print(
                    "[P7] Silero VAD 预热完成 %.0fms（避免首帧 import/首次推理阻塞事件循环）"
                    % ((time.monotonic() - t0) * 1000.0),
                    flush=True,
                )
            except Exception as exc:
                print("[P7] Silero VAD 预热失败（不阻断，首帧可能较慢）: %r" % (exc,), flush=True)
        if self.args.asr in ("faster-whisper", "whisper", "faster_whisper"):
            proto = FasterWhisperASR(
                model_size=self.args.asr_model,
                device=self.args.asr_device,
                compute_type=self.args.asr_compute_type,
                language=self.args.asr_language or None,
                partial_interval_ms=self.args.asr_partial_ms,
                download_root=str(ROOT / ".cache" / "models" / "faster-whisper"),
            )
            try:
                proto._load()
            except Exception as exc:
                print(
                    "[P7] Faster-whisper 预加载失败（device=%s compute=%s）: %r"
                    % (self.args.asr_device, self.args.asr_compute_type, exc),
                    flush=True,
                )
                print(
                    "[P7] 若为 CUDA：检查驱动与 cuDNN/cuBLAS（.cache/vendor/nvidia/*/lib；缺可 pip install --target .cache/vendor nvidia-cublas-cu12 nvidia-cudnn-cu12）；"
                    "也可显式设 --asr-device cpu / P7_ASR_DEVICE=cpu（会明显变慢）",
                    flush=True,
                )
                raise
            self.shared_whisper = proto._model
            print(
                "[P7] Faster-whisper 预加载完成: model=%s device=%s compute=%s"
                % (self.args.asr_model, self.args.asr_device, self.args.asr_compute_type),
                flush=True,
            )
        if self.args.llm in ("transformers", "hf", "qwen3-0.6b", "qwen3-4b", "qwen3"):
            llm = create_llm(
                self.args.llm,
                model_path=self.args.llm_model or None,
                adapter_path=self.args.llm_adapter or None,
                device=self.args.llm_device,
                dtype=self.args.llm_dtype,
                max_new_tokens=self.args.llm_max_new_tokens,
            )
            if hasattr(llm, "preload"):
                t0 = time.monotonic()
                llm.preload()
                self.llm_load_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if getattr(self.args, "llm_warmup", True) and hasattr(llm, "warmup"):
                try:
                    t0 = time.monotonic()
                    llm.warmup()
                    self.llm_warmup_ms = round((time.monotonic() - t0) * 1000.0, 1)
                except Exception as exc:
                    print("[P7] LLM warmup 失败（不阻断服务）: %r" % (exc,), flush=True)
            self.shared_llm = llm
            print(
                "[P7] LLM 预加载完成: %s load_ms=%s warmup_ms=%s adapter=%s"
                % (getattr(llm, "name", self.args.llm), self.llm_load_ms,
                   self.llm_warmup_ms, self.args.llm_adapter or "-"),
                flush=True,
            )

    def make_session(self, session_id: str, transport: Transport, clock: SessionClock) -> SessionOrchestrator:
        args = self.args
        asr_kwargs: dict[str, Any] = {}
        if args.asr in ("faster-whisper", "whisper", "faster_whisper"):
            asr_kwargs = {
                "model_size": args.asr_model,
                "device": args.asr_device,
                "compute_type": args.asr_compute_type,
                "language": args.asr_language or None,
                "partial_interval_ms": args.asr_partial_ms,
                "model": self.shared_whisper,
                "download_root": str(ROOT / ".cache" / "models" / "faster-whisper"),
            }
        vad_kwargs: dict[str, Any] = {}
        if args.vad in ("silero", "silero-vad"):
            vad_kwargs = {"threshold": args.vad_threshold, "min_silence_ms": args.vad_min_silence_ms}
            # 在会话创建时（session_ready 之前）加载独立 Silero 模型，避免首帧在事件循环里加载
            try:
                probe_vad = create_vad(args.vad, **vad_kwargs)
                if hasattr(probe_vad, "_load"):
                    probe_vad._load()
                model = getattr(probe_vad, "_model", None)
                if model is not None:
                    vad_kwargs["model"] = model
            except Exception as exc:
                print("[P7] Silero VAD 会话预加载失败（首帧按需加载）: %r" % (exc,), flush=True)
        asr_factory_kwargs: dict[str, Any] = dict(asr_kwargs)
        if args.asr in ("stub", "fake"):
            asr_factory_kwargs = {"phrase": args.stub_asr_phrase}
            phrases = [p.strip() for p in str(getattr(args, "stub_asr_phrases", "") or "").split("|") if p.strip()]
            if phrases:
                asr_factory_kwargs["phrases"] = phrases
        llm_kwargs: dict[str, Any] = {}
        if args.llm in ("stub", "fake"):
            llm_kwargs = {
                "reply": args.llm_reply or None,
                "chunk_delay_ms": args.llm_chunk_delay_ms,
                "chunk_chars": args.llm_chunk_chars,
            }
        elif args.llm in ("transformers", "hf", "qwen3-0.6b", "qwen3-4b", "qwen3"):
            llm_kwargs = {
                "model_path": args.llm_model or None,
                "adapter_path": args.llm_adapter or None,
                "device": args.llm_device,
                "dtype": args.llm_dtype,
                "max_new_tokens": args.llm_max_new_tokens,
            }
        tts_kwargs: dict[str, Any] = {}
        if args.tts in ("piper", "local"):
            tts_kwargs = {"model_path": args.tts_model or None}
        tts_obj = create_tts(args.tts, **tts_kwargs)
        # Piper 模型冷加载移到 session_ready 之前（首轮回复不再承担 ~1.2s 加载延迟）
        preload_tts_adapter(tts_obj)
        cfg = SessionConfig(
            session_id=session_id,
            mode=args.mode,
            policy=args.policy,
            weights_path=str(ROOT / "runtime" / "timing_head" / "weights_v0.1.json"),
            vad=create_vad(args.vad, **vad_kwargs),
            asr=create_asr(args.asr, **asr_factory_kwargs),
            llm=(self.shared_llm if self.shared_llm is not None else create_llm(args.llm, **llm_kwargs)),
            tts=tts_obj,
            tts_mode=args.tts,
            transport=transport,
            session_dir=Path(args.session_dir) / session_id,
            aec_ok=bool(args.aec_ok),
            aec_check=bool(args.aec_check),
            tick_ms=int(args.tick_ms),
            ready_window_ms=int(args.ready_window_ms),
            bargein_min_user_ms=int(args.bargein_min_user_ms),
            clock=clock.now_ms,
            asr_async=args.asr in ("faster-whisper", "whisper", "faster_whisper"),
            save_audio=bool(getattr(args, "save_audio", False)),
        )
        return SessionOrchestrator(cfg)


def create_app(args: argparse.Namespace) -> FastAPI:
    state = ServerState(args)
    state.preload()
    app = FastAPI(title="full-duplex-runtime P7.0", docs_url=None, redoc_url=None)
    app.state.server = state

    if WEB_DIR.exists():
        app.mount("/p7", StaticFiles(directory=str(WEB_DIR)), name="p7")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "service": "full-duplex-p7",
                "mode": args.mode,
                "policy": args.policy,
                "llm": args.llm,
                "llm_model": args.llm_model,
                "llm_device": args.llm_device,
                "llm_dtype": args.llm_dtype,
                "llm_adapter": args.llm_adapter,
                "llm_preloaded": state.shared_llm is not None,
                "llm_load_ms": state.llm_load_ms,
                "llm_warmup": bool(getattr(args, "llm_warmup", True)),
                "llm_warmup_ms": state.llm_warmup_ms,
                "asr": args.asr,
                "asr_model": args.asr_model,
                "asr_device": args.asr_device,
                "asr_compute_type": args.asr_compute_type,
                "vad": args.vad,
                "tts": args.tts,
                "tts_model": args.tts_model,
                "aec_ok": bool(args.aec_ok),
                "aec_check": bool(args.aec_check),
                "active_sessions": len(state.active),
                "max_active_sessions": int(getattr(args, "max_active_sessions", 0) or 0),
                "sessions_started": state.counters["sessions_started"],
                "sessions_closed": state.counters["sessions_closed"],
                "sessions_rejected": state.counters["sessions_rejected"],
                "web_dir": str(WEB_DIR),
            }
        )

    @app.get("/metrics")
    async def metrics() -> JSONResponse:
        """P9 监控埋点：只含计数/配置，不含转写文本或音频。"""
        return JSONResponse(
            {
                "ok": True,
                "service": "full-duplex-p7",
                "uptime_s": round(time.monotonic() - state.started_monotonic, 1),
                "active_sessions": len(state.active),
                "max_active_sessions": int(getattr(args, "max_active_sessions", 0) or 0),
                **state.counters,
                "close_reasons": dict(state.close_reasons),
                "llm_preloaded": state.shared_llm is not None,
                "llm_load_ms": state.llm_load_ms,
                "llm_warmup_ms": state.llm_warmup_ms,
                "mode": args.mode,
                "policy": args.policy,
                "vad": args.vad,
                "asr": args.asr,
                "tts": args.tts,
                "llm": args.llm,
            }
        )

    @app.get("/")
    async def index() -> Any:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            return JSONResponse({"error": "web/p7/index.html 不存在"}, status_code=404)
        return FileResponse(str(index_path))

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clock = SessionClock()
        transport = WSTransport(ws)
        session: SessionOrchestrator | None = None
        ticker: asyncio.Task | None = None
        disconnect_reason = "transport_lost"
        idle_timeout_s = float(getattr(args, "idle_timeout_s", 0) or 0)
        try:
            await ws.send_json(
                {
                    "type": "hello",
                    "protocol": "p7-audio-v0.1",
                    "mode": args.mode,
                    "sample_rate": 16000,
                    "frame_ms": 40,
                    "tts_mode": args.tts,
                    "vad": args.vad,
                    "asr": args.asr,
                    "asr_model": args.asr_model,
                    "policy": args.policy,
                    "aec_ok": bool(args.aec_ok),
                    "aec_check": bool(args.aec_check),
                }
            )
            # 握手：等待 session_start（允许直接发二进制时的兼容）
            first = await asyncio.wait_for(ws.receive(), timeout=20)
            session_id = None
            client_meta: dict[str, Any] = {}
            pending_binary: bytes | None = None
            if first.get("bytes") is not None:
                pending_binary = first["bytes"]
            elif first.get("text") is not None:
                try:
                    msg = json.loads(first["text"])
                except json.JSONDecodeError:
                    msg = {}
                if msg.get("type") == "session_start":
                    session_id = msg.get("session_id")
                    client_meta = msg.get("client") or {}
                else:
                    client_meta = {"first_message": msg}
            session_id = _safe_session_id(session_id)
            max_sessions = int(getattr(args, "max_active_sessions", 0) or 0)
            if max_sessions > 0 and len(state.active) >= max_sessions:
                state.counters["sessions_rejected"] += 1
                try:
                    await ws.send_json(
                        {
                            "type": "error",
                            "code": "server_busy",
                            "message": "服务端并发会话已满（max_active_sessions=%d）" % max_sessions,
                            "active_sessions": len(state.active),
                        }
                    )
                except Exception:
                    pass
                try:
                    await ws.close(code=1013)
                except Exception:
                    pass
                return
            base_id = session_id
            n = 1
            while session_id in state.active:
                n += 1
                session_id = "%s-%d" % (base_id, n)
            session = state.make_session(session_id, transport, clock)
            state.active[session_id] = session
            state.counters["sessions_started"] += 1
            await session.start(t_ms=clock.now_ms(), client_meta=client_meta)
            ticker = asyncio.create_task(_ticker(session, clock, int(args.tick_ms)))
            if pending_binary:
                await session.push_audio(pending_binary, clock.now_ms())
            while True:
                if idle_timeout_s > 0:
                    raw = await asyncio.wait_for(ws.receive(), timeout=idle_timeout_s)
                else:
                    raw = await ws.receive()
                if raw.get("type") == "websocket.disconnect":
                    disconnect_reason = "transport_lost"
                    break
                t = clock.now_ms()
                if raw.get("bytes") is not None:
                    await session.push_audio(raw["bytes"], t)
                    # 让出事件循环：双工音频突发处理时避免 ticker/收包互相饿死（decision_audio_lag）
                    await asyncio.sleep(0)
                    continue
                text = raw.get("text")
                if text is None:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    await session._send({"type": "error", "message": "非法 JSON"})
                    continue
                typ = msg.get("type")
                if typ in ("audio_end", "ptt_up"):
                    await session.on_audio_end(t, source=str(typ))
                elif typ == "playback_event":
                    await session.on_playback_event(msg, t)
                elif typ in ("bargein", "stop"):
                    await session.on_client_bargein(t, reason=str(msg.get("reason") or typ))
                elif typ == "aec_check_start":
                    await session.start_aec_probe(t)
                elif typ == "aec_check_end":
                    await session.finish_aec_probe(t)
                elif typ == "ping":
                    await session._send({"type": "pong", "t_ms": t})
                elif typ == "session_end":
                    await session.close(t)
                    disconnect_reason = "session_end"
                    break
                elif typ == "session_start":
                    await session._send({"type": "error", "message": "会话已开始"})
                else:
                    await session._send({"type": "error", "message": "未知消息类型: " + str(typ)})
        except (WebSocketDisconnect, asyncio.TimeoutError) as exc:
            if isinstance(exc, asyncio.TimeoutError):
                disconnect_reason = "idle_timeout"
        except Exception as exc:  # pragma: no cover - 运行时保护
            traceback.print_exc()
            try:
                await ws.send_json({"type": "error", "message": repr(exc)})
            except Exception:
                pass
        finally:
            if ticker is not None and not ticker.done():
                ticker.cancel()
                try:
                    await ticker
                except (asyncio.CancelledError, Exception):
                    pass
            if session is not None:
                try:
                    if not session._closed:
                        await session.on_transport_lost(clock.now_ms(), reason=disconnect_reason)
                except Exception:
                    traceback.print_exc()
                state.active.pop(session.session_id, None)
                state.counters["sessions_closed"] += 1
                reason_final = getattr(session, "_degraded_reason", None) or disconnect_reason
                state.close_reasons[reason_final] = state.close_reasons.get(reason_final, 0) + 1
                if session.degraded:
                    state.counters["sessions_degraded"] += 1
                if reason_final != "session_end":
                    state.counters["transport_lost"] += 1
            try:
                await ws.close()
            except Exception:
                pass

    return app


async def _ticker(session: SessionOrchestrator, clock: SessionClock, tick_ms: int) -> None:
    """后台决策 tick（100–150ms 一次，覆盖 listening/ready_to_speak/speaking）。"""
    while not session._closed:
        await asyncio.sleep(tick_ms / 1000.0)
        try:
            await session.tick(clock.now_ms())
        except asyncio.CancelledError:
            raise
        except Exception:
            traceback.print_exc()
            session.last_error = traceback.format_exc()
            break


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="P7.0 语音 I/O 最小闭环服务端（无 GPU 路径）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--llm", default="stub",
        help="stub | transformers | qwen3-0.6b | qwen3-4b（本地 Transformers 流式；4B 需 GPU）",
    )
    ap.add_argument("--llm-model", default="", help="本地模型目录（transformers/qwen 用；如 .cache/models/Qwen3-4B-Instruct-2507）")
    ap.add_argument("--llm-device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--llm-dtype", default="auto", help="auto | float32 | bfloat16 | float16")
    ap.add_argument("--llm-max-new-tokens", type=int, default=96)
    ap.add_argument("--llm-adapter", default="", help="可选 P5 LoRA adapter 路径（.cache/p5/lora_adapter.pt；仅在本地 transformers LLM 使用）")
    ap.add_argument("--llm-warmup", action=argparse.BooleanOptionalAction, default=True,
                    help="启动预加载后做一次极短生成（默认开；降低首轮首 token 的一次性开销）")
    ap.add_argument("--llm-reply", default="", help="stub LLM 固定回复（留空用模板）")
    ap.add_argument("--llm-chunk-delay-ms", type=int, default=80)
    ap.add_argument("--llm-chunk-chars", type=int, default=2)
    ap.add_argument("--stub-asr-phrase", default="你好，请介绍一下你自己。", help="stub ASR 的脚本文本")
    ap.add_argument("--stub-asr-phrases", default="",
                    help="stub ASR 多轮脚本短语（用 | 分隔；设置了则按轮依次使用，优先于 --stub-asr-phrase）")
    ap.add_argument("--asr", default="stub", help="stub | faster-whisper")
    ap.add_argument("--asr-model", default="base")
    ap.add_argument("--asr-device", default="cpu", choices=["cpu", "cuda"],
                    help="faster-whisper 设备（默认 cpu；4090 真机门禁建议 cuda + int8_float16）")
    ap.add_argument("--asr-compute-type", default="int8")
    ap.add_argument("--asr-language", default="", help="留空自动检测（中英混合建议 zh 或 en）")
    ap.add_argument("--asr-partial-ms", type=int, default=1500,
                    help="流式 ASR partial 间隔（毫秒）；CPU 演示默认 1500 以减少分块转写抢占")
    ap.add_argument("--vad", default="stub", help="stub | silero")
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--vad-min-silence-ms", type=int, default=300)
    ap.add_argument("--tts", default="browser", help="browser（SpeechSynthesis） | stub | piper（本地流式 TTS）")
    ap.add_argument(
        "--tts-model",
        default=str(ROOT / ".cache" / "models" / "piper" / "en_US-ljspeech-high" / "en_US-ljspeech-high.onnx"),
        help="Piper 声音模型路径（本地 .cache，不入库；许可核对见 reports/p7_audio_report.md）",
    )
    ap.add_argument("--mode", default="ptt", choices=["ptt", "duplex"])
    ap.add_argument("--aec-ok", action="store_true", help="AEC 回环检查已通过（duplex 才允许打断判定）")
    ap.add_argument("--aec-check", action="store_true",
                    help="会话先做回环检查（客户端播放参考音并采集麦克风），通过后才允许 duplex 打断判定")
    ap.add_argument("--policy", default="sft", choices=["sft", "rule"])
    ap.add_argument("--tick-ms", type=int, default=100,
                    help="决策 tick 间隔（毫秒；设计范围 100–150，默认 100 留出 decision_audio_lag 余量）")
    ap.add_argument("--ready-window-ms", type=int, default=3000)
    ap.add_argument("--bargein-min-user-ms", type=int, default=600,
                    help="duplex+AEC 下用户持续说话（非附和）超过该时长 → 护栏让出")
    ap.add_argument("--idle-timeout-s", type=float, default=0.0,
                    help="P8：连接空闲超时（秒；默认 0=关闭）。客户端 5s 心跳；开启后无任何消息/音频则按断线降级")
    ap.add_argument("--max-active-sessions", type=int, default=0,
                    help="P9：同时活跃会话上限（默认 0=不限）；超限的新连接返回 error code=server_busy 并关闭（1013）")
    ap.add_argument("--save-audio", action="store_true",
                    help="调试：把会话收到麦克风 PCM 存为 session_dir/audio.wav（仅本地 .cache，不入库；默认关）")
    ap.add_argument("--session-dir", default=str(ROOT / ".cache" / "p7" / "sessions"))
    ap.add_argument("--ssl-keyfile", default="", help="HTTPS 私钥路径（iPhone Safari / 非 localhost 需要；留空为 HTTP）")
    ap.add_argument("--ssl-certfile", default="", help="HTTPS 证书路径（与 --ssl-keyfile 成对使用）")
    ap.add_argument("--log-level", default="info")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "duplex" and not args.aec_ok:
        if args.aec_check:
            print(
                "[P7] duplex 模式：--aec-check 已开启，打断判定初始禁用，"
                "回环检查通过后自动启用。",
                file=sys.stderr,
            )
        else:
            print(
                "[P7] 警告：duplex 模式未提供 --aec-ok/--aec-check（AEC 回环检查未通过）→ 禁用打断判定，"
                "仅保留连续采集；打断测试请先通过回环检查或使用 ptt。",
                file=sys.stderr,
            )
    import uvicorn

    if bool(args.ssl_keyfile) != bool(args.ssl_certfile):
        print("错误：--ssl-keyfile 与 --ssl-certfile 必须同时提供", file=sys.stderr)
        return 2
    app = create_app(args)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        ssl_keyfile=args.ssl_keyfile or None,
        ssl_certfile=args.ssl_certfile or None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
