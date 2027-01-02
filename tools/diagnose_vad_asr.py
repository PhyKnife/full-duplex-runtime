#!/usr/bin/env python3
"""离线诊断 vad_asr_end：读取含调试录音 audio.wav 的会话，重算 Silero chunk 概率/能量，
查看 VAD speech_end 尾部，并评估不同 energy_floor 下 VAD 结束边界 vs ASR 词尾的偏差。

前提：会话通过 `P7_SAVE_AUDIO=1`（服务端 `--save-audio`）保存了 `audio.wav`（仅在 .cache，不入库）。

用法：
  PYTHONPATH=.cache/vendor:. python3 tools/diagnose_vad_asr.py \
      --session .cache/p7/sessions/<session_id>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.audio.adapters import VAD_CHUNK_BYTES, VAD_CHUNK_SAMPLES, SAMPLE_RATE  # noqa: E402

CHUNK_MS = VAD_CHUNK_SAMPLES * 1000.0 / SAMPLE_RATE  # 32ms


def _load_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
            raise SystemExit("audio.wav 不是 16kHz mono PCM16: channels=%s width=%s rate=%s" % (
                w.getnchannels(), w.getsampwidth(), w.getframerate()))
        return w.readframes(w.getnframes())


def _chunk_energy(chunk: bytes) -> float:
    import numpy as np
    a = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
    return float(math.sqrt(float((a * a).mean())))


def _map_streams(records: list[dict[str, Any]]) -> tuple[
    dict[int, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    """把时间轴帧映射到 audio.wav 字节偏移与 PTT 音频流。

    AEC 回环探测帧会写入 audio.wav，但**不喂 VAD/ASR**（session.push_audio 直接返回），
    因此它们只推进 audio.wav 的字节偏移，不能计入任何语音流；否则流内 chunk 位置会整体
    偏移（vad_asr_end 诊断出现数千/上万 ms 的假偏差）。
    """
    streams: dict[int, dict[str, Any]] = {}
    current = 0
    pending_new = False
    wav_off = 0
    vad_events: list[dict[str, Any]] = []
    commits: list[dict[str, Any]] = []
    for rec in records:
        typ = rec.get("type")
        if typ == "client_event" and rec.get("event") == "audio_end":
            pending_new = True
        elif typ == "frame":
            n_bytes = int(rec.get("n_bytes", 0))
            if rec.get("aec_probe"):
                wav_off += n_bytes  # 探测帧在 audio.wav 中，但不属于 VAD/ASR 语音流
                continue
            if pending_new:
                current += 1
                pending_new = False
            st = streams.setdefault(current, {"frames": [], "cum_ms": 0.0,
                                              "wall_start": rec["t_ms"] - rec.get("ms", 40)})
            dur = float(rec.get("ms", 40))
            info = {"wav_start": wav_off, "wav_end": wav_off + n_bytes}
            wav_off += n_bytes
            st["frames"].append(info)
            st["cum_ms"] += dur
        elif typ == "vad":
            vad_events.append({
                "stream": current, "kind": rec.get("kind"),
                "event_t_ms": rec.get("event_t_ms"), "detect_t_ms": rec.get("detect_t_ms"),
                "t_ms": rec.get("t_ms"), "prob": rec.get("prob"), "energy": rec.get("energy"),
            })
        elif typ == "asr_committed":
            ws = rec.get("words") or []
            commits.append({
                "t_ms": rec.get("t_ms"), "text": rec.get("text"),
                "last_word_end": ws[-1]["end_ms"] if ws else None,
                "words_n": len(ws), "wall": rec.get("event_t_ms"),
            })
    return streams, vad_events, commits


def diagnose(session_dir: Path, floors: list[float], threshold: float = 0.5,
             window: int = 14) -> list[str]:
    timeline_path = session_dir / "timeline.jsonl"
    wav_path = session_dir / "audio.wav"
    if not timeline_path.exists():
        raise SystemExit("缺少 %s" % timeline_path)
    if not wav_path.exists():
        raise SystemExit(
            "缺少 %s：请用 P7_SAVE_AUDIO=1（服务端 --save-audio）重跑一次会话" % wav_path)
    records = [json.loads(line) for line in timeline_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pcm = _load_wav(wav_path)
    streams, vad_events, commits = _map_streams(records)

    # 读取模型，按流顺序对 chunk 计算 prob/energy（与服务器一致：chunks 从流首对齐，尾帧不足 32ms 丢弃）
    from silero_vad import load_silero_vad
    import torch
    model = load_silero_vad(onnx=True)
    for sid in sorted(streams):
        st = streams[sid]
        if not st["frames"]:
            continue
        # 只拼接该语音流自己的帧（跳过流间/开头的 AEC 探测帧字节）
        data = b"".join(pcm[f["wav_start"]:f["wav_end"]] for f in st["frames"])
        n_chunks = len(data) // VAD_CHUNK_BYTES
        probs: list[float] = []
        energies: list[float] = []
        for i in range(n_chunks):
            chunk = data[i * VAD_CHUNK_BYTES:(i + 1) * VAD_CHUNK_BYTES]
            audio = (torch.frombuffer(bytearray(chunk), dtype=torch.int16).float() / 32768.0).unsqueeze(0)
            out = model(audio, SAMPLE_RATE)
            probs.append(float(out.item()) if hasattr(out, "item") else float(out))
            energies.append(_chunk_energy(chunk))
        st["probs"] = probs
        st["energies"] = energies
        st["n_chunks"] = n_chunks

    lines: list[str] = []
    lines.append("会话: %s；流数: %d；VAD 事件: %d；commits: %d" % (
        session_dir.name, len(streams), len(vad_events), len(commits)))
    ends = [e for e in vad_events if e["kind"] == "speech_end"]
    starts = [e for e in vad_events if e["kind"] == "speech_start"]
    for i, (ve, c) in enumerate(zip(ends, commits)):
        sid = ve["stream"]
        st = streams.get(sid)
        wall_start = st["wall_start"] if st else 0
        local_end = (ve["event_t_ms"] or 0) - wall_start
        lines.append("")
        lines.append("== 段 %d（stream %d）text=%r 段词尾 ASR=%s ms；VAD speech_end event_t=%s（流内 %.0fms）" % (
            i + 1, sid, c.get("text"), c.get("last_word_end"), ve.get("event_t_ms"), local_end))
        if not st:
            continue
        idx = int(round(local_end / CHUNK_MS)) - 1
        lo = max(0, idx - window)
        hi = min(st["n_chunks"], idx + 3)
        lines.append("  尾部 chunks（idx: 流内ms prob energy voiced@0.015 ...）:")
        for j in range(lo, hi):
            p = st["probs"][j]
            e = st["energies"][j]
            marks = " ".join(
                "%s" % ("V" if (p >= threshold and e >= f) else ".")
                for f in floors)
            lines.append("    %4d: %6.0fms prob=%.3f energy=%.4f %s" % (
                j, (j + 1) * CHUNK_MS, p, e, marks))
        lines.append("  不同 energy_floor 的最后一个 voiced chunk（与 ASR 词尾偏差）:")
        for f in floors:
            cand = None
            for j in range(min(idx, st["n_chunks"] - 1), -1, -1):
                if st["probs"][j] >= threshold and st["energies"][j] >= f:
                    cand = j
                    break
            if cand is None:
                lines.append("    floor=%.3f -> 无 voiced chunk" % f)
                continue
            end_session = wall_start + (cand + 1) * CHUNK_MS
            last = c.get("last_word_end")
            dev = None if last is None else abs(end_session - last)
            lines.append("    floor=%.3f -> last_voiced_end=%.0fms  session_end=%.0fms  偏差=%s ms" % (
                f, (cand + 1) * CHUNK_MS, end_session, "%.0f" % dev if dev is not None else "-"))
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="离线诊断 VAD/ASR 结束边界（需 audio.wav 调试录音）")
    ap.add_argument("--session", required=True, help="会话目录（含 timeline.jsonl 与 audio.wav）")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--floors", default="0.015,0.025,0.035,0.05")
    ap.add_argument("--window", type=int, default=14)
    args = ap.parse_args(argv)
    floors = [float(x) for x in args.floors.split(",") if x.strip()]
    lines = diagnose(Path(args.session), floors, args.threshold, args.window)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
