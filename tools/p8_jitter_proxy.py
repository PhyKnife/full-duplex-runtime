#!/usr/bin/env python3
"""本地 WebSocket 抖动注入代理（P8 网络抖动本地模拟；**非真实网络样本/非正式门禁**）。

在客户端与服务端之间双向注入：固定延迟 + 随机抖动 + 周期性突发停顿（burst pause）。
WebSocket/TCP 语义下不丢消息；本代理只延迟/成簇转发消息（保持顺序），用于量化当前 WS PCM16
路径在延迟/抖动下的余量与断线/超时阈值，不用于替代真实网络测试或 P7.2/P8 正式门禁。

通常由 `tools/p8_sim_user.py --net-delay-ms/--net-jitter-ms/--net-burst-*` 自动拉起。

用法：
  python3 tools/p8_jitter_proxy.py --listen-port 9100 --upstream-port 9000 \
      --delay-ms 50 --jitter-ms 30 --burst-every-ms 2000 --burst-pause-ms 250
  # 可选 --cut-after-ms N：仅第一个连接在 N ms 后被断开（模拟网络中断）
"""
from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time
from dataclasses import dataclass

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve


@dataclass
class JitterConfig:
    host: str = "127.0.0.1"
    listen_port: int = 0
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 0
    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    burst_every_ms: float = 2000.0
    burst_pause_ms: float = 0.0
    cut_after_ms: float = 0.0  # >0：连接建立后 N ms 主动断开（模拟网络中断）
    cut_first_connection_only: bool = True  # 默认只切第一个连接（用于断线→手动重连场景，不重复切新会话）
    _cut_done: bool = False

    @property
    def upstream_uri(self) -> str:
        return "ws://%s:%d/ws" % (self.upstream_host, int(self.upstream_port))


def message_delay_ms(cfg: JitterConfig, now_since_start_s: float, rng: random.Random | None = None) -> float:
    """计算单条消息应延迟的毫秒数（延迟 + [0,jitter] + 落在突发窗口时的剩余停顿）。"""
    delay = float(cfg.delay_ms)
    if cfg.jitter_ms > 0:
        r = rng if rng is not None else random
        delay += r.uniform(0.0, float(cfg.jitter_ms))
    if cfg.burst_every_ms > 0 and cfg.burst_pause_ms > 0:
        phase = (now_since_start_s * 1000.0) % float(cfg.burst_every_ms)
        if phase < float(cfg.burst_pause_ms):
            delay += float(cfg.burst_pause_ms) - phase
    return delay


async def _relay(src, dst, cfg: JitterConfig, start: float) -> None:
    """独立 reader 记录到达时间，独立 sender 按“到达时间 + 延迟”发送（避免延迟累加放大）。

    排程按到达时间而不是处理时间计算；同一方向保持消息顺序（后到但更早到期时不插队）。
    """
    arrivals: asyncio.Queue = asyncio.Queue()

    async def reader() -> None:
        try:
            async for msg in src:
                arrivals.put_nowait((time.monotonic(), msg))
        finally:
            arrivals.put_nowait(None)

    async def sender() -> None:
        last_due = 0.0
        while True:
            item = await arrivals.get()
            if item is None:
                break
            arrival, msg = item
            ded = arrival + message_delay_ms(cfg, arrival - start) / 1000.0
            if ded < last_due:
                ded = last_due
            last_due = ded
            wait = ded - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            await dst.send(msg)

    r = asyncio.create_task(reader())
    s = asyncio.create_task(sender())
    try:
        done, _pending = await asyncio.wait({r, s}, return_when=asyncio.FIRST_COMPLETED)
        if r in done:
            # 源端关闭（如服务端发完 session_end 后关闭）：先排空待发送队列，不能丢掉最后的消息
            try:
                await s
            except Exception:
                pass
        else:
            r.cancel()
            try:
                await r
            except Exception:
                pass
    finally:
        for t in (r, s):
            if not t.done():
                t.cancel()


async def _handler(ws, cfg: JitterConfig) -> None:
    start = time.monotonic()
    try:
        async with connect(cfg.upstream_uri, max_size=None, ping_interval=None) as upstream:
            t1 = asyncio.create_task(_relay(ws, upstream, cfg, start))
            t2 = asyncio.create_task(_relay(upstream, ws, cfg, start))
            cut_task = None
            should_cut = cfg.cut_after_ms > 0 and (
                not cfg.cut_first_connection_only or not cfg._cut_done
            )
            if should_cut:
                cfg._cut_done = True

                async def _cut() -> None:
                    await asyncio.sleep(cfg.cut_after_ms / 1000.0)
                    try:
                        await ws.close(code=1011, reason="simulated_network_cut")
                    except Exception:
                        pass
                    try:
                        await upstream.close()
                    except Exception:
                        pass

                cut_task = asyncio.create_task(_cut())
            try:
                done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if cut_task is not None and not cut_task.done():
                    cut_task.cancel()
            for task in done:
                try:
                    task.result()
                except Exception:
                    pass
            if pending:
                # 一端（如浏览器直接关闭）结束时，给另一方向最多 2s 排空待发送消息/关闭帧，
                # 避免丢掉 session_end 等最后一条业务消息（否则会话被记为 transport_lost）。
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending, return_exceptions=True), timeout=2.0
                    )
                except asyncio.TimeoutError:
                    for task in pending:
                        task.cancel()
    except Exception:
        try:
            await ws.close()
        except Exception:
            pass


async def serve_proxy(cfg: JitterConfig) -> None:
    async with serve(
        lambda ws: _handler(ws, cfg), cfg.host, int(cfg.listen_port),
        max_size=None, ping_interval=None,
    ):
        print(
            "JITTER_PROXY_READY listen=%s:%d upstream=%s delay_ms=%s jitter_ms=%s burst_every_ms=%s burst_pause_ms=%s"
            % (cfg.host, cfg.listen_port, cfg.upstream_uri, cfg.delay_ms, cfg.jitter_ms,
               cfg.burst_every_ms, cfg.burst_pause_ms),
            flush=True,
        )
        await asyncio.Event().wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本地 WebSocket 抖动注入代理（P8 本地模拟，非真实网络）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, required=True)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, required=True)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="单方向固定额外延迟（毫秒）")
    ap.add_argument("--jitter-ms", type=float, default=0.0, help="单方向随机抖动上限（0..jitter 毫秒，均匀）")
    ap.add_argument("--burst-every-ms", type=float, default=2000.0, help="突发停顿周期（毫秒）")
    ap.add_argument("--burst-pause-ms", type=float, default=0.0, help="每个周期的突发停顿窗口（毫秒）")
    ap.add_argument("--cut-after-ms", type=float, default=0.0, help="连接建立后 N ms 主动断开（模拟网络中断；0=关闭）")
    args = ap.parse_args(argv)
    cfg = JitterConfig(
        host=args.host, listen_port=args.listen_port,
        upstream_host=args.upstream_host, upstream_port=args.upstream_port,
        delay_ms=args.delay_ms, jitter_ms=args.jitter_ms,
        burst_every_ms=args.burst_every_ms, burst_pause_ms=args.burst_pause_ms,
        cut_after_ms=args.cut_after_ms,
    )
    try:
        asyncio.run(serve_proxy(cfg))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
