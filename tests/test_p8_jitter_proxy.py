import asyncio
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.p8_jitter_proxy import JitterConfig, message_delay_ms  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402


class TestJitterProxyMath(unittest.TestCase):
    def test_delay_and_jitter_bounds(self):
        cfg = JitterConfig(delay_ms=50, jitter_ms=30, burst_pause_ms=0)
        import random
        rng = random.Random(0)
        values = [message_delay_ms(cfg, 0.5, rng) for _ in range(50)]
        self.assertTrue(all(50 <= v <= 80 for v in values))

    def test_burst_window_adds_remaining_pause(self):
        cfg = JitterConfig(delay_ms=10, jitter_ms=0, burst_every_ms=2000, burst_pause_ms=300)
        # phase 100ms → 还需等 200ms；phase 500ms → 不在停顿窗口
        self.assertAlmostEqual(message_delay_ms(cfg, 0.1), 210.0)
        self.assertAlmostEqual(message_delay_ms(cfg, 0.5), 10.0)
        # phase 0 → 300ms；phase 1999ms → 不在窗口（phase 1999 > 300）
        self.assertAlmostEqual(message_delay_ms(cfg, 0.0), 310.0)
        self.assertAlmostEqual(message_delay_ms(cfg, 1.999), 10.0)


class TestJitterProxyForwarding(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_delays_and_forwards(self):
        async def echo(ws):
            async for msg in ws:
                await ws.send(msg)

        server = await serve(echo, "127.0.0.1", 0, max_size=None)
        upstream_port = server.sockets[0].getsockname()[1]
        # find a free proxy port
        import socket as _socket

        s = _socket.socket()
        s.bind(("127.0.0.1", 0))
        proxy_port = s.getsockname()[1]
        s.close()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "p8_jitter_proxy.py"),
             "--listen-port", str(proxy_port), "--upstream-port", str(upstream_port),
             "--delay-ms", "80", "--jitter-ms", "0", "--burst-pause-ms", "0"],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            # wait for proxy port
            for _ in range(100):
                try:
                    r, w = await asyncio.open_connection("127.0.0.1", proxy_port)
                    w.close()
                    await w.wait_closed()
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            t0 = time.monotonic()
            async with connect("ws://127.0.0.1:%d/ws" % proxy_port, max_size=None) as ws:
                await ws.send("ping")
                msg = await asyncio.wait_for(ws.recv(), 5)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(msg, "ping")
            self.assertGreaterEqual(elapsed_ms, 150.0, "往返各 80ms 延迟应 ≥160ms 左右")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.close()
            await server.wait_closed()


    async def test_drains_messages_when_upstream_closes(self):
        async def burst(ws):
            for i in range(3):
                await ws.send("m%d" % i)
            await ws.close()

        server = await serve(burst, "127.0.0.1", 0, max_size=None)
        upstream_port = server.sockets[0].getsockname()[1]
        import socket as _socket

        s = _socket.socket()
        s.bind(("127.0.0.1", 0))
        proxy_port = s.getsockname()[1]
        s.close()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "p8_jitter_proxy.py"),
             "--listen-port", str(proxy_port), "--upstream-port", str(upstream_port),
             "--delay-ms", "50", "--jitter-ms", "0", "--burst-pause-ms", "0"],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                try:
                    r, w = await asyncio.open_connection("127.0.0.1", proxy_port)
                    w.close()
                    await w.wait_closed()
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            got = []
            async with connect("ws://127.0.0.1:%d/ws" % proxy_port, max_size=None) as ws:
                try:
                    async for msg in ws:
                        got.append(msg)
                except Exception:
                    pass
            self.assertEqual(got, ["m0", "m1", "m2"], "源端关闭前应排空待发送消息")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.close()
            await server.wait_closed()


    async def test_cut_after_ms_closes_connection(self):
        async def echo(ws):
            async for msg in ws:
                await ws.send(msg)

        server = await serve(echo, "127.0.0.1", 0, max_size=None)
        upstream_port = server.sockets[0].getsockname()[1]
        import socket as _socket

        s = _socket.socket()
        s.bind(("127.0.0.1", 0))
        proxy_port = s.getsockname()[1]
        s.close()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / ".cache" / "vendor") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "p8_jitter_proxy.py"),
             "--listen-port", str(proxy_port), "--upstream-port", str(upstream_port),
             "--delay-ms", "0", "--jitter-ms", "0", "--burst-pause-ms", "0",
             "--cut-after-ms", "150"],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                try:
                    r, w = await asyncio.open_connection("127.0.0.1", proxy_port)
                    w.close()
                    await w.wait_closed()
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            closed = False
            async with connect("ws://127.0.0.1:%d/ws" % proxy_port, max_size=None) as ws:
                try:
                    for _ in range(50):
                        msg = await asyncio.wait_for(ws.recv(), timeout=0.2)
                        if msg is None:
                            break
                except Exception:
                    closed = True
            self.assertTrue(closed, "cut-after-ms 到点后连接应被断开")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.close()
            await server.wait_closed()


if __name__ == "__main__":
    unittest.main()
