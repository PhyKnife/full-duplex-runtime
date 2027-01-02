"""P7 浏览器伪媒体自动端到端工具的单测（不启动浏览器；完整 E2E 由脚本单独运行）。

完整浏览器 E2E 需要 `.cache` 下的 Playwright/Chromium（不入库），默认单测不执行；
需要时设环境变量 RUN_BROWSER_E2E=1 触发（约 25s）。
"""
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.p7_browser_e2e import _make_fake_wav, _server_args  # noqa: E402


class TestBrowserE2EHelpers(unittest.TestCase):
    def test_fake_wav_is_16k_mono(self):
        with tempfile.TemporaryDirectory() as td:
            p = _make_fake_wav(Path(td) / "f.wav", ms=1000)
            with wave.open(str(p), "rb") as w:
                self.assertEqual(w.getnchannels(), 1)
                self.assertEqual(w.getframerate(), 16000)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertEqual(w.getnframes(), 16000)
            self.assertGreater(p.stat().st_size, 30000)

    def test_ptt_server_args_have_idle_timeout_and_stub(self):
        cmd = _server_args("browser_ptt", 8000, Path("/tmp/sessions"))
        self.assertEqual(cmd[cmd.index("--mode") + 1], "ptt")
        self.assertEqual(cmd[cmd.index("--idle-timeout-s") + 1], "7")
        self.assertEqual(cmd[cmd.index("--vad") + 1], "stub")
        self.assertEqual(cmd[cmd.index("--asr") + 1], "stub")
        self.assertEqual(cmd[cmd.index("--llm") + 1], "stub")
        self.assertEqual(cmd[cmd.index("--tts") + 1], "browser")

    def test_duplex_aec_args(self):
        cmd = _server_args("browser_aec_duplex", 8000, Path("/tmp/sessions"))
        self.assertEqual(cmd[cmd.index("--mode") + 1], "duplex")
        self.assertIn("--aec-check", cmd)
        self.assertNotIn("--idle-timeout-s", cmd)

    def test_disconnect_args_ptt(self):
        cmd = _server_args("browser_disconnect", 8000, Path("/tmp/sessions"))
        self.assertEqual(cmd[cmd.index("--mode") + 1], "ptt")

    def test_network_drop_args_ptt(self):
        cmd = _server_args("browser_network_drop", 8000, Path("/tmp/sessions"))
        self.assertEqual(cmd[cmd.index("--mode") + 1], "ptt")
        self.assertEqual(cmd[cmd.index("--tts") + 1], "browser")

    def test_pcm_playback_args_piper(self):
        cmd = _server_args("browser_pcm_playback", 8000, Path("/tmp/sessions"))
        self.assertEqual(cmd[cmd.index("--mode") + 1], "ptt")
        self.assertEqual(cmd[cmd.index("--tts") + 1], "piper")
        self.assertEqual(cmd[cmd.index("--llm") + 1], "stub")
        self.assertIn("Hello. This is a local streaming text to speech test.", cmd)


@unittest.skipUnless(os.environ.get("RUN_BROWSER_E2E") == "1",
                     "完整浏览器 E2E 需 RUN_BROWSER_E2E=1")
class TestBrowserE2EFull(unittest.TestCase):
    def test_full_e2e(self):
        from tools.p7_browser_e2e import main as e2e_main

        with tempfile.TemporaryDirectory() as td:
            rc = e2e_main(["--metrics", str(Path(td) / "m.json"), "--report", str(Path(td) / "r.md")])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
