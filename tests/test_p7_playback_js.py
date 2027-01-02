import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestServerPcmPlayerJs(unittest.TestCase):
    """Node 单测：验证 web/p7/playback.js 的 ServerPcmPlayer 无缝排程（避免 40ms 块间隙）。"""

    def test_gapless_scheduling_and_events(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node 不在 PATH，跳过服务端 PCM 播放器 JS 测试")
        script = ROOT / "tests" / "js" / "test_playback_pcm.js"
        self.assertTrue(script.exists(), "缺少 %s" % script)
        proc = subprocess.run(
            [node, str(script)], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(proc.returncode, 0, (proc.stdout or "") + (proc.stderr or ""))
