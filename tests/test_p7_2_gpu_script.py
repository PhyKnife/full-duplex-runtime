"""新 GPU 镜像 P7.2 真机门禁脚本（scripts/run_p7_2_device_gate_gpu.sh）的单测。

只做静态检查：脚本存在/可执行、bash -n 通过、关键准备/启动步骤齐全、
健康摘要注入不依赖 herestring（曾因 `python3 - <<'PY' <<<"$HEALTH"` 被覆盖而报错）。
不运行脚本（需要 GPU/模型/网络）。
"""
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_p7_2_device_gate_gpu.sh"


class TestP7GpuGateScript(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "缺少脚本: %s" % SCRIPT)
        self.text = SCRIPT.read_text(encoding="utf-8")

    def test_script_is_executable(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK), "脚本应可执行（chmod +x）")

    def test_bash_syntax(self):
        res = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_key_steps_present(self):
        for needle in (
            "P7_LLM=qwen3-4b",
            "P7_VAD=silero",
            "P7_ASR=faster-whisper",
            "scripts/setup_gpu_env.sh",
            "scripts/setup_p7_env.sh",
            "scripts/download_model.sh",
            "scripts/run_p7_demo.sh",
            "llm_preloaded",
            "duplex",
            "check",
            "P7_TTS",
            "P7_AEC_CHECK=1",
            "P7_GATE_SKIP_SETUP",
            "P7_GATE_PULL",
            "P7_AUTO_DOWNLOAD",
            "P7_PORT",
        ):
            self.assertIn(needle, self.text, "脚本缺少关键步骤: " + needle)

    def test_health_summary_uses_env_not_herestring(self):
        # 健康摘要从环境变量注入（`python3 - <<'PY' <<<"$HEALTH"` 会被 herestring 覆盖 stdin 导致把 JSON 当代码）
        self.assertIn('HEALTH_JSON="$HEALTH" python3 - <<\'PY\'', self.text)
        self.assertNotIn('<<<"$HEALTH"', self.text)
        self.assertIn('os.environ.get("HEALTH_JSON")', self.text)

    def test_usage_and_modes_documented(self):
        self.assertIn("run_p7_2_device_gate_gpu.sh [check|ptt|duplex]", self.text)
        self.assertIn(".cache/p7/gate", self.text)
        self.assertIn("docs/P7_2_DEVICE_GATE.md", self.text)


if __name__ == "__main__":
    unittest.main()
