"""P9.0 产品化门禁的纯函数/配置单测（隐私模式、监控检查、服务端默认参数）。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit.privacy_check import run_privacy_audit, scan_text_for_secrets  # noqa: E402
from runtime.audio.server import parse_args  # noqa: E402
from tools.p9_product_gate import _monitoring_checks  # noqa: E402


class TestPrivacyScan(unittest.TestCase):
    def test_detects_secret_values_without_returning_them(self):
        # 运行时拼接，避免测试源码本身被凭据模式命中
        key_line = "token = " + "sk-" + "a" * 24
        env_line = "DASHSCOPE_API_KEY=" + "b" * 20
        bearer_line = "Authorization: Bearer " + "c" * 24
        priv_line = "-----BEGIN " + "RSA PRIVATE KEY-----"
        text = "\n".join([key_line, env_line, bearer_line, priv_line])
        hits = scan_text_for_secrets(text)
        names = {name for name, _ in hits}
        self.assertIn("openai_style_key", names)
        self.assertIn("api_key_assignment", names)
        self.assertIn("bearer_token", names)
        self.assertIn("private_key_block", names)
        for name, lineno in hits:
            self.assertIsInstance(name, str)
            self.assertIsInstance(lineno, int)
            self.assertGreaterEqual(lineno, 1)

    def test_env_reference_and_placeholder_not_flagged(self):
        text = "\n".join([
            'export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-}"',
            '# DEEPSEEK_API_KEY=待填',
            'os.environ.get("DASHSCOPE_API_KEY")',
            "P7_QWEN_BASE=https://example.com/v1",
        ])
        self.assertEqual(scan_text_for_secrets(text), [])

    def test_repo_privacy_audit_passes(self):
        result = run_privacy_audit(ROOT)
        self.assertTrue(result["all_pass"], result)
        gate_checks = [c for c in result["checks"] if c["gate"]]
        self.assertTrue(gate_checks)
        self.assertTrue(all(c["ok"] for c in gate_checks))
        manual = next(c for c in result["checks"] if c["name"] == "manual_acceptance_record_untouched")
        self.assertFalse(manual["gate"])


class TestServerDefaults(unittest.TestCase):
    def test_defaults_local_bind_and_no_session_cap(self):
        args = parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.max_active_sessions, 0)
        self.assertEqual(args.idle_timeout_s, 0.0)

    def test_max_active_sessions_parsed(self):
        args = parse_args(["--max-active-sessions", "2", "--idle-timeout-s", "30"])
        self.assertEqual(args.max_active_sessions, 2)
        self.assertEqual(args.idle_timeout_s, 30.0)


class TestMonitoringChecks(unittest.TestCase):
    def _metrics(self):
        return {
            "ok": True, "service": "full-duplex-p7", "uptime_s": 1.0,
            "active_sessions": 0, "max_active_sessions": 0,
            "sessions_started": 4, "sessions_closed": 4, "sessions_rejected": 0,
            "sessions_degraded": 0, "transport_lost": 0, "close_reasons": {"session_end": 4},
            "llm_preloaded": False, "llm_load_ms": None, "llm_warmup_ms": None,
            "mode": "ptt", "policy": "rule", "vad": "stub", "asr": "stub",
            "tts": "browser", "llm": "stub",
        }

    def test_all_checks_pass(self):
        health = {"ok": True, "active_sessions": 0, "max_active_sessions": 0, "sessions_started": 4}
        checks = dict(_monitoring_checks(self._metrics(), health, clients=4))
        self.assertTrue(all(checks.values()), checks)

    def test_transcript_field_fails_and_unknown_field_allowed(self):
        metrics = self._metrics()
        metrics["transcript"] = "不应出现在监控里"
        checks = dict(_monitoring_checks(metrics, {"ok": True, "active_sessions": 0,
                                                   "max_active_sessions": 0,
                                                   "sessions_started": 4}, clients=4))
        self.assertFalse(checks["metrics_no_transcript_audio_fields"])
        self.assertTrue(checks["metrics_fields_present"])

    def test_missing_counter_and_mismatch_fail(self):
        metrics = self._metrics()
        del metrics["sessions_closed"]
        metrics["sessions_started"] = 3
        checks = dict(_monitoring_checks(metrics, {"ok": True, "active_sessions": 0,
                                                   "max_active_sessions": 0,
                                                   "sessions_started": 3}, clients=4))
        self.assertFalse(checks["metrics_fields_present"])
        self.assertFalse(checks["metrics_sessions_started"])

    def test_config_echo_follows_selected_llm(self):
        health = {"ok": True, "active_sessions": 0, "max_active_sessions": 0, "sessions_started": 4}
        metrics = self._metrics()
        metrics["llm"] = "transformers"
        checks = dict(_monitoring_checks(metrics, health, clients=4, llm="transformers"))
        self.assertTrue(checks["metrics_config_echo"])
        checks_wrong = dict(_monitoring_checks(metrics, health, clients=4, llm="stub"))
        self.assertFalse(checks_wrong["metrics_config_echo"])
        # stub 指标 + transformers 期望也不应通过
        stub_metrics = self._metrics()
        checks_cross = dict(_monitoring_checks(stub_metrics, health, clients=4, llm="transformers"))
        self.assertFalse(checks_cross["metrics_config_echo"])


if __name__ == "__main__":
    unittest.main()
