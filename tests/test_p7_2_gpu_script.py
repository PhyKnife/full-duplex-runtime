"""新 GPU 镜像 P7.2 真机门禁脚本（scripts/run_p7_2_device_gate_gpu.sh）的单测。

只做静态检查：脚本存在/可执行、bash -n 通过、关键准备/启动步骤齐全、
健康摘要注入不依赖 herestring（曾因 `python3 - <<'PY' <<<"$HEALTH"` 被覆盖而报错）。
不运行脚本（需要 GPU/模型/网络）。
"""
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_p7_2_device_gate_gpu.sh"


def _write_safetensors(path: Path, data_len: int = 4) -> None:
    """写一个最小合法 safetensors 文件（8 字节头长度 + JSON 头 + 数据）。"""
    header = json.dumps({
        "w": {"dtype": "F16", "shape": [data_len // 2], "data_offsets": [0, data_len]}
    }).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * data_len)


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
            "P7_GATE_SETUP_TIMEOUT_S",
            "未检测到可用 GPU",
            "run_setup",
            "P7_GATE_SETUP_TIMEOUT_S:-7200",
            "-gt 0",
            "download_model.sh --check",
            "silero_vad",
            "faster_whisper",
            "P7_GATE_BIND_HOST",
            'P7_HOST="$BIND_HOST"',
            "0.0.0.0",
            "P7_ASR_DEVICE:-cuda",
            "int8_float16",
            "P7_ASR_COMPUTE_TYPE",
            "faster-whisper 预检 OK",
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

    def test_gpu_guard_runs_before_any_install(self):
        # 无 GPU 的本机必须在任何安装/清理前退出（setup_gpu_env.sh 会清理旧 torch）
        guard = self.text.index("未检测到可用 GPU")
        setup = self.text.index("run_setup \"setup_gpu_env.sh\"")
        self.assertLess(guard, setup, "GPU 检查应先于 setup_gpu_env.sh")

    def test_torch_install_shows_progress_and_has_timeout(self):
        # setup_gpu_env.sh 不应再用 --quiet 静默下载（CUDA torch 1–3GB 看起来像卡住），且应有 pip 超时/重试
        setup_gpu = (ROOT / "scripts" / "setup_gpu_env.sh").read_text(encoding="utf-8")
        self.assertNotIn("--quiet", setup_gpu)
        self.assertIn("--timeout 60 --retries 3", setup_gpu)
        self.assertIn("不代表卡死", setup_gpu)
        self.assertIn("P7_GATE_SKIP_GPU_ENV", setup_gpu)
        self.assertIn("/tmp/pip-*", setup_gpu)

    def test_torch_index_override_keeps_auto_spec(self):
        # 只设 TORCH_INDEX_URL 时仍应按驱动自动补 TORCH_SPEC（否则 pip 收到空 requirement）
        setup_gpu = (ROOT / "scripts" / "setup_gpu_env.sh").read_text(encoding="utf-8")
        self.assertIn('if [ -z "$TORCH_SPEC" ]; then', setup_gpu)
        self.assertNotIn('if [ -z "$TORCH_SPEC" ] && [ -z "$TORCH_INDEX_URL" ]; then', setup_gpu)
        self.assertIn('TORCH_INDEX_URL="$DEFAULT_TORCH_INDEX_URL"', setup_gpu)

    def test_model_download_resume_hint(self):
        # 4B 模型 ~8GB：超时/中断后应能断点续传（不能只能删目录重下）
        download = (ROOT / "scripts" / "download_model.sh").read_text(encoding="utf-8")
        self.assertIn("断点续传", download)
        self.assertIn("snapshot_download", download)

    def test_download_model_check_mode_completeness(self):
        # config.json 存在 ≠ 模型完整：需权重分片齐全、safetensors 文件长度符合头部声明、tokenizer 存在；
        # 残留 .incomplete 只告警（旧实现会误报完整模型为不完整）
        script = ROOT / "scripts" / "download_model.sh"
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            env = dict(os.environ)
            env["MODEL_DIR"] = str(d)

            def check():
                return subprocess.run(
                    ["bash", str(script), "--check"], env=env, capture_output=True, text=True
                )

            (d / "config.json").write_text("{}", encoding="utf-8")
            r = check()
            self.assertNotEqual(r.returncode, 0, "仅 config.json 应判为不完整")
            self.assertIn("权重", r.stdout)
            _write_safetensors(d / "model.safetensors")
            self.assertNotEqual(check().returncode, 0, "缺 tokenizer 应判为不完整")
            (d / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertEqual(check().returncode, 0)
            inc = d / ".cache" / "huggingface" / "download"
            inc.mkdir(parents=True)
            (inc / "w.incomplete").write_bytes(b"x")
            r = check()
            self.assertEqual(r.returncode, 0, "残留 .incomplete 不应判为不完整: " + r.stdout + r.stderr)
            self.assertIn("不据此判失败", r.stdout)
            # index 模式：metadata.total_size 不可作为文件大小判据（官方 Qwen3-4B 的 total_size 比
            # 实际分片文件之和大 609552 字节）；改用 safetensors 头/数据长度校验
            (d / "model.safetensors").unlink()
            (d / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 99999999999},
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                },
            }), encoding="utf-8")
            _write_safetensors(d / "model-00001-of-00002.safetensors")
            r = check()
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("model-00002-of-00002.safetensors", r.stdout)
            _write_safetensors(d / "model-00002-of-00002.safetensors")
            r = check()
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            # 分片被截断（如中断/损坏）→ 头声明的数据长度超过文件大小 → 判不完整
            shard2 = d / "model-00002-of-00002.safetensors"
            shard2.write_bytes(shard2.read_bytes()[:-1])
            r = check()
            self.assertNotEqual(r.returncode, 0, "截断分片应判为不完整")
            self.assertIn("文件不完整", r.stdout)
            _write_safetensors(shard2)
            self.assertEqual(check().returncode, 0)

    def test_setup_p7_env_installs_base_runtime_deps(self):
        # 新镜像缺 numpy：语音依赖用 --no-deps 安装不会补依赖，需显式补齐
        setup = (ROOT / "scripts" / "setup_p7_env.sh").read_text(encoding="utf-8")
        self.assertIn("基础运行时依赖", setup)
        self.assertIn("numpy pyyaml tqdm huggingface_hub safetensors packaging requests", setup)
        self.assertIn("protobuf flatbuffers coloredlogs numpy", setup)
        # tokenizers 不能无约束装（会拉 1.x 与 transformers 冲突）：交给 transformers 依赖解析
        self.assertNotIn("numpy pyyaml tqdm tokenizers", setup)
        self.assertIn('if ! PYTHONPATH="$VENDOR" "$PY" -c "import transformers"', setup)
        self.assertIn('rm -rf "$VENDOR/tokenizers"', setup)
        self.assertIn('"$PY" -m pip install "${PIP_OPTS[@]}" --upgrade transformers', setup)

    def test_setup_gpu_env_ensures_transformers_when_torch_skipped(self):
        # 系统自带 CUDA torch 时 setup_gpu_env 会跳过 torch 安装，但仍需 transformers/accelerate
        setup = (ROOT / "scripts" / "setup_gpu_env.sh").read_text(encoding="utf-8")
        self.assertIn("import transformers, accelerate", setup)
        self.assertIn("--upgrade transformers", setup)
        self.assertIn("--no-deps --upgrade accelerate", setup)
        self.assertIn('rm -rf "$VENDOR/tokenizers"', setup)
        # 不再无约束一起装 tokenizers（tokenizers 1.x 会破坏 transformers）
        self.assertNotIn("regex tokenizers safetensors", setup)
        self.assertIn("ENSURE_PIP_ARGS", setup)

    def test_setup_p7_env_downloads_without_curl(self):
        # 新 GPU 镜像常无 curl：样本/Piper 声音下载需回退到 python urllib
        setup = (ROOT / "scripts" / "setup_p7_env.sh").read_text(encoding="utf-8")
        self.assertIn("fetch_url()", setup)
        self.assertIn("urllib.request", setup)
        self.assertNotIn("curl -sL -o", setup)
        # Piper 不可用（piper-phonemize 无当前 Python wheel）时给出明确提示但不阻断
        self.assertIn("piper-phonemize 1.1.0 只有部分 Python 版本", setup)
        # P7_TTS=piper 时门禁预检 piper 可导入
        self.assertIn('import piper', self.text)
        self.assertIn("piper-phonemize 1.1.0 无当前 Python 版本 wheel", self.text)

    def test_asr_device_gpu_default_and_demo_passthrough(self):
        # 4090 上 ASR 默认用 GPU（过去 server 硬编码 cpu，识别很慢、首音频超目标）
        demo = (ROOT / "scripts" / "run_p7_demo.sh").read_text(encoding="utf-8")
        self.assertIn('--asr-device "${P7_ASR_DEVICE:-cpu}"', demo)
        self.assertIn('--asr-compute-type "${P7_ASR_COMPUTE_TYPE:-int8}"', demo)
        self.assertIn("nvidia/*/lib", demo)
        self.assertIn("LD_LIBRARY_PATH", demo)
        self.assertIn('P7_ASR_DEVICE="$ASR_DEVICE" P7_ASR_COMPUTE_TYPE="$ASR_COMPUTE"', self.text)
        self.assertIn("LD_LIBRARY_PATH", self.text)

    def test_server_asr_device_argument(self):
        from runtime.audio.server import parse_args

        args = parse_args([])
        self.assertEqual(args.asr_device, "cpu")
        self.assertEqual(args.asr_compute_type, "int8")
        args = parse_args(["--asr-device", "cuda", "--asr-compute-type", "int8_float16"])
        self.assertEqual(args.asr_device, "cuda")
        self.assertEqual(args.asr_compute_type, "int8_float16")

    def test_asr_name_includes_device_for_evidence(self):
        # 证据报告来自 session_start.asr；名字应能看出 device/compute（不加载模型）
        from runtime.audio.adapters import FasterWhisperASR

        asr = FasterWhisperASR(model_size="small", device="cuda", compute_type="int8_float16")
        self.assertIn("small", asr.name)
        self.assertIn("cuda", asr.name)
        self.assertIn("int8_float16", asr.name)


if __name__ == "__main__":
    unittest.main()
