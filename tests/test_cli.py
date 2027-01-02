"""Tests for command-line option handling."""

import os
import sys
import unittest
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import main  # noqa: E402


class CommandLineTests(unittest.TestCase):
    def _invoke_cli(self, arguments):
        stdout = StringIO()
        with (
            patch.object(main, "_get_package_version", return_value="2030.1.2.3"),
            patch.object(sys, "argv", ["easy-searxng-mcp-server", *arguments]),
            redirect_stdout(stdout),
        ):
            with self.assertRaises(SystemExit) as raised:
                main.main()

        self.assertEqual(raised.exception.code, 0)
        return stdout.getvalue()

    def test_help_includes_package_version(self):
        for flag in ("-h", "--help"):
            with self.subTest(flag=flag):
                output = self._invoke_cli([flag])
                self.assertIn("package version: 2030.1.2.3", output)
                self.assertIn("--version", output)

    def test_version_option_prints_package_version(self):
        output = self._invoke_cli(["--version"])
        self.assertEqual(
            output.strip(),
            "easy-searxng-mcp-server 2030.1.2.3",
        )

    def test_missing_distribution_metadata_has_explicit_fallback(self):
        with patch.object(
            main,
            "package_version",
            side_effect=PackageNotFoundError,
        ):
            self.assertEqual(main._get_package_version(), "unknown")



class ModelOptionTests(unittest.TestCase):
    """CLI speech-model options map onto their environment variables."""

    def test_cli_options_override_environment(self):
        args = SimpleNamespace(
            **{name: f"cli-{name}" for name in main._MODEL_OPTION_ENV_VARS}
        )
        snapshot = dict(os.environ)
        try:
            for env_name in main._MODEL_OPTION_ENV_VARS.values():
                os.environ[env_name] = "from-env"
            main._apply_model_options(args)
            for arg_name, env_name in main._MODEL_OPTION_ENV_VARS.items():
                self.assertEqual(os.environ[env_name], f"cli-{arg_name}")
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_unset_options_preserve_environment(self):
        values = dict.fromkeys(main._MODEL_OPTION_ENV_VARS)
        args = SimpleNamespace(**values)
        snapshot = dict(os.environ)
        try:
            for env_name in main._MODEL_OPTION_ENV_VARS.values():
                os.environ[env_name] = "from-env"
            main._apply_model_options(args)
            for env_name in main._MODEL_OPTION_ENV_VARS.values():
                self.assertEqual(os.environ[env_name], "from-env")
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_help_lists_model_options(self):
        stdout = StringIO()
        with (
            patch.object(main, "_get_package_version", return_value="2030.1.2.3"),
            patch.object(sys, "argv", ["easy-searxng-mcp-server", "--help"]),
            redirect_stdout(stdout),
        ):
            with self.assertRaises(SystemExit) as raised:
                main.main()
        self.assertEqual(raised.exception.code, 0)
        output = stdout.getvalue()
        for flag in (
            "--inference-model",
            "--asr-model-dir",
            "--asr-model-type",
            "--asr-provider",
            "--asr-model",
            "--stt-transcribe-url",
            "--diarize-segmentation-model",
            "--diarize-segmentation-repo",
            "--diarize-embedding-model",
            "--diarize-embedding-repo",
        ):
            self.assertIn(flag, output)

class ProfilePresetTests(unittest.TestCase):
    """Profile presets match notes/profile-model-matrix.md."""

    def test_profile_asr_and_inference_entries_match_matrix(self):
        source = Path(main.__file__).read_text(encoding="utf-8")
        for expected in (
            '"asr_model": "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03"',
            '"asr_model_type": "transducer"',
            '"asr_model": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8"',
            '"asr_model_type": "nemo_transducer"',
            '"asr_model": "csukuangfj/sherpa-onnx-whisper-large-v3"',
            '"asr_model_type": "whisper"',
            '"inference_model": "jncraton/SmolLM2-135M-Instruct-ct2-int8"',
            '"inference_model": "jncraton/Qwen3.5-0.8B-ct2-int8"',
            '"inference_model": "jncraton/Qwen3.5-4B-ct2-int8"',
            '"embeddings_model": "keisuke-miyako/all-MiniLM-L12-v2-ct2-int8"',
            '"embeddings_model": "keisuke-miyako/granite-embedding-278m-multilingual-ct2-int8"',
            '"embeddings_model": "keisuke-miyako/snowflake-arctic-embed-m-v2.0-ct2-float16"',
            '"embeddings_dim": 384',
            '"embeddings_dim": 768',
            '"embeddings_dim": 1024',
            '"diarize_segmentation_repo": "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"',
            '"diarize_segmentation_repo": "csukuangfj/sherpa-onnx-reverb-diarization-v1"',
            '"diarize_segmentation_repo": "csukuangfj/sherpa-onnx-reverb-diarization-v2"',
            '"inference_provider": "openai"',
            '"inference_model": "gpt-6-luna"',
            '"embeddings_model": "jina-embeddings-v5.1-omni-nano"',
            '"embeddings_url": "https://api.jina.ai/v1/embeddings"',
            '"asr_provider": "openai"',
        ):
            self.assertIn(expected, source)

    def test_inference_model_flag_parsed_and_exported(self):
        snapshot = dict(os.environ)
        try:
            os.environ.clear()
            with (
                patch.object(
                    sys,
                    "argv",
                    ["easy-searxng-mcp-server", "--inference-model", "org/model-ct2-int8"],
                ),
                patch.object(
                    main.SearXAdapter, "configure_searx_adapter"
                ),
                patch.object(main, "KonnekSearchPort"),
                patch.object(main, "KonnekMCPServer"),
                patch.object(
                    main.asyncio,
                    "run",
                    side_effect=lambda coroutine: coroutine.close(),
                ),
            ):
                main.main()
            self.assertEqual(os.environ.get("INFERENCE_MODEL"), "org/model-ct2-int8")
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_cloud_profile_parsed_and_exported(self):
        snapshot = dict(os.environ)
        try:
            os.environ.clear()
            os.environ["JINA_API_KEY"] = "jina_test"
            with (
                patch.object(
                    sys,
                    "argv",
                    ["easy-searxng-mcp-server", "--profile", "cloud"],
                ),
                patch.object(
                    main.SearXAdapter, "configure_searx_adapter"
                ),
                patch.object(main, "KonnekSearchPort"),
                patch.object(main, "KonnekMCPServer"),
                patch.object(
                    main.asyncio,
                    "run",
                    side_effect=lambda coroutine: coroutine.close(),
                ),
            ):
                main.main()
            self.assertEqual(os.environ.get("INFERENCE_PROVIDER"), "openai")
            self.assertEqual(os.environ.get("INFERENCE_MODEL"), "gpt-6-luna")
            self.assertEqual(os.environ.get("ASR_PROVIDER"), "openai")
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def _run_main_with_env(self, argv, environment):
        snapshot = dict(os.environ)
        try:
            os.environ.clear()
            os.environ.update(environment)
            with (
                patch.object(sys, "argv", ["easy-searxng-mcp-server", *argv]),
                patch.object(
                    main.SearXAdapter, "configure_searx_adapter"
                ),
                patch.object(main, "KonnekSearchPort"),
                patch.object(main, "KonnekMCPServer"),
                patch.object(
                    main.asyncio,
                    "run",
                    side_effect=lambda coroutine: coroutine.close(),
                ),
            ):
                main.main()
            return {
                key: os.environ.get(key)
                for key in (
                    "ASR_PROVIDER",
                    "ASR_MODEL",
                    "SHERPA_ASR_MODEL_TYPE",
                    "INFERENCE_PROVIDER",
                    "INFERENCE_MODEL",
                )
            }
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_asr_provider_ultra_forces_whisper_preset(self):
        exported = self._run_main_with_env(["--asr-provider", "ultra"], {})
        self.assertEqual(
            exported["ASR_MODEL"],
            "csukuangfj/sherpa-onnx-whisper-large-v3",
        )
        self.assertEqual(exported["SHERPA_ASR_MODEL_TYPE"], "whisper")
        self.assertEqual(exported["ASR_PROVIDER"], "ultra")

    def test_asr_provider_local_is_alias_for_pro_preset(self):
        exported = self._run_main_with_env(["--asr-provider", "local"], {})
        self.assertEqual(
            exported["ASR_MODEL"],
            "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8",
        )
        self.assertEqual(exported["SHERPA_ASR_MODEL_TYPE"], "nemo_transducer")

    def test_asr_model_overrides_local_preset_repo(self):
        exported = self._run_main_with_env(
            ["--asr-provider", "pro", "--asr-model", "org/custom-ct2"], {}
        )
        self.assertEqual(exported["ASR_MODEL"], "org/custom-ct2")
        # Type stays the preset type when not overridden.
        self.assertEqual(exported["SHERPA_ASR_MODEL_TYPE"], "nemo_transducer")

    def test_stale_sherpa_asr_model_repo_env_is_ignored(self):
        exported = self._run_main_with_env(
            ["--asr-provider", "pro"],
            {"SHERPA_ASR_MODEL_REPO": "org/stale-repo-ct2"},
        )
        self.assertEqual(
            exported["ASR_MODEL"],
            "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8",
        )

    def test_asr_provider_env_pins_local_preset(self):
        exported = self._run_main_with_env([], {"ASR_PROVIDER": "ultra"})
        self.assertEqual(
            exported["ASR_MODEL"],
            "csukuangfj/sherpa-onnx-whisper-large-v3",
        )
        self.assertEqual(exported["SHERPA_ASR_MODEL_TYPE"], "whisper")

    def test_asr_provider_unset_keeps_lite_profile_default(self):
        exported = self._run_main_with_env([], {})
        self.assertEqual(
            exported["ASR_MODEL"],
            "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03",
        )

    def test_custom_embeddings_url_without_jina_key_fails_fast(self):
        # Per the embeddings key matrix an explicitly configured
        # full-URL endpoint requires JINA_API_KEY; the OpenAI key is
        # never sent to it - so this exits with a configuration error
        # instead of starting to serve.
        snapshot = dict(os.environ)
        try:
            os.environ.clear()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "easy-searxng-mcp-server",
                        "--embeddings-url",
                        "https://api.jina.ai/v1/embeddings",
                        "--inference-provider",
                        "local",
                    ],
                ),
                self.assertRaises(SystemExit) as raised,
            ):
                main.main()
            self.assertEqual(raised.exception.code, 2)
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_deprecated_diar_flags_still_export_diarize_env_vars(self):
        # --diar-* was renamed to --diarize-*; the old flags keep working
        # (same options, same SHERPA_ASR_DIARIZE_* env vars) with a
        # one-time stderr migration warning.
        snapshot = dict(os.environ)
        buf = StringIO()
        try:
            os.environ.clear()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "easy-searxng-mcp-server",
                        "--diar-segmentation-repo",
                        "org/seg",
                        "--diar-embedding-repo",
                        "org/emb",
                        "--inference-provider",
                        "local",
                    ],
                ),
                patch.object(main.SearXAdapter, "configure_searx_adapter"),
                patch.object(main, "KonnekSearchPort"),
                patch.object(main, "KonnekMCPServer"),
                patch.object(
                    main.asyncio,
                    "run",
                    side_effect=lambda coroutine: coroutine.close(),
                ),
                patch.object(sys, "stderr", buf),
            ):
                main.main()
            self.assertEqual(
                os.environ.get("SHERPA_ASR_DIARIZE_SEGMENTATION_REPO"), "org/seg"
            )
            self.assertEqual(
                os.environ.get("SHERPA_ASR_DIARIZE_EMBEDDING_REPO"), "org/emb"
            )
            self.assertIn("--diarize-*", buf.getvalue())
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_diarize_flags_accept_new_names(self):
        snapshot = dict(os.environ)
        try:
            os.environ.clear()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "easy-searxng-mcp-server",
                        "--diarize-segmentation-repo",
                        "org/seg",
                        "--diarize-embedding-repo",
                        "org/emb",
                        "--inference-provider",
                        "local",
                    ],
                ),
                patch.object(main.SearXAdapter, "configure_searx_adapter"),
                patch.object(main, "KonnekSearchPort"),
                patch.object(main, "KonnekMCPServer"),
                patch.object(
                    main.asyncio,
                    "run",
                    side_effect=lambda coroutine: coroutine.close(),
                ),
            ):
                main.main()
            self.assertEqual(
                os.environ.get("SHERPA_ASR_DIARIZE_SEGMENTATION_REPO"), "org/seg"
            )
            self.assertEqual(
                os.environ.get("SHERPA_ASR_DIARIZE_EMBEDDING_REPO"), "org/emb"
            )
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_cloud_profile_with_cli_local_asr(self):
        exported = self._run_main_with_env(
            ["--profile", "cloud", "--asr-provider", "lite"], {"JINA_API_KEY": "jina_test"}
        )
        self.assertEqual(
            exported["ASR_MODEL"],
            "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03",
        )
        # Cloud profile's other settings are unaffected.
        self.assertEqual(exported["INFERENCE_PROVIDER"], "openai")

    def test_model_option_env_vars_map_model_type(self):
        self.assertEqual(
            main._MODEL_OPTION_ENV_VARS["asr_model_type"],
            "SHERPA_ASR_MODEL_TYPE",
        )

    def test_inference_model_maps_to_inference_model_env(self):
        self.assertEqual(
            main._MODEL_OPTION_ENV_VARS["inference_model"],
            "INFERENCE_MODEL",
        )

    def test_legacy_inference_model_env_vars_are_gone(self):
        self.assertNotIn("inference_model_repo", main._MODEL_OPTION_ENV_VARS)
        self.assertNotIn("openai_inference_model", main._MODEL_OPTION_ENV_VARS)

    def test_cloud_stt_options_map_to_their_env(self):
        self.assertEqual(
            main._MODEL_OPTION_ENV_VARS["asr_provider"],
            "ASR_PROVIDER",
        )
        self.assertEqual(
            main._MODEL_OPTION_ENV_VARS["asr_model"],
            "ASR_MODEL",
        )
        self.assertEqual(
            main._MODEL_OPTION_ENV_VARS["stt_transcribe_url"],
            "STT_TRANSCRIBE_URL",
        )

if __name__ == "__main__":
    unittest.main()
