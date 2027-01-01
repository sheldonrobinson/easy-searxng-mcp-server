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
        values["asr_model_repo"] = ""  # empty strings are ignored too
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
            "--asr-model-repo",
            "--asr-model-dir",
            "--asr-model-type",
            "--diar-segmentation-model",
            "--diar-segmentation-repo",
            "--diar-embedding-model",
            "--diar-embedding-repo",
        ):
            self.assertIn(flag, output)

class ProfilePresetTests(unittest.TestCase):
    """Profile presets match notes/profile-model-matrix.md."""

    def test_profile_asr_and_inference_entries_match_matrix(self):
        source = Path(main.__file__).read_text(encoding="utf-8")
        for expected in (
            '"asr_model_repo": "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03"',
            '"asr_model_type": "transducer"',
            '"asr_model_repo": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8"',
            '"asr_model_type": "nemo_transducer"',
            '"asr_model_repo": "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano"',
            '"asr_model_type": "cohere_transcribe"',
            '"inference_model_repo": "jncraton/tinyteapot-ct2-int8"',
            '"inference_model_repo": "jncraton/teapotllm-ct2-int8"',
            '"inference_model_repo": "jncraton/MiniCPM5-1B-ct2-int8"',
            '"embeddings_model": "keisuke-miyako/all-MiniLM-L12-v2-ct2-int8"',
            '"embeddings_model": "keisuke-miyako/granite-embedding-278m-multilingual-ct2-int8"',
            '"embeddings_model": "keisuke-miyako/snowflake-arctic-embed-m-v2.0-ct2-float16"',
            '"embeddings_dim": 384',
            '"embeddings_dim": 768',
            '"embeddings_dim": 1024',
            '"diar_segmentation_repo": "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"',
            '"diar_segmentation_repo": "csukuangfj/sherpa-onnx-reverb-diarization-v1"',
            '"diar_segmentation_repo": "csukuangfj/sherpa-onnx-reverb-diarization-v2"',
        ):
            self.assertIn(expected, source)

    def test_model_option_env_vars_map_model_type(self):
        self.assertEqual(
            main._MODEL_OPTION_ENV_VARS["asr_model_type"],
            "SHERPA_ASR_MODEL_TYPE",
        )

if __name__ == "__main__":
    unittest.main()
