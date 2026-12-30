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
            "--diar-segmentation-model",
            "--diar-segmentation-repo",
            "--diar-embedding-model",
            "--diar-embedding-repo",
        ):
            self.assertIn(flag, output)

if __name__ == "__main__":
    unittest.main()
