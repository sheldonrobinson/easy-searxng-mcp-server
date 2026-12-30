#!/usr/bin/env python3
"""Post-install script to download the sherpa-onnx ASR model.

This script is run after pip install when the audio-transcription extra
is enabled. It downloads the int8 ONNX export of NVIDIA Parakeet TDT 0.6b
(csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8, ~670MB) from
Hugging Face into the models/ directory so that audio transcription works
offline. The previous NeMo backend downloaded a ~2.4GB model and required
the torch stack at runtime.
"""

import os
import sys
from pathlib import Path

MODEL_REPO = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8"
MODEL_FILES = (
    "encoder.int8.onnx",
    "encoder.int8.weights",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)


def main():
    # Check if sherpa-onnx is installed (indicates audio-transcription extra)
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        print(
            "[post-install] sherpa-onnx not installed, skipping ASR model download."
        )
        return 0

    # Determine the models directory relative to the package location.
    # src/common/post_install_model.py -> parent is src/common, parent.parent is src
    # The models directory is at the project root: {project_root}/models/
    script_dir = Path(__file__).resolve().parent
    # src/common -> src -> project_root
    project_root = script_dir.parent.parent
    model_dir = project_root / "models" / (
        "models--csukuangfj--sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8"
    )

    # Skip if the model is already complete
    expected = [model_dir / name for name in MODEL_FILES]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        print(f"[post-install] ASR model already exists at {model_dir}, skipping download.")
        return 0

    # Download using huggingface_hub
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[post-install] huggingface_hub not available, cannot download ASR model.")
        return 1

    print(f"[post-install] Downloading ASR model from Hugging Face ({MODEL_REPO})...")
    print(f"[post-install] Target directory: {model_dir} (~670MB)")

    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=MODEL_REPO,
            local_dir=str(model_dir),
            allow_patterns=list(MODEL_FILES),
        )
        print(f"[post-install] ASR model downloaded successfully to {model_dir}")
        return 0
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[post-install] Failed to download ASR model: {exc}", file=sys.stderr)
        print(
            "[post-install] Audio transcription will attempt to download the model at runtime.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
