#!/usr/bin/env python3
"""Post-install script to download the NeMo Speech ASR model.

This script is run after pip install when the audio-transcription extra
is enabled. It downloads the Parakeet CTC ASR model from Hugging Face
(nvidia/parakeet-ctc-0.6b-en) into the models/ directory so that audio
transcription works offline.
"""

import os
import sys
from pathlib import Path


def main():
    # Check if nemo-toolkit is installed (indicates audio-transcription extra)
    try:
        from nemo.collections.asr.models import ASRModel  # noqa: F401
    except ImportError:
        print(
            "[post-install] nemo-toolkit not installed, skipping ASR model download."
        )
        return 0

    # Determine the models directory relative to the package location.
    # src/common/post_install_model.py -> parent is src/common, parent.parent is src
    # The models directory is at the project root: {project_root}/models/
    script_dir = Path(__file__).resolve().parent
    # src/common -> src -> project_root
    project_root = script_dir.parent.parent
    model_dir = project_root / "models" / "models--nvidia--parakeet-ctc-0.6b-en"

    # Skip if model already exists
    if model_dir.exists() and any(model_dir.iterdir()):
        print(f"[post-install] ASR model already exists at {model_dir}, skipping download.")
        return 0

    # Download using huggingface_hub
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[post-install] huggingface_hub not available, cannot download ASR model.")
        return 1

    print(f"[post-install] Downloading ASR model from Hugging Face (nvidia/parakeet-ctc-0.6b-en)...")
    print(f"[post-install] Target directory: {model_dir}")

    try:
        snapshot_download(
            repo_id="nvidia/parakeet-ctc-0.6b-en",
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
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
