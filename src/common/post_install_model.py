#!/usr/bin/env python3
"""Post-install script to download the sherpa-onnx ASR models.

This script is run after pip install when the audio-transcription extra
is enabled. It downloads:

- the int8 ONNX export of NVIDIA Parakeet TDT 0.6b
  (csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8, ~670MB) used
  for audio transcription, and
- the speaker diarization models
  (csukuangfj/sherpa-onnx-pyannote-segmentation-3-0 + the
  3D-Speaker CAM++ embedding from welcomyou/campplus-3dspeaker-200k-onnx,
  ~34MB combined) used when transcription is launched with
  SHERPA_ASR_DIARIZE=1. The embedding model is a raw ONNX export;
  the metadata records sherpa-onnx requires are appended after
  the download.

Both come from Hugging Face into the models/ directory so that audio
transcription works offline. The previous NeMo backend downloaded a
~2.4GB model and required the torch stack at runtime.
"""

import sys
from pathlib import Path

try:
    from common.onnx_metadata import ensure_sherpa_embedding_metadata
except ImportError:  # run as a plain script (setup.py post-install)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from common.onnx_metadata import ensure_sherpa_embedding_metadata

MODEL_REPO = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8"
MODEL_FILES = (
    "encoder.int8.onnx",
    "encoder.int8.weights",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)

# (repo_id, filename, cache dir name, needs sherpa-onnx metadata patch)
DIAR_MODELS = (
    (
        "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        "model.onnx",
        "models--csukuangfj--sherpa-onnx-pyannote-segmentation-3-0",
        False,
    ),
    (
        "welcomyou/campplus-3dspeaker-200k-onnx",
        "campplus_cn_en_common_200k.onnx",
        "models--welcomyou--campplus-3dspeaker-200k-onnx",
        True,
    ),
)


def ensure_asr_model(project_root, snapshot_download):
    """Download the ~670MB Parakeet ASR model when missing.

    Returns a process exit code.
    """
    model_dir = project_root / "models" / (
        "models--csukuangfj--sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8"
    )

    # Skip if the model is already complete
    expected = [model_dir / name for name in MODEL_FILES]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        print(f"[post-install] ASR model already exists at {model_dir}, skipping download.")
        return 0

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


def ensure_diar_models(project_root, snapshot_download):
    """Download the speaker diarization models (~34MB) when missing.

    They are only required when transcription runs with diarization
    enabled (SHERPA_ASR_DIARIZE=1); failures are non-fatal because the
    transcriber downloads them on demand at runtime.

    Returns a process exit code.
    """
    status = 0
    for repo_id, filename, dir_name, needs_sherpa_metadata in DIAR_MODELS:
        target = project_root / "models" / dir_name
        expected = target / filename
        if expected.exists() and expected.stat().st_size > 0:
            print(f"[post-install] Diarization model already exists at {expected}, skipping.")
        else:
            print(f"[post-install] Downloading diarization model ({repo_id}) into {target} ...")
            try:
                target.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(target),
                    allow_patterns=[filename],
                )
                print(f"[post-install] Diarization model downloaded to {expected}")
            except Exception as exc:  # pylint: disable=broad-except
                print(f"[post-install] Failed to download diarization model: {exc}", file=sys.stderr)
                print(
                    "[post-install] Diarization will attempt to download the model at runtime.",
                    file=sys.stderr,
                )
                status = 1
        if needs_sherpa_metadata:
            # Raw torch.onnx.export models (the default CAMPPlus
            # embedding) are rejected by sherpa-onnx until the
            # metadata records it reads are present. Idempotent;
            # no-op when the file already carries metadata.
            if ensure_sherpa_embedding_metadata(str(expected)):
                print(f"[post-install] Appended sherpa-onnx metadata to {expected}.")
    return status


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

    # Download using huggingface_hub
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[post-install] huggingface_hub not available, cannot download ASR model.")
        return 1

    asr_status = ensure_asr_model(project_root, snapshot_download)
    diar_status = ensure_diar_models(project_root, snapshot_download)
    return max(asr_status, diar_status)


if __name__ == "__main__":
    sys.exit(main())
