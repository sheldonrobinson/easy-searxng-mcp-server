#!/usr/bin/env python3
"""Post-install script to download the sherpa-onnx ASR models.

This script is run after pip install when the audio-transcription extra
is enabled. It downloads the ASR model for the PROFILE in effect
(``PROFILE`` env var, defaulting to ``lite`` — see
notes/profile-model-matrix.md):

- lite:  csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03
         (X-ASR zh-en, int8, ~176MB), and
- pro:   csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8
         (NeMo Parakeet TDT Ultra, int8, ~672MB), and
- ultra: csukuangfj/sherpa-onnx-whisper-large-v3
         (Whisper large-v3, int8, ~1.8GB).

It also downloads the speaker diarization models
(csukuangfj/sherpa-onnx-pyannote-segmentation-3-0 + the
3D-Speaker CAM++ embedding from welcomyou/campplus-3dspeaker-200k-onnx,
~34MB combined) used when transcription is launched with diarization
enabled (SHERPA_ASR_DIARIZE=1, or diarize=True when valid models are
present). The embedding model is a raw ONNX export; the metadata
records sherpa-onnx requires are appended after the download.

Everything comes from Hugging Face into the models/ directory so that
audio transcription works offline.
"""

import os
import sys
from pathlib import Path

try:
    from common.onnx_metadata import ensure_sherpa_embedding_metadata
except ImportError:  # run as a plain script (setup.py post-install)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from common.onnx_metadata import ensure_sherpa_embedding_metadata

DEFAULT_PROFILE = "lite"


def _cloud_profile_requested() -> bool:
    return (os.getenv("PROFILE") or "").strip().lower() == "cloud"

# ASR model per profile (see notes/profile-model-matrix.md).
# ``cache_dir`` matches _SherpaOnnxASR._bundled_dir_for_repo().
ASR_MODELS = {
    "lite": {
        "repo": "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03",
        "files": (
            "encoder-epoch-99-avg-1.int8.onnx",
            "decoder-epoch-99-avg-1.onnx",
            "joiner-epoch-99-avg-1.int8.onnx",
            "tokens.txt",
        ),
        "approx": "~176MB",
    },
    "pro": {
        "repo": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8",
        "files": (
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
        ),
        "approx": "~672MB",
    },
    "ultra": {
        "repo": "csukuangfj/sherpa-onnx-whisper-large-v3",
        "files": (
            "large-v3-encoder.int8.onnx",
            "large-v3-decoder.int8.onnx",
            "large-v3-tokens.txt",
        ),
        "approx": "~1.8GB",
    },
}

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


def _asr_cache_dir(repo_id):
    return "models--" + (repo_id or "").strip().replace("/", "--")


def ensure_asr_model(project_root, snapshot_download):
    """Download the ASR model for the active profile when missing.

    Returns a process exit code.
    """
    if _cloud_profile_requested():
        print(
            "[post-install] cloud profile uses cloud STT "
            "(ASR_PROVIDER=openai by default); skipping local ASR model download."
        )
        return 0
    profile = (os.getenv("PROFILE") or DEFAULT_PROFILE).strip().lower()
    spec = ASR_MODELS.get(profile)
    if spec is None:
        print(
            f"[post-install] Unknown PROFILE={profile!r}; "
            f"expected one of {', '.join(sorted(ASR_MODELS))}. Using {DEFAULT_PROFILE!r}."
        )
        profile = DEFAULT_PROFILE
        spec = ASR_MODELS[profile]

    repo_id = spec["repo"]
    model_files = spec["files"]
    model_dir = project_root / "models" / _asr_cache_dir(repo_id)

    # Skip if the model is already complete
    expected = [model_dir / name for name in model_files]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        print(f"[post-install] ASR model already exists at {model_dir}, skipping download.")
        return 0

    print(f"[post-install] Downloading {profile} ASR model from Hugging Face ({repo_id})...")
    print(f"[post-install] Target directory: {model_dir} ({spec['approx']})")

    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(model_dir),
            allow_patterns=list(model_files),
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
    if _cloud_profile_requested():
        print(
            "[post-install] cloud profile does not use local speaker "
            "diarization; skipping diarization model download."
        )
        return 0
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
    # The cloud profile uses remote inference/embeddings/STT; there is no
    # local model to download. Check first so cloud installs without
    # sherpa-onnx do not see a misleading "not installed" notice.
    if _cloud_profile_requested():
        print(
            "[post-install] cloud profile: no local models to download "
            "(OpenAI inference + Jina embeddings + cloud STT)."
        )
        return 0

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
