"""Cloud speech-to-text providers (OpenAI / ElevenLabs / Rewind / OpenRouter).

Selected with ``ASR_PROVIDER`` (default ``local``: the sherpa-onnx backend in
``llm_search.adapter``). Requests use the ``requests`` package for multipart
uploads; the OpenRouter provider is a JSON + base64 API.

``STT_TRANSCRIBE_URL`` overrides the endpoint for the active provider. Set
to the provider's own name (``openai`` / ``elevenlabs`` / ``rewind`` /
``openrouter``) it selects that provider's default endpoint for that
provider (mirroring the ``EMBEDDINGS_URL=openai`` alias); set to a
*different* provider's name it is a configuration error, so a key never
travels to the wrong endpoint.

Providers and defaults:

- ``openai``: multipart POST ``{OPENAI_BASE_URL}/audio/transcriptions``
  (default ``https://api.openai.com/v1/audio/transcriptions``; override with
  ``STT_TRANSCRIBE_URL``), bearer ``OPENAI_API_KEY``; model ``gpt-transcribe``
  (``ASR_MODEL``).
- ``elevenlabs``: multipart POST
  ``https://api.elevenlabs.io/v1/speech-to-text`` with header
  ``xi-api-key: ELEVENLABS_API_KEY``; model ``scribe_v2`` (``ASR_MODEL``).
- ``rewind``: multipart POST ``https://api.rewind.ai/v1/stt/`` with bearer
  ``REWIND_API_KEY``; no model (keep ``ASR_MODEL`` blank); ``language=auto``
  unless ``language`` is passed.
- ``openrouter``: JSON POST
  ``https://openrouter.ai/api/v1/audio/transcriptions`` with bearer
  ``OPENROUTER_API_KEY``; model ``fish-audio/transcribe-2-pro:free``
  (``ASR_MODEL``).

Local backends: ``local``, ``lite``, ``pro``, ``ultra`` select the
sherpa-onnx backend (handled in ``llm_search.adapter``). ``local`` is an
alias for the ``pro`` ASR model; ``lite``/``pro``/``ultra`` use that
profile's local ASR preset (repo + model type). For any local backend,
``ASR_MODEL`` (or ``--asr-model``) is interpreted as a Hugging Face repo
slug and pins the repo. Local backends need no API keys.
Unset ``ASR_PROVIDER`` keeps the classic resolution (profile /
``SHERPA_ASR_MODEL_TYPE`` environment, lite by default).

Key isolation (do not leak API keys):

- ``openai``: when ``STT_TRANSCRIBE_URL`` is set to a custom endpoint,
  ``STT_API_KEY`` is required and sent to that endpoint - the OpenAI
  key is never sent to a custom endpoint; when ``STT_TRANSCRIBE_URL``
  is not set (or set to the ``openai`` sentinel for the default
  endpoint), ``STT_API_KEY`` is used if set (a separate token for
  transcription), else ``OPENAI_API_KEY``.
- ``elevenlabs`` / ``rewind`` / ``openrouter``: ``STT_API_KEY`` if set,
  else the provider's own key (``ELEVENLABS_API_KEY`` / ``REWIND_API_KEY``
  / ``OPENROUTER_API_KEY``).
- Local backends (``local`` / ``lite`` / ``pro`` / ``ultra``) need no
  API key. ``STT_API_KEY`` is only ever sent to the configured STT
  endpoint - never to the OpenAI chat endpoint.

Speaker diarization is not supported by the cloud providers; use the local
sherpa-onnx backend (``SHERPA_ASR_DIARIZE=1``) for speaker labels.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from typing import Optional

import requests

from common.inference import resolve_openai_base_url

ASR_PROVIDERS = ("openai", "elevenlabs", "rewind", "openrouter")
LOCAL = "local"
LOCAL_PROVIDERS = (LOCAL, "lite", "pro", "ultra")

_DEFAULT_URL = {
    "elevenlabs": "https://api.elevenlabs.io/v1/speech-to-text",
    "rewind": "https://api.rewind.ai/v1/stt/",
    "openrouter": "https://openrouter.ai/api/v1/audio/transcriptions",
}
_DEFAULT_MODEL = {
    "openai": "gpt-transcribe",
    "elevenlabs": "scribe_v2",
    "rewind": "",
    "openrouter": "fish-audio/transcribe-2-pro:free",
}
_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "elevenlabs": "ELEVENLABS_API_KEY",
    "rewind": "REWIND_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
_DEFAULT_TIMEOUT = 180.0

# Deterministic mimetype map for common media extensions (mimetypes is
# platform-dependent: Windows registry may report .mp3 as audio/mp3).
_MIMETYPES = {
    ".mp3": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
}


def _mimetype_for(filename: str) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in _MIMETYPES:
        return _MIMETYPES[ext]
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def asr_provider() -> str:
    """Resolve ``ASR_PROVIDER``; raises a clear error for unknown values.

    ``local`` (the default, including unset) means: no cloud provider is
    selected; the caller is expected to use the sherpa-onnx backend.
    ``lite`` / ``pro`` / ``ultra`` are local backends pinned to that
    profile's ASR preset; ``local`` is an alias for the ``pro`` preset.
    """
    provider = (os.getenv("ASR_PROVIDER") or LOCAL).strip().lower()
    if not provider:
        return LOCAL
    if provider not in LOCAL_PROVIDERS + ASR_PROVIDERS:
        raise RuntimeError(
            f"Unknown ASR_PROVIDER={provider!r}. Expected one of: "
            f"{', '.join(LOCAL_PROVIDERS + ASR_PROVIDERS)}."
        )
    return provider


def is_local_provider(provider: str) -> bool:
    """True for the sherpa-onnx backends (``local`` / ``lite`` / ``pro`` / ``ultra``)."""
    return (provider or "").strip().lower() in LOCAL_PROVIDERS


def stt_url(provider: str) -> str:
    """Endpoint for ``provider``: explicit ``STT_TRANSCRIBE_URL`` wins.

    ``STT_TRANSCRIBE_URL`` set to a provider's name (``openai``,
    ``elevenlabs``, ``rewind`` or ``openrouter``) is a sentinel for that
    provider's default endpoint, mirroring the ``EMBEDDINGS_URL=openai``
    alias; set to the name of a *different* provider it is a
    configuration error (a key must never travel to the wrong endpoint).
    """
    if is_local_provider(provider):
        raise RuntimeError(
            f"stt_url() is not defined for local ASR_PROVIDER={provider!r}; "
            "local backends run sherpa-onnx and never upload audio."
        )
    override = (os.getenv("STT_TRANSCRIBE_URL") or "").strip()
    if override:
        low = override.lower()
        if low in ("openai", "elevenlabs", "rewind", "openrouter"):
            if low == provider:
                if provider == "openai":
                    return f"{resolve_openai_base_url()}/audio/transcriptions"
                return _DEFAULT_URL[provider]
            raise RuntimeError(
                f"STT_TRANSCRIBE_URL={override!r} selects the {low} "
                f"endpoint but ASR_PROVIDER={provider!r}. Set "
                f"ASR_PROVIDER={low}, or set STT_TRANSCRIBE_URL to an "
                f"endpoint compatible with the {provider} API."
            )
        return override
    if provider == "openai":
        return f"{resolve_openai_base_url()}/audio/transcriptions"
    return _DEFAULT_URL[provider]


def stt_api_key(provider: str) -> str:
    """Credential for a cloud ``provider``. Never leaks keys across services.

    - ``openai``: when ``STT_TRANSCRIBE_URL`` is set to a custom endpoint,
      ``STT_API_KEY`` is required and sent to that endpoint - the OpenAI
      key is never sent to a custom endpoint; when ``STT_TRANSCRIBE_URL``
      is not set (or set to the ``openai`` sentinel for the default
      endpoint), ``STT_API_KEY`` is used if set (a separate token for
      transcription), else ``OPENAI_API_KEY``.
    - ``elevenlabs`` / ``rewind`` / ``openrouter``: ``STT_API_KEY`` if set,
      else the provider's own key.
    - Local backends need no key (callers must not call this for them).
    """
    override = (os.getenv("STT_API_KEY") or "").strip()
    transcript_url = (os.getenv("STT_TRANSCRIBE_URL") or "").strip()
    if provider == "openai":
        # 'openai' is the sentinel for the default endpoint (a separate
        # token via STT_API_KEY when set, else the OpenAI key); any
        # other provider name is a cross-endpoint misconfiguration;
        # anything else is a custom endpoint requiring STT_API_KEY.
        low = transcript_url.lower()
        if low in ("openai", "elevenlabs", "rewind", "openrouter") and low != "openai":
            raise RuntimeError(
                f"STT_TRANSCRIBE_URL={transcript_url!r} selects the {low} "
                f"endpoint but ASR_PROVIDER='openai'. Set "
                f"ASR_PROVIDER={low}, or set STT_TRANSCRIBE_URL to an "
                "endpoint compatible with the OpenAI transcription API."
            )
        if transcript_url and low != "openai":
            if override:
                return override
            raise RuntimeError(
                "ASR_PROVIDER='openai' with a custom STT_TRANSCRIBE_URL "
                "requires STT_API_KEY. Set it, or unset STT_TRANSCRIBE_URL "
                "to use OPENAI_API_KEY against the default OpenAI endpoint. "
                "The OpenAI key is never sent to a custom endpoint."
            )
        # Default endpoint: a separate token (STT_API_KEY) is used when
        # set, else the OpenAI key.
        if override:
            return override
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError(
                "ASR_PROVIDER='openai' requires OPENAI_API_KEY (or "
                "STT_API_KEY). Set it, or use ASR_PROVIDER=local for "
                "offline transcription."
            )
        return key
    if override:
        return override
    env_name = _KEY_ENV[provider]
    key = (os.getenv(env_name) or "").strip()
    if not key:
        raise RuntimeError(
            f"ASR_PROVIDER={provider!r} requires {env_name} (or STT_API_KEY). "
            "Set it, or use ASR_PROVIDER=local for offline transcription."
        )
    return key


def stt_model(provider: str) -> str:
    """Model id for ``provider``: ``ASR_MODEL`` wins; blank keeps default."""
    return (os.getenv("ASR_MODEL") or "").strip() or _DEFAULT_MODEL[provider]


_TEXT_KEYS = ("text", "transcript", "transcription", "result", "output", "results")


def _find_text(node) -> Optional[str]:
    if isinstance(node, str):
        text = node.strip()
        return text or None
    if isinstance(node, list):
        for item in node:
            found = _find_text(item)
            if found:
                return found
        return None
    if isinstance(node, dict):
        for key in _TEXT_KEYS:
            value = node.get(key)
            if value is None:
                continue
            found = _find_text(value)
            if found:
                return found
    return None


def _transcript_from_payload(payload, provider: str) -> str:
    found = _find_text(payload)
    if found:
        return found
    snippet = json.dumps(payload, ensure_ascii=False, default=str)[:500]
    raise RuntimeError(
        f"[{provider}] Could not find transcript text in the STT response: {snippet}"
    )


def _raise_for_response(response, provider: str) -> None:
    if response.status_code < 400:
        return
    try:
        body = response.text[:500]
    except Exception:  # pylint: disable=broad-except
        body = "<unreadable response body>"
    raise RuntimeError(
        f"[{provider}] STT request failed ({response.status_code}): {body}"
    )


def transcribe_audio_bytes(
    data: bytes,
    *,
    filename: str = "audio.wav",
    language: Optional[str] = None,
    timeout: float = _DEFAULT_TIMEOUT,
) -> str:
    """Upload ``data`` to the configured provider; return the transcript.

    Raises :class:`RuntimeError` with an actionable message when the
    provider is unknown, no key is configured, or the request fails.
    """
    provider = asr_provider()
    if is_local_provider(provider):
        raise RuntimeError(
            f"transcribe_audio_bytes() requires a cloud ASR_PROVIDER "
            f"({', '.join(ASR_PROVIDERS)}); got ASR_PROVIDER={provider!r}. "
            "Use the sherpa-onnx backend for local transcription."
        )

    url = stt_url(provider)
    key = stt_api_key(provider)
    model = stt_model(provider)
    mimetype = _mimetype_for(filename)

    if provider == "openrouter":
        fmt = os.path.splitext(filename)[1].lstrip(".").lower() or "wav"
        body = {
            "model": model or _DEFAULT_MODEL["openrouter"],
            "input_audio": {
                "data": base64.b64encode(data).decode("ascii"),
                "format": fmt,
            },
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        response = requests.post(url, headers=headers, json=body, timeout=timeout)
    else:
        files = {"file": (filename, bytes(data), mimetype)}
        if provider == "openai":
            form = {}
            if model:
                form["model"] = model
            if language:
                form["language"] = language
            headers = {"Authorization": f"Bearer {key}"}
        elif provider == "elevenlabs":
            form = {"model_id": model or _DEFAULT_MODEL["elevenlabs"]}
            if language:
                form["language_code"] = language
            headers = {"xi-api-key": key}
        else:  # rewind
            form = {"language": language or "auto"}
            headers = {"Authorization": f"Bearer {key}"}
        response = requests.post(url, headers=headers, files=files, data=form, timeout=timeout)

    _raise_for_response(response, provider)
    try:
        payload = response.json()
    except ValueError:
        return _transcript_from_payload(response.text, provider)
    return _transcript_from_payload(payload, provider)
