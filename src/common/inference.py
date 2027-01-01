"""Unified inference provider for LLM-assisted SearXNG features.

Selection logic (``INFERENCE_PROVIDER`` env var / ``--inference-provider``):

- ``auto`` (default): when ``OPENAI_API_KEY`` is set and the configured
  OpenAI model is usable, inference runs on OpenAI Chat Completions
  (default model ``gpt-6-luna``). Otherwise the local CTranslate2 model
  (TeapotLLM) is used, with a stderr note explaining the fallback.
- ``openai``: force OpenAI. The key is still probed once and a stderr
  warning is logged when the probe fails, but the OpenAI provider is
  returned anyway so configuration errors surface loudly at call time
  instead of being silently masked by a local fallback.
- ``local``: force the local CTranslate2 model (TeapotLLM).

Environment variables:

- ``OPENAI_API_KEY``: Bearer token. When set and usable, LLM-assisted
  capabilities (crawl, map, research, highlights, legal) use OpenAI.
- ``OPENAI_INFERENCE_MODEL``: OpenAI model name (default ``gpt-6-luna``).
- ``OPENAI_BASE_URL``: OpenAI API base URL (default
  ``https://api.openai.com/v1``); useful for OpenAI-compatible gateways.
  Shared with the embeddings path: ``EMBEDDINGS_URL=openai`` resolves to
  ``{OPENAI_BASE_URL}/embeddings`` and both paths use ``OPENAI_API_KEY``.
  The first path segment after the host is not added automatically; if a
  gateway serves the API under ``/v1`` you must include it
  (e.g. ``https://gateway.example.com/v1``).
- ``OPENAI_USER_AGENT``: ``User-Agent`` header for OpenAI API calls
  (default: a current Chrome UA string). Some gateways sit behind a
  bot-filtering WAF that bans the default ``Python-urllib`` UA
  (Cloudflare error 1010); set this to override.
- ``INFERENCE_PROVIDER``: ``auto`` | ``openai`` | ``local``.

"Usable" means the one-time probe succeeds: a minimal chat
completion (``max_completion_tokens=1``) returns without error. This
validates authentication, model existence *and* tier/plan access in one
call, and it works on gateways that do not implement ``GET
/models/{model}`` (many OpenAI-compatible gateways 404 that route).
The probe runs once per process (cached) at first use and consumes a
single completion token. Any failure - authentication, model not
found / not accessible on the current plan, network error, or timeout -
resolves ``auto`` to the local provider.

No new dependencies: the OpenAI calls use the standard library
(``urllib``) so the local CTranslate2 path stays optional. The
:meth:`OpenAIInference.generate` signature mirrors
:meth:`common.teapot_llm.TeapotLLM.generate` so call sites can treat
both backends interchangeably.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from typing import Any, Optional

from common.teapot_llm import get_teapot_llm

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_TIMEOUT = 60.0

# Some OpenAI-compatible gateways sit behind a bot-filtering WAF that
# bans the default Python-urllib User-Agent (Cloudflare error 1010:
# "browser_signature_banned"). Send a current Chrome UA by default;
# override with OPENAI_USER_AGENT if a gateway requires something else.
DEFAULT_OPENAI_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def resolve_openai_user_agent() -> str:
    return _env("OPENAI_USER_AGENT", DEFAULT_OPENAI_USER_AGENT)


def _env(primary: str, default: str = "") -> str:
    """Resolve ``primary`` env var, falling back to ``default``.

    Empty strings are treated as unset.
    """
    return (os.getenv(primary) or "").strip() or default


def resolve_openai_base_url() -> str:
    """Return the normalized ``OPENAI_BASE_URL``.

    Single source of truth for the base URL shared by the OpenAI
    inference provider and the ``EMBEDDINGS_URL=openai`` alias (which
    resolves to ``{base}/embeddings``). Whitespace and trailing slashes
    are stripped; an empty value falls back to the OpenAI default.
    """
    return _env("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).rstrip("/") or DEFAULT_OPENAI_BASE_URL


def _urlopen(req, timeout):
    """Indirection so tests can stub the HTTP layer."""
    return urllib.request.urlopen(req, timeout=timeout)


def _read_http_error(exc: urllib.error.HTTPError) -> str:
    body: Any = b""
    try:
        body = exc.read()
    except Exception:  # pylint: disable=broad-except
        return ""
    finally:
        try:
            exc.close()
        except Exception:  # pylint: disable=broad-except
            pass
    if isinstance(body, bytes):
        return body.decode("utf-8", "ignore")
    return str(body)


def _error_message(detail: str) -> str:
    """Extract ``error.message`` from an OpenAI error body, if present."""
    try:
        parsed = json.loads(detail)
    except Exception:  # pylint: disable=broad-except
        return detail.strip()
    err = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"]).strip()
    return detail.strip()


class OpenAIInference:
    """OpenAI Chat Completions backed inference provider.

    Provides the same :meth:`generate` contract as
    :class:`common.teapot_llm.TeapotLLM` so LLM-assisted features work
    unchanged regardless of the active backend.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_OPENAI_TIMEOUT,
    ):
        self.api_key = (
            (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")) or ""
        ).strip()
        self.model = (
            (model or _env("OPENAI_INFERENCE_MODEL", DEFAULT_OPENAI_MODEL)).strip()
            or DEFAULT_OPENAI_MODEL
        )
        self.base_url = (
            (base_url or "").strip().rstrip("/") or resolve_openai_base_url()
        )
        self.timeout = timeout
        self.last_probe_error = ""
        self._usable: Optional[bool] = None

    def _http_json(self, method: str, path: str, body: Optional[dict] = None,
                   timeout: Optional[float] = None):
        url = self.base_url + path
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=payload, method=method)
        req.add_header("Authorization", f"Bearer {self.api_key}")
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", resolve_openai_user_agent())
        if body is not None:
            req.add_header("Content-Type", "application/json")
        with _urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "ignore")
            status = getattr(resp, "status", None) or 200
            return status, (json.loads(raw) if raw and raw.strip() else {})

    def is_usable(self) -> bool:
        """Probe whether the configured model is reachable and authorized.

        Sends a minimal chat completion (``max_completion_tokens=1``)
        which validates the whole path: WAF/UA allowance,
        authentication, the chat endpoint, and the model's existence
        *and* access tier/plan for this key. Cached for the lifetime of
        the instance. On any failure the reason is recorded in
        ``self.last_probe_error`` and ``False`` is returned.
        """
        if self._usable is not None:
            return self._usable
        try:
            self.generate("ping", max_tokens=1)
            ok = True
            self.last_probe_error = ""
        except urllib.error.HTTPError as exc:
            ok = False
            detail = _read_http_error(exc)
            message = _error_message(detail) if detail else str(exc.reason)
            self.last_probe_error = f"HTTP {exc.code}: {message[:300]}"
        except Exception as exc:  # pylint: disable=broad-except
            ok = False
            self.last_probe_error = str(exc)[:300] or f"{type(exc).__name__}: {exc}"
        self._usable = ok
        return ok

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        thinking: bool = False,  # accepted for interface parity; ignored
    ) -> str:
        """Generate a completion via OpenAI Chat Completions.

        Sampling parameters are only sent when explicitly provided; call
        sites leave them unset so the server-side model defaults apply.
        ``max_completion_tokens`` is sent for current models; a 400
        response that rejects it triggers a single retry with the legacy
        ``max_tokens`` field.
        """
        del thinking  # no client-side reasoning toggle on the chat API path
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": int(max_tokens),
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        try:
            _, data = self._http_json("POST", "/chat/completions", body)
        except urllib.error.HTTPError as exc:
            detail = _read_http_error(exc)
            if exc.code == 400 and "max_completion_tokens" in detail:
                body.pop("max_completion_tokens", None)
                body["max_tokens"] = int(max_tokens)
                try:
                    _, data = self._http_json("POST", "/chat/completions", body)
                except urllib.error.HTTPError as exc2:
                    raise RuntimeError(self._format_error(exc2)) from None
            else:
                raise RuntimeError(self._format_error(exc, detail)) from None
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content") or "").strip()

    def _format_error(self, exc: urllib.error.HTTPError, detail: Optional[str] = None) -> str:
        detail = _read_http_error(exc) if detail is None else detail
        message = _error_message(detail) if detail else str(exc.reason)
        return f"OpenAI chat completion failed (HTTP {exc.code}): {message[:300]}"


_provider: Any = None  # unresolved sentinel: None | False (unavailable) | provider
_provider_lock = threading.Lock()


def _local_provider():
    local = get_teapot_llm()
    return local if local is not None else False


def _select_provider():
    pref = _env("INFERENCE_PROVIDER", "auto").lower()
    if pref not in ("auto", "openai", "local"):
        print(
            f"[inference] Unknown INFERENCE_PROVIDER={pref!r}; "
            "expected auto, openai or local. Using 'auto'.",
            file=sys.stderr,
        )
        pref = "auto"

    if pref == "local":
        selected = _local_provider()
        if selected is False:
            print(
                "[inference] INFERENCE_PROVIDER=local but the local inference "
                "model is not available (install easy-searxng-mcp-server[llm]).",
                file=sys.stderr,
            )
        return selected

    key = _env("OPENAI_API_KEY")
    if pref == "openai":
        if not key:
            print(
                "[inference] INFERENCE_PROVIDER=openai but OPENAI_API_KEY is "
                "not set; falling back to the local inference model.",
                file=sys.stderr,
            )
            return _local_provider()
        provider = OpenAIInference()
        if provider.is_usable():
            print(
                f"[inference] Using OpenAI inference provider "
                f"(model {provider.model}).",
                file=sys.stderr,
            )
        else:
            print(
                f"[inference] INFERENCE_PROVIDER=openai but OpenAI is not "
                f"usable for model {provider.model!r}: {provider.last_probe_error}. "
                "Calls will fail until this is resolved.",
                file=sys.stderr,
            )
        return provider

    # auto: OpenAI when usable, else local.
    if key:
        provider = OpenAIInference()
        if provider.is_usable():
            print(
                f"[inference] OPENAI_API_KEY is valid; using OpenAI inference "
                f"provider (model {provider.model}).",
                file=sys.stderr,
            )
            return provider
        print(
            f"[inference] OPENAI_API_KEY is set but OpenAI is not usable for "
            f"model {provider.model!r} ({provider.last_probe_error}); falling "
            "back to the local inference model. Set INFERENCE_PROVIDER=openai "
            "to force OpenAI, or INFERENCE_PROVIDER=local to silence this "
            "warning.",
            file=sys.stderr,
        )
    return _local_provider()


def get_inference_provider():
    """Return the process-wide inference provider, or ``None`` if unavailable.

    The provider is resolved once (thread-safe) and cached. The returned
    object exposes ``generate(prompt, max_tokens=512, ...)`` matching
    :class:`common.teapot_llm.TeapotLLM`.
    """
    global _provider
    if _provider is not None:
        return None if _provider is False else _provider
    with _provider_lock:
        if _provider is not None:
            return None if _provider is False else _provider
        _provider = _select_provider()
    return None if _provider is False else _provider


def _reset_inference_provider_for_tests() -> None:  # pragma: no cover
    global _provider
    with _provider_lock:
        _provider = None
