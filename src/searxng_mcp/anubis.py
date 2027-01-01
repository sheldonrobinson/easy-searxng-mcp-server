"""Anubis anti-bot challenge solving.

This module solves the Anubis proof-of-work challenge so the SearXNG
instance is reachable again. The design is platform-aware:

* Windows: pwsolve (native Rust, PoW-only) accelerates the proof-of-work
  step.
* Linux / macOS: libanubis-solver (native C engine) accelerates the
  proof-of-work step.

Both native backends are used for the fast/slow PoW step only. Everything
else -- challenge parsing, metarefresh and preact handling, the
pass-challenge submission, and cookie extraction -- is handled by a thin
stdlib flow designed after gan-anubis's semantics (nibble-based PoW, the
``id`` parameter Anubis expects). If a native backend is unavailable or
fails, an inline pure-Python PoW is used instead.
"""

import hashlib
import http.cookiejar
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

# A browser-ish UA for the challenge page request.
_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0"

# Wall-clock time budget for a single inline PoW solve. The inline PoW is the
# fallback path, so it must stay bounded.
_MAX_INLINE_SECONDS = 60.0


class AnubisError(Exception):
    """Raised when an Anubis challenge cannot be solved.

    Attributes:
        stage: Human-readable description of the solving stage that failed
            (e.g. ``"challenge parsing"``, ``"proof of work"``,
            ``"pass-challenge"``, ``"cookie extraction"``).
        cause: The underlying exception, if any.
    """

    def __init__(
        self,
        message: str,
        stage: str = "",
        cause: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.cause = cause


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _base_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _redir_of(url: str) -> str:
    """The redirect target Anubis expects for a challenge issued at `url`.

    Anubis 1.24+ binds the issued auth-cookie JWT to this path (the
    ``restriction`` claim in the JWT): a cookie minted for ``/`` does not
    validate on other paths such as ``/search``. The browser JS submits
    the path+query of the page it is solving for, so mirror that here.
    """
    split = urllib.parse.urlsplit(url)
    redir = split.path or "/"
    if split.query:
        redir = f"{redir}?{split.query}"
    return redir


def _cookie_from_jar(jar: http.cookiejar.CookieJar) -> str:
    parts = []
    for cookie in jar:
        value = (cookie.value or "").strip()
        if cookie.name and value:
            parts.append(f"{cookie.name}={value}")
    return "; ".join(parts)


def _inline_pow(
    chal: str, difficulty: int, max_seconds: float = _MAX_INLINE_SECONDS
) -> Optional[Tuple[int, str]]:
    """Nibble-based PoW: sha256(chal + str(nonce)) has `difficulty`
    leading zero hex nibbles. Returns (nonce, hash_hex) or None.
    """
    if not isinstance(chal, str) or difficulty < 0:
        return None
    if difficulty == 0:
        # No PoW required
        return 0, hashlib.sha256(chal.encode()).hexdigest()
    target = "0" * difficulty
    nonce = 0
    start = time.time()
    while True:
        hash_hex = hashlib.sha256(f"{chal}{nonce}".encode()).hexdigest()
        if hash_hex.startswith(target):
            logger.info(
                "Inline PoW solved: nonce=%d difficulty=%d elapsed=%.1fs",
                nonce,
                difficulty,
                time.time() - start,
            )
            return nonce, hash_hex
        nonce += 1
        if nonce & 0xFF == 0 and time.time() - start > max_seconds:
            logger.warning(
                "Inline PoW timed out after %.1fs (difficulty=%d, tried %d nonces)",
                max_seconds,
                difficulty,
                nonce,
            )
            return None


def _parse_challenge(body: str) -> Optional[Tuple[str, str, int, str]]:
    """Parse the challenge payload embedded in the page.

    Accepts the object challenge format
    (``{"challenge": {"id": ..., "randomData": ...}, "rules": {...}}``)
    and the legacy string challenge format
    (``{"challenge": "<hex>", "rules": {...}}``).

    Falls back to a regex scan for loosely-formed pages whose embedded
    JSON fails to parse.

    Returns (challenge_id, algorithm, difficulty, challenge_data) or None.
    String challenges return an empty challenge_id.
    """
    lower = body.lower()

    # Look for the challenge script tag by various id/attribute patterns
    script_start = -1
    for marker in ("anubis_challenge", "anubis-challenge", "anubisChallenge"):
        idx = lower.find(marker)
        if idx != -1:
            script_start = idx
            break

    if script_start != -1:
        end = body.find("</script>", script_start)
        end = end if end != -1 else len(body)
        raw = body[script_start:end]
        brace = raw.find("{")
        if brace != -1:
            try:
                payload = json.loads(raw[brace:])
            except json.JSONDecodeError:
                payload = None
            challenge = payload.get("challenge") if isinstance(payload, dict) else None
            rules = payload.get("rules") or {} if isinstance(payload, dict) else {}
            if isinstance(rules, dict):
                algorithm = str(rules.get("algorithm") or "fast")
                try:
                    difficulty = int(rules.get("difficulty") or 0)
                except (TypeError, ValueError):
                    difficulty = None
                challenge_id = ""
                challenge_data = ""
                kind = None
                if isinstance(challenge, dict):
                    # Modern object challenge.
                    challenge_data = str(challenge.get("randomData") or "")
                    challenge_id = str(challenge.get("id") or "")
                    kind = "object"
                elif isinstance(challenge, str):
                    # Legacy string challenge: the hex blob is the nonce input.
                    challenge_data = challenge.strip()
                    kind = "string"
                if difficulty is not None and challenge_data:
                    if kind == "object":
                        logger.debug(
                            "Parsed object challenge: id=%s algo=%s diff=%d",
                            challenge_id,
                            algorithm,
                            difficulty,
                        )
                    else:
                        logger.debug(
                            "Parsed string challenge: algo=%s diff=%d",
                            algorithm,
                            difficulty,
                        )
                    return challenge_id, algorithm, difficulty, challenge_data

    # Regex fallback (loosely-formed pages that fail JSON parsing)
    m_chal = re.search(r'"challenge"\s*:\s*"([^"]+)"', body)
    m_diff = re.search(r'"difficulty"\s*:\s*(\d+)', body)
    m_alg = re.search(r'"algorithm"\s*:\s*"([^"]+)"', body)
    if m_chal and m_diff:
        logger.debug(
            "Regex-parsed challenge: algo=%s diff=%d",
            m_alg.group(1) if m_alg else "fast",
            int(m_diff.group(1)),
        )
        return (
            "",
            m_alg.group(1) if m_alg else "fast",
            int(m_diff.group(1)),
            m_chal.group(1),
        )
    m_data = re.search(r'"randomData"\s*:\s*"([^"]+)"', body)
    if m_data:
        m_id = re.search(r'"id"\s*:\s*"([^"]+)"', body)
        return (
            m_id.group(1) if m_id else "",
            m_alg.group(1) if m_alg else "fast",
            int(m_diff.group(1)) if m_diff else 0,
            m_data.group(1),
        )
    return None

def _windows_native_pow(chal: str, difficulty: int) -> Optional[Tuple[int, str]]:
    """pwsolve (native Rust) -- Windows primary PoW backend."""
    try:
        import pwsolve

        sol = pwsolve.solve_pow(chal, difficulty, max_seconds=_MAX_INLINE_SECONDS)
        if sol is None:
            return None
        return sol.nonce, sol.digest
    except Exception:  # pylint: disable=broad-except
        return None


def _unix_native_pow(chal: str, difficulty: int) -> Optional[Tuple[int, str]]:
    """libanubis-solver (native C) -- Linux/macOS primary PoW backend."""
    try:
        import anubis_solver as native

        if not hasattr(native, "AnubisSolver"):
            # A different anubis_solver package is installed (e.g. the
            # pure-Python anubis-solver); it has no native engine.
            return None
        challenge = native.AnubisChallenge(
            id="",
            random_data=chal,
            algorithm="fast",
            difficulty=difficulty,
            raw={},
        )
        solver = native.AnubisSolver(budget_ms=_MAX_INLINE_SECONDS * 1000.0)
        result = solver.solve(challenge)
        return result.nonce, result.response
    except Exception:  # pylint: disable=broad-except
        return None


def _primary_pow_solver() -> Callable[[str, int], Optional[Tuple[int, str]]]:
    if sys.platform == "win32":
        return _windows_native_pow
    return _unix_native_pow


def solve_cookie(
    endpoint: str,
    resolver: Optional[Callable[[str, int], Optional[Tuple[int, str]]]] = None,
) -> str:
    """Solve an Anubis challenge at `endpoint` and return the cookie string.

    `resolver(chal, difficulty) -> (nonce, hash_hex) | None` is the native
    PoW step. The returned cookie string is suitable for an ``aiohttp``
    ``Cookie`` header. Raises :exc:`AnubisError` when the challenge cannot
    be solved, with ``stage`` indicating where the failure occurred.
    """
    base = _base_url(endpoint)
    jar = http.cookiejar.CookieJar()
    started = time.monotonic()

    # Normal opener follows redirects (for the initial challenge page fetch).
    _opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(jar),
    )

    # No-redirect opener suppresses 3xx responses so the pass-challenge
    # 302 + Set-Cookie can be captured via the cookie jar.
    _no_redirect_opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(jar),
        _NoRedirect(),
    )

    def fetch(url, follow_redirects=True):
        """Fetch `url`; return the decoded body, or raise AnubisError."""
        opener = _opener if follow_redirects else _no_redirect_opener
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        try:
            with opener.open(req, timeout=30) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if not follow_redirects and 300 <= e.code < 400:
                return ""
            raise AnubisError(
                f"HTTP {e.code} fetching {url}",
                stage="fetch",
                cause=e,
            )
        except Exception as e:
            raise AnubisError(
                f"Transport error fetching {url}: {e}",
                stage="fetch",
                cause=e,
            )

    # 1. Fetch the challenge page (follow redirects in case it's behind one).
    logger.info("Fetching Anubis challenge page: %s", endpoint)
    body = fetch(endpoint, follow_redirects=True)

    if "anubis_challenge" not in body.lower():
        # Anubis occasionally serves a challenge-free variant first:
        # a JS-only pre-challenge, or a short-lived IP denial after
        # repeated bot hits. Retry once before failing.
        time.sleep(1.5)
        body = fetch(endpoint, follow_redirects=True)

    if "anubis_challenge" not in body.lower():
        low = body.lower()
        if "within.website" in low or "making sure you" in low:
            denied = any(
                marker in low
                for marker in (
                    "access denied",
                    "you are blocked",
                    "blocked by",
                    "denied",
                )
            )
            detail = (
                "Anubis denied this client (blocked or rate-limited); "
                "try again later"
                if denied
                else "the page was served by Anubis but contained no "
                "challenge"
            )
            raise AnubisError(
                f"No Anubis challenge found on page: {detail}",
                stage="challenge detection",
            )
        raise AnubisError(
            "No Anubis challenge found on page",
            stage="challenge detection",
        )

    parsed = _parse_challenge(body)
    if parsed is None:
        raise AnubisError(
            "Could not parse Anubis challenge payload from page",
            stage="challenge parsing",
        )
    challenge_id, algorithm, difficulty, challenge_data = parsed

    if not challenge_data:
        raise AnubisError(
            "Challenge payload is empty",
            stage="challenge parsing",
        )

    logger.info(
        "Anubis challenge: algorithm=%s difficulty=%d has_id=%s",
        algorithm,
        difficulty,
        bool(challenge_id),
    )

    # 2. metarefresh: fetch the inner URL the challenge page points at.
    if algorithm == "metarefresh":
        # Match both relative (/path) and absolute (http(s)://...) targets,
        # optionally quoted, as emitted by the various Anubis versions.
        m = re.search(
            r"url=[\"']?(/[^\"'<\s]+|https?://[^\"'<\s]+)[\"']?", body
        )
        if not m:
            raise AnubisError(
                "Could not find metarefresh target URL in challenge page",
                stage="metarefresh",
            )
        target = m.group(1).replace("&amp;", "&")
        inner = target if target.startswith("http") else base + target
        logger.info("Following metarefresh to: %s", inner)
        time.sleep(1.0)
        fetch(inner, follow_redirects=True)
        cookie = _cookie_from_jar(jar)
        if not cookie:
            raise AnubisError(
                "No cookie received after metarefresh",
                stage="cookie extraction",
            )
        return cookie

    # 3. preact: no nonce search, just the hash of randomData.
    if algorithm == "preact":
        result = hashlib.sha256(challenge_data.encode()).hexdigest()
        time.sleep(1.0)
        url = (
            f"{base}/.within.website/x/cmd/anubis/api/pass-challenge?"
            + urllib.parse.urlencode(
                {
                    "id": challenge_id,
                    "result": result,
                    "redir": _redir_of(endpoint),
                }
            )
        )
        logger.info("Submitting preact pass-challenge")
        fetch(url, follow_redirects=False)
        cookie = _cookie_from_jar(jar)
        if not cookie:
            raise AnubisError(
                "No cookie received after preact pass-challenge",
                stage="cookie extraction",
            )
        return cookie

    # 4. fast / slow: PoW search.
    logger.info("Starting PoW solve (difficulty=%d)", difficulty)
    result = None
    if resolver is not None:
        try:
            result = resolver(challenge_data, difficulty)
        except Exception as e:  # pylint: disable=broad-except
            logger.warning("Native PoW resolver failed: %s", e)
            result = None
    if result is None:
        logger.info("Falling back to inline Python PoW")
        result = _inline_pow(challenge_data, difficulty)
    if result is None:
        raise AnubisError(
            f"Proof of work failed (difficulty={difficulty})",
            stage="proof of work",
        )
    nonce, hash_hex = result
    logger.info("PoW solved: nonce=%d", nonce)

    time.sleep(1.0)
    params = {
        "response": hash_hex,
        "nonce": str(nonce),
        "redir": _redir_of(endpoint),
        "elapsedTime": str(max(int((time.monotonic() - started) * 1000), 1000)),
    }
    if challenge_id:
        params["id"] = challenge_id
    url = (
        f"{base}/.within.website/x/cmd/anubis/api/pass-challenge?"
        + urllib.parse.urlencode(params)
    )
    logger.info("Submitting pass-challenge")
    fetch(url, follow_redirects=False)
    cookie = _cookie_from_jar(jar)
    if not cookie:
        raise AnubisError(
            "No cookie received after pass-challenge submission",
            stage="cookie extraction",
        )
    logger.info("Anubis challenge solved successfully")
    return cookie


def primary_solve_cookie(endpoint: str) -> str:
    """Solve an Anubis challenge at `endpoint` using the native backend for
    this platform, with the inline nibble-PoW flow as fallback.

    Raises :exc:`AnubisError` when the challenge cannot be solved.
    """
    return solve_cookie(endpoint, resolver=_primary_pow_solver())
