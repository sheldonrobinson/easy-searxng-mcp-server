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
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional, Tuple

# A browser-ish UA for the challenge page request.
_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0"

# Wall-clock time budget for a single inline PoW solve. The inline PoW is the
# fallback path, so it must stay bounded.
_MAX_INLINE_SECONDS = 30.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _base_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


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
    target = "0" * difficulty
    nonce = 0
    start = time.time()
    while True:
        hash_hex = hashlib.sha256(f"{chal}{nonce}".encode()).hexdigest()
        if hash_hex.startswith(target):
            return nonce, hash_hex
        nonce += 1
        if nonce & 0xFF == 0 and time.time() - start > max_seconds:
            return None


def _parse_challenge(body: str) -> Optional[Tuple[str, str, int, str]]:
    """Parse the challenge payload embedded in the page.

    Accepts both the legacy string challenge
    (``{"challenge": "<hex>", "rules": {...}}``) and the modern object
    challenge (``{"challenge": {"id": ..., "randomData": ...}, "rules": {...}}``).

    Returns (challenge_id, algorithm, difficulty, challenge_data) or None.
    """
    if "anubis_challenge" in body.lower():
        start = body.find("anubis_challenge")
        end = body.find("</script>", start)
        end = end if end != -1 else len(body)
        raw = body[start:end]
        brace = raw.find("{")
        if brace != -1:
            try:
                payload = json.loads(raw[brace:])
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                challenge = payload.get("challenge")
                rules = payload.get("rules") or {}
                if isinstance(rules, dict):
                    algorithm = str(rules.get("algorithm") or "fast")
                    difficulty = int(rules.get("difficulty") or 0)
                    if isinstance(challenge, dict):
                        challenge_data = str(challenge.get("randomData") or "")
                        challenge_id = str(challenge.get("id") or "")
                        if challenge_data:
                            return challenge_id, algorithm, difficulty, challenge_data
                    elif isinstance(challenge, str) and challenge:
                        return "", algorithm, difficulty, challenge

    # Regex fallback (legacy string format / loosely-formed pages)
    m_chal = re.search(r'"challenge"\s*:\s*"([^"]+)"', body)
    m_diff = re.search(r'"difficulty"\s*:\s*(\d+)', body)
    m_alg = re.search(r'"algorithm"\s*:\s*"([^"]+)"', body)
    if m_chal and m_diff:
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
) -> Optional[str]:
    """Solve an Anubis challenge at `endpoint` and return the cookie string.

    `resolver(chal, difficulty) -> (nonce, hash_hex) | None` is the native
    PoW step. The returned cookie string is suitable for an ``aiohttp``
    ``Cookie`` header; None when the challenge cannot be solved.
    """
    base = _base_url(endpoint)
    jar = http.cookiejar.CookieJar()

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
        """Fetch `url`; return the decoded body, or None on failure.

        When ``follow_redirects`` is False (pass-challenge), 3xx responses
        are treated as success because the Set-Cookie header is already in
        the jar; anything else that is not 2xx/3xx, or any transport
        error, is None.
        """
        opener = _opener if follow_redirects else _no_redirect_opener
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        try:
            with opener.open(req, timeout=30) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if not follow_redirects and 300 <= e.code < 400:
                return ""
            return None
        except Exception:
            return None

    # 1. Fetch the challenge page (follow redirects in case it's behind one).
    body = fetch(endpoint, follow_redirects=True)
    if body is None:
        return None

    if "anubis_challenge" not in body.lower():
        return None

    parsed = _parse_challenge(body)
    if parsed is None:
        return None
    challenge_id, algorithm, difficulty, challenge_data = parsed

    if not challenge_data:
        return None

    # 2. metarefresh: fetch the inner URL the challenge page points at.
    if algorithm == "metarefresh":
        # Match both relative (/path) and absolute (http(s)://...) targets,
        # optionally quoted, as emitted by the various Anubis versions.
        m = re.search(
            r"url=[\"']?(/[^\"'<\s]+|https?://[^\"'<\s]+)[\"']?", body
        )
        if not m:
            return None
        target = m.group(1).replace("&amp;", "&")
        inner = target if target.startswith("http") else base + target
        time.sleep(1.0)
        if fetch(inner, follow_redirects=True) is None:
            return None
        return _cookie_from_jar(jar) or None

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
                    "redir": "/",
                }
            )
        )
        if fetch(url, follow_redirects=False) is None:
            return None
        return _cookie_from_jar(jar) or None

    # 4. fast / slow: PoW search.
    result = None
    if resolver is not None:
        result = resolver(challenge_data, difficulty)
    if result is None:
        result = _inline_pow(challenge_data, difficulty)
    if result is None:
        return None
    nonce, hash_hex = result

    time.sleep(1.0)
    params = {
        "response": hash_hex,
        "nonce": str(nonce),
        "redir": "/",
        "elapsedTime": "10",
    }
    if challenge_id:
        params["id"] = challenge_id
    url = (
        f"{base}/.within.website/x/cmd/anubis/api/pass-challenge?"
        + urllib.parse.urlencode(params)
    )
    if fetch(url, follow_redirects=False) is None:
        return None
    return _cookie_from_jar(jar) or None


def primary_solve_cookie(endpoint: str) -> Optional[str]:
    """Solve an Anubis challenge at `endpoint` using the native backend for
    this platform, with the inline nibble-PoW flow as fallback."""
    return solve_cookie(endpoint, resolver=_primary_pow_solver())
