"""Automatic SearXNG instance selection (``--searxng-url auto``).

Selection precedence:

1. Option A -- a local SearXNG on the runner's default port
   (``http://127.0.0.1:11888``, then ``http://localhost:11888``).
2. Option B -- a remote instance from the searx.space registry
   (https://searx.space/data/instances.json), filtered and ranked by:

   a. accessibility: a real search must return usable results, or the
      instance must be reachable behind an Anubis challenge when
      ``--enable-bypass`` is passed (instances behind human-only
      challenges such as noVNC "Quick check" relays are never used),
   b. same country/region as this machine (resolved via IP
      geolocation of this host and of each candidate instance),
   c. highest registry HTTP grade (A+ > A > B > C > D),
   d. closest host: lowest measured TCP-connect latency (a ``ping``
      equivalent that needs no ICMP privileges),
   e. registry search timing (``timing.search.load.median``) as the
      final tie-breaker.
"""

import concurrent.futures
import gzip
import ipaddress
import json
import logging
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
import zlib
from typing import Callable, Dict, List, Optional
from urllib.parse import urlsplit

from .adapters import _DEFAULT_HEADERS, _detect_challenge

logger = logging.getLogger(__name__)

REGISTRY_URL = "https://searx.space/data/instances.json"
SELF_GEO_URL = "http://ip-api.com/json/?fields=status,countryCode"
SELF_GEO_FALLBACK_URL = "https://ipinfo.io/json"
GEO_BATCH_URL = "http://ip-api.com/batch?fields=status,countryCode,query"
GEO_BATCH_SIZE = 100

# Local SearXNG started by this package's runner (default port 11888).
LOCAL_CANDIDATES = ("http://127.0.0.1:11888", "http://localhost:11888")

# How many candidates are latency-measured and search-probed at most.
_MAX_LATENCY_CANDIDATES = 24
_MAX_PROBE_CANDIDATES = 24
_PROBE_BATCH_SIZE = 8

# Registry HTTP quality grade -> rank. Higher is better.
_GRADE_RANK = {"A+": 5, "A": 4, "B": 3, "C": 2, "D": 1}

# urllib needs an explicit Accept-Encoding; aiohttp adds its own.
_URLLIB_HEADERS = {**_DEFAULT_HEADERS, "Accept-Encoding": "gzip, deflate"}

_SSL_CONTEXT = ssl.create_default_context()

_registry_cache: Dict[str, object] = {}


class AutoSelectionError(Exception):
    """Raised when no usable SearXNG instance could be selected."""


def _http_get(url: str, timeout: float, data: Optional[bytes] = None,
              headers: Optional[Dict[str, str]] = None) -> bytes:
    """GET/POST helper returning raw (decompressed) response bytes."""
    request = urllib.request.Request(
        url, data=data, headers=headers or dict(_URLLIB_HEADERS))
    with urllib.request.urlopen(
            request, timeout=timeout, context=_SSL_CONTEXT) as resp:
        payload = resp.read(500000)
        encoding = (resp.headers.get("Content-Encoding") or "").lower()
    if encoding == "gzip":
        payload = gzip.decompress(payload)
    elif encoding == "deflate":
        try:
            payload = zlib.decompress(payload, -zlib.MAX_WBITS)
        except zlib.error:
            payload = zlib.decompress(payload)
    return payload


def _host_of(url: str) -> str:
    return urlsplit(url).netloc.rsplit("@", 1)[-1].split(":", 1)[0].lower()


def _grade_rank(grade: Optional[str]) -> int:
    return _GRADE_RANK.get((grade or "").strip().upper(), 0)


def _timing_load(info: dict) -> float:
    """Registry search load timing in seconds (large value when unknown)."""
    timing = info.get("timing") or {}
    search = timing.get("search") or {}
    load = (search.get("load") or {}).get("median")
    if not isinstance(load, (int, float)) or load <= 0:
        load = (search.get("all") or {}).get("median")
    if not isinstance(load, (int, float)) or load <= 0:
        return 999.0
    return float(load)


def _first_ipv4(info: dict) -> Optional[str]:
    """First IPv4 address from the registry's network.ips mapping."""
    ips = (info.get("network") or {}).get("ips") or {}
    for ip in ips:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if addr.version == 4:
            return str(addr)
    return None


def candidates_from_registry(instances: dict) -> List[dict]:
    """Normalize registry entries into sortable candidate records."""
    candidates = []
    for url, info in sorted((instances or {}).items()):
        http = info.get("http") or {}
        if http.get("status_code") != 200:
            continue
        if not info.get("version"):
            continue  # not a live SearXNG install
        host = _host_of(url)
        if host.endswith(".onion"):
            continue  # unreachable without Tor
        network_type = info.get("network_type")
        if network_type and network_type != "normal":
            continue
        geo_key = _first_ipv4(info) or host
        candidates.append({
            "url": url.rstrip("/"),
            "host": host,
            "geo_key": geo_key,
            "grade": http.get("grade"),
            "grade_rank": _grade_rank(http.get("grade")),
            "score": http.get("score") or 0,
            "timing_load": _timing_load(info),
            "country": None,
            "latency": None,
        })
    return candidates


def fetch_registry(url: str = REGISTRY_URL,
                   timeout: float = 20.0) -> dict:
    """Fetch (and briefly cache) the searx.space instance registry."""
    cached = _registry_cache.get("entry")
    if cached is not None and time.time() - cached[0] < 3600.0:
        return cached[1]
    payload = _http_get(url, timeout)
    data = json.loads(payload.decode("utf-8", "replace"))
    instances = data.get("instances") or {}
    _registry_cache["entry"] = (time.time(), instances)
    return instances


# Unambiguous timezone -> country mappings (Windows tz key names and
# IANA zone names, lowercased). Ambiguous zones (e.g. "W. Europe
# Standard Time") are intentionally omitted; the network geo lookup
# covers those.
_WINDOWS_TZ_COUNTRY = {
    "eastern standard time": "US",
    "central standard time": "US",
    "mountain standard time": "US",
    "us mountain standard time": "US",
    "pacific standard time": "US",
    "alaskan standard time": "US",
    "hawaiian standard time": "US",
    "canada central standard time": "CA",
    "newfoundland standard time": "CA",
    "atlantic standard time": "CA",
    "eastern standard time (mexico)": "MX",
    "central standard time (mexico)": "MX",
    "pacific standard time (mexico)": "MX",
    "e. south america standard time": "BR",
    "gmt standard time": "GB",
    "japan standard time": "JP",
    "korea standard time": "KR",
    "china standard time": "CN",
    "taipei standard time": "TW",
    "hong kong standard time": "HK",
    "singapore standard time": "SG",
    "india standard time": "IN",
    "new zealand standard time": "NZ",
    "israel standard time": "IL",
    "russian standard time": "RU",
    "e. australia standard time": "AU",
    "aus eastern standard time": "AU",
    "aus central standard time": "AU",
}
_IANA_TZ_COUNTRY = {
    "america/new_york": "US", "america/detroit": "US",
    "america/chicago": "US", "america/denver": "US",
    "america/phoenix": "US", "america/los_angeles": "US",
    "america/anchorage": "US", "pacific/honolulu": "US",
    "america/toronto": "CA", "america/vancouver": "CA",
    "america/montreal": "CA", "america/winnipeg": "CA",
    "america/halifax": "CA", "america/st_johns": "CA",
    "america/edmonton": "CA",
    "america/mexico_city": "MX", "america/monterrey": "MX",
    "america/sao_paulo": "BR",
    "america/argentina/buenos_aires": "AR",
    "america/buenos_aires": "AR", "america/santiago": "CL",
    "europe/london": "GB", "europe/dublin": "IE",
    "europe/paris": "FR", "europe/berlin": "DE",
    "europe/madrid": "ES", "europe/rome": "IT",
    "europe/amsterdam": "NL", "europe/brussels": "BE",
    "europe/zurich": "CH", "europe/vienna": "AT",
    "europe/warsaw": "PL", "europe/prague": "CZ",
    "europe/budapest": "HU", "europe/stockholm": "SE",
    "europe/oslo": "NO", "europe/copenhagen": "DK",
    "europe/helsinki": "FI", "europe/lisbon": "PT",
    "europe/athens": "GR", "europe/bucharest": "RO",
    "europe/kyiv": "UA", "europe/kiev": "UA",
    "europe/moscow": "RU", "europe/istanbul": "TR",
    "australia/sydney": "AU", "australia/melbourne": "AU",
    "australia/perth": "AU", "australia/brisbane": "AU",
    "pacific/auckland": "NZ",
    "asia/tokyo": "JP", "asia/seoul": "KR",
    "asia/shanghai": "CN", "asia/hong_kong": "HK",
    "asia/taipei": "TW", "asia/singapore": "SG",
    "asia/kolkata": "IN", "asia/calcutta": "IN",
    "asia/jerusalem": "IL", "asia/dubai": "AE",
    "africa/johannesburg": "ZA",
}
_TIMEZONE_COUNTRY = {**_IANA_TZ_COUNTRY, **_WINDOWS_TZ_COUNTRY}


def _windows_device_region_geoid() -> Optional[int]:
    """GeoID from HKLM\\...\\Control Panel\\DeviceRegion (Windows 10+)."""
    try:
        import winreg  # pylint: disable=import-outside-toplevel

        path = (r"SOFTWARE\Microsoft\Windows\CurrentVersion"
                r"\Control Panel\DeviceRegion")
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            value, _ = winreg.QueryValueEx(key, "DeviceRegion")
        geoid = int(value)
        return geoid if geoid > 0 else None
    except Exception:  # pylint: disable=broad-except
        return None


def _windows_user_geoid() -> Optional[int]:
    """The user's nation GeoID via Win32 GetUserGeoID(GEO_NATION)."""
    try:
        import ctypes  # pylint: disable=import-outside-toplevel

        geoid = int(ctypes.windll.kernel32.GetUserGeoID(16))  # GEO_NATION
        return geoid if geoid > 0 else None
    except Exception:  # pylint: disable=broad-except
        return None


def _windows_geoid_to_iso2(geoid: int) -> Optional[str]:
    """ISO-3166 alpha-2 code for a Windows GeoID via GetGeoInfoW."""
    try:
        import ctypes  # pylint: disable=import-outside-toplevel

        geo_iso2 = 4
        buf = ctypes.create_unicode_buffer(8)
        ret = ctypes.windll.kernel32.GetGeoInfoW(
            int(geoid), geo_iso2, buf, len(buf), 0)
        if ret >= 2 and buf.value:
            return buf.value.upper()
    except Exception:  # pylint: disable=broad-except
        return None
    return None


def _system_timezone_name() -> Optional[str]:
    """The OS timezone key (Windows tz name or IANA zone name)."""
    if sys.platform == "win32":
        try:
            import winreg  # pylint: disable=import-outside-toplevel

            path = (r"SYSTEM\CurrentControlSet\Control"
                    r"\TimeZoneInformation")
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                value, _ = winreg.QueryValueEx(key, "TimeZoneKeyName")
            if isinstance(value, str) and value.strip():
                return value.strip()
        except Exception:  # pylint: disable=broad-except
            pass
        return None
    tz = os.environ.get("TZ")
    if tz and tz.strip():
        return tz.strip()
    try:
        with open("/etc/timezone", "r", encoding="utf-8") as fh:
            name = fh.read().strip()
        if name:
            return name
    except Exception:  # pylint: disable=broad-except
        pass
    try:
        target = os.path.realpath("/etc/localtime")
        marker = os.sep + "zoneinfo" + os.sep
        if marker in target:
            return target.split(marker, 1)[1]
    except Exception:  # pylint: disable=broad-except
        pass
    return None


def _region_from_system() -> Optional[str]:
    """Country code from OS region/timezone settings (no network).

    On Windows the DeviceRegion registry value (a GeoID) is resolved to
    an ISO-3166 code with GetGeoInfoW; the user GeoID and the timezone
    name are fallbacks. Elsewhere the IANA timezone decides.
    """
    if sys.platform == "win32":
        geoid = _windows_device_region_geoid()
        if geoid is None:
            geoid = _windows_user_geoid()
        if geoid is not None:
            iso2 = _windows_geoid_to_iso2(geoid)
            if iso2:
                return iso2
    tz_name = _system_timezone_name()
    if tz_name:
        country = _TIMEZONE_COUNTRY.get(tz_name.lower())
        if country:
            return country
    return None


def user_country(timeout: float = 5.0) -> Optional[str]:
    """Best-effort country code of this machine's region.

    System-provided signals first (Windows DeviceRegion GeoID, or the
    OS timezone), then public network geolocation as a fallback.
    """
    country = _region_from_system()
    if country:
        logger.info("Region resolved from system settings: %s", country)
        return country
    for url in (SELF_GEO_URL, SELF_GEO_FALLBACK_URL):
        try:
            data = json.loads(
                _http_get(url, timeout).decode("utf-8", "replace"))
        except Exception as exc:  # pylint: disable=broad-except
            logger.info("Geo lookup %s failed: %s", url, exc)
            continue
        country = data.get("countryCode") or data.get("country")
        if isinstance(country, str) and country.strip():
            return country.strip().upper()
    return None


def lookup_countries(geo_keys: List[str],
                     timeout: float = 10.0) -> Dict[str, Optional[str]]:
    """Batch-resolve country codes for IPs/hostnames via ip-api.com."""
    results: Dict[str, Optional[str]] = {}
    keys = [key for key in dict.fromkeys(geo_keys) if key]
    for start in range(0, len(keys), GEO_BATCH_SIZE):
        chunk = keys[start:start + GEO_BATCH_SIZE]
        try:
            payload = json.dumps(chunk).encode("utf-8")
            rows = json.loads(_http_get(
                GEO_BATCH_URL, timeout, data=payload,
                headers={**_URLLIB_HEADERS,
                         "Content-Type": "application/json"},
            ).decode("utf-8", "replace"))
        except Exception as exc:  # pylint: disable=broad-except
            logger.info("Batch geo lookup failed: %s", exc)
            continue
        for row in rows if isinstance(rows, list) else []:
            key = row.get("query")
            country = row.get("countryCode")
            if isinstance(key, str) and isinstance(country, str):
                results[key] = country.upper()
    return results


def tcp_latency(url: str, timeout: float = 2.5) -> Optional[float]:
    """TCP-connect latency to the instance's web port (ping equivalent)."""
    parts = urlsplit(url)
    host = _host_of(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    start = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return time.monotonic() - start
    except OSError:
        return None


def _probe_healthz(base: str, timeout: float) -> Optional[str]:
    """Fast ``/healthz`` accessibility pre-check for a remote instance.

    Returns a conclusive verdict only when the health check alone can
    decide: ``"unusable"`` when the host is unreachable at connection
    level, or ``"anubis"``/``"quick-check"`` when a challenge intercepts
    the health endpoint. ``None`` means health is fine, absent, or
    inconclusive and the search probe should decide.
    """
    try:
        payload = _http_get(base + "healthz", timeout)
    except urllib.error.HTTPError as exc:
        try:
            err_text = exc.read(500000).decode("utf-8", "replace")
        except Exception:  # pylint: disable=broad-except
            err_text = ""
        finally:
            exc.close()
        kind = _detect_challenge(err_text)
        if kind in ("anubis", "quick-check"):
            return kind
        return None  # healthz absent or blocked; the search probe decides
    except Exception:  # pylint: disable=broad-except
        return "unusable"  # connection-level failure: the host is down
    if payload.strip():
        logger.info("Health check passed for %s", base)
    return None  # accessible; conformance still needs the search probe


def probe_instance(url: str, timeout: float = 6.0) -> str:
    """Check an instance with a real search request.

    Returns one of: ``"ok"`` (usable results), ``"anubis"`` (Anubis
    anti-bot challenge), ``"quick-check"`` (human-only challenge), or
    ``"unusable"`` for anything else.
    """
    base = url.rstrip("/") + "/"

    # Fast accessibility check: /healthz answers 200 on SearXNG servers
    # and rejects dead hosts without spending search requests on them.
    health = _probe_healthz(base, timeout)
    if health is not None:
        return health

    for suffix in ("search?q=test&format=json", "search?q=test"):
        try:
            payload = _http_get(base + suffix, timeout)
        except urllib.error.HTTPError as exc:
            # e.g. 403 "JSON is disabled" or a 429 limiter block: check
            # the error body for a challenge, then try the HTML search.
            try:
                err_text = exc.read(500000).decode("utf-8", "replace")
            except Exception:  # pylint: disable=broad-except
                err_text = ""
            finally:
                exc.close()
            kind = _detect_challenge(err_text)
            if kind in ("anubis", "quick-check"):
                return kind
            continue
        except Exception:  # pylint: disable=broad-except
            return "unusable"
        text = payload.decode("utf-8", "replace")
        if text.strip().startswith("{"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and (
                    "results" in data or "answers" in data):
                return "ok"
            continue
        kind = _detect_challenge(text)
        if kind in ("anubis", "quick-check"):
            return kind
        if 'id="results"' in text or 'class="result' in text:
            return "ok"
        # e.g. a limiter redirect to the homepage: try the HTML search.
    return "unusable"


def _conforming(verdict: str, enable_bypass: bool) -> bool:
    if verdict == "ok":
        return True
    # Anubis is solvable at runtime, but only when bypass is enabled.
    return verdict == "anubis" and enable_bypass


def _rank_key(candidate: dict) -> tuple:
    latency = candidate.get("latency")
    return (
        -candidate["grade_rank"],
        latency if latency is not None else 999.0,
        candidate["timing_load"],
        -candidate["score"],
    )


def _measure_latencies(candidates: List[dict],
                       latency_fn: Callable[[str], Optional[float]],
                       max_workers: int = 24) -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(latency_fn, c["url"]): c for c in candidates}
        for future in concurrent.futures.as_completed(futures):
            try:
                futures[future]["latency"] = future.result()
            except Exception:  # pylint: disable=broad-except
                futures[future]["latency"] = None


def _probe_ranked(candidates: List[dict], enable_bypass: bool,
                  probe_fn: Callable[[str], str]) -> Optional[dict]:
    """Probe candidates in ranked order; return the first conforming one."""
    for start in range(0, min(len(candidates), _MAX_PROBE_CANDIDATES),
                       _PROBE_BATCH_SIZE):
        batch = candidates[start:start + _PROBE_BATCH_SIZE]
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(batch)) as ex:
            futures = {ex.submit(probe_fn, c["url"]): c for c in batch}
            verdicts = {}
            for future in concurrent.futures.as_completed(futures):
                try:
                    verdicts[id(futures[future])] = future.result()
                except Exception:  # pylint: disable=broad-except
                    verdicts[id(futures[future])] = "unusable"
        for candidate in batch:  # rank order within the batch
            verdict = verdicts.get(id(candidate), "unusable")
            if _conforming(verdict, enable_bypass):
                logger.info("Instance %s selected (verdict=%s, grade=%s, "
                            "country=%s, latency=%s)",
                            candidate["url"], verdict, candidate["grade"],
                            candidate["country"],
                            ("%.0f ms" % (candidate["latency"] * 1000))
                            if candidate.get("latency") else "n/a")
                return candidate
        logger.info("No usable instance in batch (urls=%s)",
                    [c["url"] for c in batch])
    return None


def select_instance(
    enable_bypass: bool = False,
    local_probe: Optional[Callable[[str], bool]] = None,
    registry_fetch: Optional[Callable[[], dict]] = None,
    country_lookup: Optional[Callable[[], Optional[str]]] = None,
    batch_country_lookup: Optional[Callable[[List[str]], Dict[str, str]]] = None,
    latency_fn: Optional[Callable[[str], Optional[float]]] = None,
    probe_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """Select a SearXNG instance per the documented precedence.

    Raises :class:`AutoSelectionError` when no usable instance is found.
    """
    local_probe = local_probe or _probe_local
    registry_fetch = registry_fetch or fetch_registry
    country_lookup = country_lookup or user_country
    batch_country_lookup = batch_country_lookup or lookup_countries
    latency_fn = latency_fn or tcp_latency
    probe_fn = probe_fn or probe_instance

    # ---- Option A: a local SearXNG on the runner's default port ----
    for local in LOCAL_CANDIDATES:
        try:
            if local_probe(local):
                logger.info("Using local SearXNG instance at %s", local)
                return local
        except Exception as exc:  # pylint: disable=broad-except
            logger.info("Local probe for %s failed: %s", local, exc)

    # ---- Option B: remote instance from the searx.space registry ----
    try:
        candidates = candidates_from_registry(registry_fetch())
    except Exception as exc:  # pylint: disable=broad-except
        raise AutoSelectionError(
            f"Could not load the searx.space instance registry: {exc}"
        ) from exc
    if not candidates:
        raise AutoSelectionError(
            "The searx.space instance registry listed no usable instances.")

    country = country_lookup()
    logger.info("Auto-select: %d registry candidates, this host's "
                "country=%s", len(candidates), country or "unknown")

    if country:
        countries = batch_country_lookup(
            [c["geo_key"] for c in candidates]) or {}
        for candidate in candidates:
            candidate["country"] = countries.get(candidate["geo_key"])
        matched = [c for c in candidates if c["country"] == country]
        pools = [matched, candidates] if matched else [candidates]
        if not matched:
            logger.info("Auto-select: no instance found in %s; considering "
                        "all regions.", country)
    else:
        pools = [candidates]

    tried_urls = set()
    for pool_index, pool in enumerate(pools):
        ranked = sorted(pool, key=lambda c: (
            -c["grade_rank"], c["timing_load"], -c["score"]))
        to_measure = ranked[:_MAX_LATENCY_CANDIDATES]
        if pool_index > 0:
            to_measure = [c for c in to_measure if c["url"] not in tried_urls]
        _measure_latencies(to_measure, latency_fn)
        pool_ranked = sorted(to_measure, key=_rank_key)
        chosen = _probe_ranked(pool_ranked, enable_bypass, probe_fn)
        if chosen is not None:
            return chosen["url"]
        tried_urls.update(c["url"] for c in to_measure)
        if pool_index == 0 and pool is not pools[-1]:
            logger.info("No same-country instance passed the accessibility "
                        "check; widening the search beyond %s.", country)

    raise AutoSelectionError(
        "No accessible SearXNG instance found on https://searx.space/ "
        "conforming to the passed options "
        f"(enable_bypass={enable_bypass}). Run with --embedded, or pass an "
        "explicit --searxng-url.")


def select_instances(
    top_n: int = 3,
    enable_bypass: bool = False,
    local_probe: Optional[Callable[[str], bool]] = None,
    registry_fetch: Optional[Callable[[], dict]] = None,
    country_lookup: Optional[Callable[[], Optional[str]]] = None,
    batch_country_lookup: Optional[Callable[[List[str]], Dict[str, str]]] = None,
    latency_fn: Optional[Callable[[str], Optional[float]]] = None,
    probe_fn: Optional[Callable[[str], str]] = None,
) -> List[str]:
    """Select up to ``top_n`` usable SearXNG instances.

    Mirrors :func:`select_instance` but collects up to ``top_n`` conforming
    instances (local first, then ranked registry candidates) so the caller
    can build a fallback / load-balancing pool. Returns the URLs in
    preference order (best first).
    """
    top_n = max(1, top_n)
    local_probe = local_probe or _probe_local
    registry_fetch = registry_fetch or fetch_registry
    country_lookup = country_lookup or user_country
    batch_country_lookup = batch_country_lookup or lookup_countries
    latency_fn = latency_fn or tcp_latency
    probe_fn = probe_fn or probe_instance

    # ---- Option A: a local SearXNG on the runner's default port ----
    for local in LOCAL_CANDIDATES:
        try:
            if local_probe(local):
                logger.info("Using local SearXNG instance at %s", local)
                return [local]
        except Exception:  # pylint: disable=broad-except
            pass

    # ---- Option B: remote instances from the searx.space registry ----
    try:
        candidates = candidates_from_registry(registry_fetch())
    except Exception as exc:  # pylint: disable=broad-except
        raise AutoSelectionError(
            f"Could not load the searx.space instance registry: {exc}"
        ) from exc
    if not candidates:
        raise AutoSelectionError(
            "The searx.space instance registry listed no usable instances.")

    country = country_lookup()
    if country:
        countries = batch_country_lookup(
            [c["geo_key"] for c in candidates]) or {}
        for candidate in candidates:
            candidate["country"] = countries.get(candidate["geo_key"])
        matched = [c for c in candidates if c["country"] == country]
        pools = [matched, candidates] if matched else [candidates]
    else:
        pools = [candidates]

    chosen: List[str] = []
    tried_urls: set[str] = set()
    for pool in pools:
        if len(chosen) >= top_n:
            break
        ranked = sorted(pool, key=lambda c: (
            -c["grade_rank"], c["timing_load"], -c["score"]))
        to_measure = [c for c in ranked[:_MAX_LATENCY_CANDIDATES]
                      if c["url"] not in tried_urls]
        _measure_latencies(to_measure, latency_fn)
        pool_ranked = sorted(to_measure, key=_rank_key)
        for start in range(0, min(len(pool_ranked), _MAX_PROBE_CANDIDATES),
                           _PROBE_BATCH_SIZE):
            if len(chosen) >= top_n:
                break
            batch = pool_ranked[start:start + _PROBE_BATCH_SIZE]
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(batch)) as ex:
                futures = {ex.submit(probe_fn, c["url"]): c for c in batch}
                verdicts = {}
                for future in concurrent.futures.as_completed(futures):
                    try:
                        verdicts[id(futures[future])] = future.result()
                    except Exception:  # pylint: disable=broad-except
                        verdicts[id(futures[future])] = "unusable"
            for candidate in batch:  # rank order within the batch
                if len(chosen) >= top_n:
                    break
                verdict = verdicts.get(id(candidate), "unusable")
                if _conforming(verdict, enable_bypass):
                    logger.info(
                        "Pool instance %s selected (verdict=%s, grade=%s, "
                        "country=%s, latency=%s)",
                        candidate["url"], verdict, candidate["grade"],
                        candidate["country"],
                        ("%.0f ms" % (candidate["latency"] * 1000))
                        if candidate.get("latency") else "n/a")
                    chosen.append(candidate["url"])
        tried_urls.update(c["url"] for c in to_measure)

    if not chosen:
        raise AutoSelectionError(
            "No accessible SearXNG instance found on https://searx.space/ "
            f"conforming to the passed options (enable_bypass={enable_bypass}). "
            "Run with --embedded, or pass an explicit --searxng-url.")
    return chosen


def _probe_local(url: str, timeout: float = 2.5) -> bool:
    """Whether a usable SearXNG answers at the local runner address."""
    base = url.rstrip("/") + "/"
    # 1) /healthz answers 200 on the runner and on official SearXNG.
    try:
        payload = _http_get(base + "healthz", timeout)
        if payload.strip():
            return True
    except urllib.error.HTTPError as exc:
        exc.close()
    except Exception:  # pylint: disable=broad-except
        pass
    # 2) search-shaped responses (builds without a /healthz endpoint).
    for suffix in ("search?q=test&format=json", "search?q=test"):
        try:
            payload = _http_get(base + suffix, timeout)
        except Exception:  # pylint: disable=broad-except
            continue
        text = payload.decode("utf-8", "replace")
        if text.strip().startswith("{") and '"results"' in text:
            return True
        if 'id="results"' in text:
            return True
    return False
