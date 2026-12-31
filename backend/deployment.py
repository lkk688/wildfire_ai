"""Settings for running the app as a public website. Every setting is an environment variable; when none is set,
the app behaves as it always has on a developer machine (all modules on, any origin allowed).

HAZARDMAP_MODULES          Comma list of the modules this deployment serves. Default: all of them.
                             map      the hazard map and its live data (always on)
                             copilot  the AI Hazard Copilot (calls a paid language-model API)
                             partner  Bellwether partner data (never on a public site)
                             vision   the VLM evaluation view (research; calls paid vision models)
HAZARDMAP_ALLOWED_ORIGINS  Comma list of browser origins allowed to call the API, e.g. https://hazardmap.forgengi.org.
                           Default "*". Not needed when the site and the API share one domain behind a reverse proxy.
HAZARDMAP_RATE_LIMIT       "0" turns the per-client request limits off. Default on.
HAZARDMAP_COPILOT_DAILY    Copilot questions per day for the whole site (cost cap). Default 400.
HAZARDMAP_CONTACT          Contact for data providers that ask automated clients to identify themselves (the NWS API
                           does); added to the User-Agent. Set it on the server; it is not stored in the repository.
HAZARDMAP_SITE_URL         Public URL of the site, also added to the User-Agent.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

ALL_MODULES = ("map", "copilot", "partner", "vision")


def modules() -> frozenset:
    raw = os.environ.get("HAZARDMAP_MODULES")
    if not raw:
        return frozenset(ALL_MODULES)
    return frozenset({"map"} | {m.strip().lower() for m in raw.split(",") if m.strip()})


def enabled(module: str) -> bool:
    return module in modules()


# API path prefixes that belong to each optional module; everything else is the map.
MODULE_PATHS: Dict[str, Tuple[str, ...]] = {
    "vision": ("/api/vlm/", "/api/heldout/", "/api/academic/"),
    "partner": ("/api/layers/bellwether", "/api/bellwether-regions", "/api/risk-factors", "/api/model-evaluation"),
    "copilot": ("/api/ai/",),
}


def module_of(path: str) -> str:
    for mod, prefixes in MODULE_PATHS.items():
        if path.startswith(prefixes):
            return mod
    return "map"


def allowed_origins() -> list:
    raw = os.environ.get("HAZARDMAP_ALLOWED_ORIGINS", "").strip()
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()] or ["*"]


def user_agent(product: str = "natural-hazards-map/1.0") -> str:
    """User-Agent for calls to public data providers: a generic product name, plus the site URL and a contact when
    the server sets them (non-commercial research use)."""
    parts = [p for p in (os.environ.get("HAZARDMAP_SITE_URL", "").strip(),
                         os.environ.get("HAZARDMAP_CONTACT", "").strip()) if p]
    if not parts:
        return product
    return f"{product} (non-commercial research project; {'; '.join(parts)})"


# ----------------------------------------------------------------------------------------------- request limits
# (path prefix, requests, window seconds). The first matching rule applies; limits are per client IP and per
# server process. Map tiles are light and usually served from the CDN cache, so their limit is generous.
RULES: Tuple[Tuple[str, int, int], ...] = (
    ("/api/ai/chat", 6, 60),
    ("/api/ai/chat#day", 40, 86400),
    ("/api/firesim/", 4, 60),
    ("/api/firesim/#day", 40, 86400),
    ("/api/heldout/predict", 3, 60),
    ("/api/query-corridor", 30, 60),
    ("/api/storm/point", 30, 60),
    ("/api/geocode", 30, 60),
    ("/api/", 1500, 60),
)


class RateLimiter:
    def __init__(self):
        self._hits: Dict[Tuple[str, str], Deque[float]] = {}
        self._site: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()
        self._last_sweep = time.monotonic()

    @staticmethod
    def _take(q: Deque[float], now: float, limit: int, window: int) -> Optional[int]:
        while q and now - q[0] >= window:
            q.popleft()
        if len(q) >= limit:
            return int(window - (now - q[0])) + 1
        q.append(now)
        return None

    def check(self, client: str, path: str) -> Optional[Tuple[int, str]]:
        """None if the request may proceed, else (seconds to wait, reason)."""
        if os.environ.get("HAZARDMAP_RATE_LIMIT", "1") == "0":
            return None
        now = time.monotonic()
        with self._lock:
            if now - self._last_sweep > 600:
                self._sweep(now)
            matched = False
            for prefix, limit, window in RULES:
                base = prefix.split("#")[0]
                if not path.startswith(base):
                    continue
                if matched and "#" not in prefix:
                    break  # only the first plain rule applies; "#day" rules add a daily limit to the rule above
                matched = True
                q = self._hits.setdefault((client, prefix), deque())
                wait = self._take(q, now, limit, window)
                if wait:
                    return wait, f"Too many requests ({limit} per {'day' if window == 86400 else f'{window} s'})."
            if path.startswith("/api/ai/chat"):
                cap = int(os.environ.get("HAZARDMAP_COPILOT_DAILY", "400"))
                wait = self._take(self._site.setdefault("copilot", deque()), now, cap, 86400)
                if wait:
                    return wait, "The AI Copilot has reached today's question limit for this site. Please try tomorrow."
        return None

    def _sweep(self, now: float):
        for key in [k for k, q in self._hits.items() if not q or now - q[-1] > 86400]:
            del self._hits[key]
        self._last_sweep = now


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def client_ip(peer: Optional[str], headers) -> str:
    """The visitor's IP. Behind the reverse proxy (peer on loopback) trust X-Real-IP, which the proxy sets from the
    real client address; a direct caller cannot spoof it because its own address is not loopback."""
    peer = peer or "unknown"
    if peer in LOOPBACK:
        real = headers.get("x-real-ip") or (headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if real:
            return real
    return peer
