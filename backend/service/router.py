"""
/service/v1: the hazard tools as a token-protected service API.

- GET  /service/v1/health          no token; {"status": "ok", "version": ...}
- GET  /service/v1/manifest        token; the tool list
- POST /service/v1/tools/{name}    token; run one tool, the body is its parameters

The token comes only from LAB_SERVICE_TOKEN. Without it, the token-protected routes answer 503 (never open).
These routes are not for the public: the public site does not forward /service/, and the per-IP limits of the
public /api/* do not apply here (the caller limits its own users).
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from backend.service import contract as C
from backend.service import tools as _tools  # noqa: F401  (registers the tools)

log = logging.getLogger("hazard.service")
if not log.handlers:   # uvicorn does not configure this logger: without this, info lines are dropped
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s hazard.service %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False
router = APIRouter(prefix="/service/v1")

HEAVY_LIMIT = 2                 # heavy tools running at once
MAX_BODY = 64 * 1024
_heavy = threading.BoundedSemaphore(HEAVY_LIMIT)
_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="tool")


def _error(code: str, message: str, status: Optional[int] = None, retry_after: Optional[int] = None) -> JSONResponse:
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    return JSONResponse({"ok": False, "error": {"code": code, "message": message}},
                        status_code=status or C.ToolError.STATUS.get(code, 500), headers=headers)


def _auth(request: Request) -> Optional[JSONResponse]:
    token = os.environ.get("LAB_SERVICE_TOKEN", "")
    if not token:
        return _error("not_configured", "The service token is not configured on this server.", 503)
    got = request.headers.get("authorization", "")
    scheme, _, value = got.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(value.strip().encode(), token.encode()):
        return _error("unauthorized", "Missing or wrong service token.", 401)
    return None


def site_url() -> str:
    return os.environ.get("HAZARDMAP_SITE_URL", "https://hazardmap.forgengi.org").rstrip("/")


def manifest() -> Dict[str, Any]:
    m = {"contract": C.CONTRACT, "service": C.SERVICE, "version": C.VERSION, "title": C.TITLE, "summary": C.SUMMARY,
         "site_url": site_url(), "tools": [t.manifest() for t in C.REGISTRY.values()]}
    assert not C.PARTNER_RE.search(json.dumps(m)), "partner data in the manifest"
    return m


@router.get("/health")
def health():
    return {"status": "ok", "version": C.VERSION}


@router.get("/manifest")
def get_manifest(request: Request):
    return _auth(request) or manifest()


def _run(t: C.Tool, args: Dict[str, Any]) -> Dict[str, Any]:
    r = t.fn(args)
    out = {"ok": True, "data": C.clean(r.data), "sources": C.clean(r.sources or [])}
    if r.brief is not None:
        out["brief"] = C.clean(r.brief)
    if r.notes:
        out["notes"] = r.notes
    # NaN and infinity become null; allow_nan=False makes anything left fail here, inside the executor
    text = json.dumps(C.finite(out), default=str, allow_nan=False)
    if C.PARTNER_RE.search(text):
        log.error("tool %s: result mentions partner data; refused", t.name)
        raise C.ToolError("internal", "The tool failed. The problem has been logged.")
    if len(text) > C.RESPONSE_LIMIT:
        log.error("tool %s: result of %d bytes is over the limit", t.name, len(text))
        raise C.ToolError("internal", "The result is too large. Narrow the request (smaller radius or limit).")
    return json.loads(text)  # plain JSON types only (dates and numpy numbers become strings or numbers)


@router.post("/tools/{name}")
async def run_tool(name: str, request: Request):
    t0 = time.monotonic()
    rid = request.headers.get("x-request-id", "-")[:64]
    resp = await _handle(name, request)
    log.info("tool=%s status=%s ms=%d request_id=%s", name if name in C.REGISTRY else "?", resp.status_code,
             (time.monotonic() - t0) * 1000, re.sub(r"[^A-Za-z0-9._:-]", "_", rid))
    return resp


async def _handle(name: str, request: Request) -> JSONResponse:
    denied = _auth(request)
    if denied:
        return denied
    t = C.REGISTRY.get(name)
    if t is None:
        return _error("unknown_tool", f"There is no tool named '{name[:40]}'.")
    raw = await request.body()
    if len(raw) > MAX_BODY:
        return _error("invalid_input", "The request body is larger than 64 KB.")
    try:
        body = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return _error("invalid_input", "The request body must be a JSON object of parameters.")
    try:
        args = C.check_input(t, body)
        return await _execute(t, args)
    except C.ToolError as e:
        return _error(e.code, e.message, e.status, e.retry_after)


async def _execute(t: C.Tool, args: Dict[str, Any]) -> JSONResponse:
    import asyncio
    heavy = t.cost == "heavy"
    if heavy and not _heavy.acquire(blocking=False):
        raise C.ToolError("busy", f"{HEAVY_LIMIT} heavy tasks are already running. Try again shortly.", retry_after=30)
    try:
        fut = _pool.submit(_run, t, args)
    except Exception:
        if heavy:
            _heavy.release()
        raise
    if heavy:  # the slot is held until the work really ends, even after a timeout answer
        fut.add_done_callback(lambda _f: _heavy.release())
    try:
        out = await asyncio.wait_for(asyncio.wrap_future(fut), timeout=t.timeout_s)
    except (asyncio.TimeoutError, FutureTimeout):
        raise C.ToolError("timeout", f"The tool did not finish within {t.timeout_s} s. Try a smaller request.")
    except C.ToolError:
        raise
    except Exception:  # noqa: BLE001
        log.exception("tool %s failed", t.name)
        raise C.ToolError("internal", "The tool failed. The problem has been logged.")
    return JSONResponse(out)
