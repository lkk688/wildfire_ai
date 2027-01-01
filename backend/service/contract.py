"""
Service API v1: tool registry, input checking, results and errors.

Each tool is registered once with @tool; the manifest (/service/v1/manifest) and the executor (/service/v1/tools/{name})
both read the same registry. Input schemas use a flat subset of JSON Schema (number, integer, string, boolean,
arrays of string or number; enum, minimum, maximum, default, minItems, maxItems; no extra parameters), so that a
client can generate command-line options from them.
"""

from __future__ import annotations

import datetime as dt
import math
import numbers
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

CONTRACT = 1
SERVICE = "hazard"
VERSION = "1.0.0"
TITLE = "California natural hazards"
SUMMARY = "Wildfire, storm and flood conditions in California from public data."

BRIEF_LIMIT = 20_000        # bytes of JSON the model sees (brief, or data when there is no brief)
RESPONSE_LIMIT = 2_000_000  # bytes of the whole response
MAX_TIMEOUT_S = 90

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
SCALARS = {"number", "integer", "string", "boolean"}
ALLOWED_KEYS = {"type", "description", "enum", "minimum", "maximum", "default", "items", "minItems", "maxItems"}


class ToolError(Exception):
    """An error the caller may see: a contract code and one plain English sentence."""

    STATUS = {"unknown_tool": 404, "invalid_input": 422, "no_result": 422, "busy": 429, "upstream_down": 502,
              "timeout": 504, "internal": 500}

    def __init__(self, code: str, message: str, retry_after: Optional[int] = None):
        super().__init__(message)
        self.code, self.message, self.retry_after = code, message, retry_after
        self.status = self.STATUS[code]


@dataclass
class ToolResult:
    data: Any
    sources: List[Dict[str, Any]] = field(default_factory=list)
    notes: Optional[str] = None
    brief: Any = None


@dataclass
class Tool:
    name: str
    summary: str
    description: str
    params: Dict[str, Dict[str, Any]]
    required: List[str]
    returns: str
    cost: str
    timeout_s: int
    fn: Callable[[Dict[str, Any]], ToolResult]

    def manifest(self) -> Dict[str, Any]:
        return {"name": self.name, "summary": self.summary, "description": self.description,
                "input": {"type": "object", "properties": self.params, "required": self.required,
                          "additionalProperties": False},
                "returns": self.returns, "cost": self.cost, "timeout_s": self.timeout_s}


REGISTRY: Dict[str, Tool] = {}


def tool(name: str, *, summary: str, description: str, returns: str, params: Optional[Dict[str, Dict]] = None,
         required: Optional[List[str]] = None, cost: str = "light", timeout_s: int = 30):
    """Register a tool. The schema is checked here, so a tool that breaks the contract fails at import."""
    params, required = params or {}, required or []
    assert NAME_RE.match(name), name
    assert cost in ("light", "heavy") and 0 < timeout_s <= MAX_TIMEOUT_S, name
    for k, p in params.items():
        assert set(p) <= ALLOWED_KEYS, (name, k, set(p) - ALLOWED_KEYS)
        t = p.get("type")
        assert t in SCALARS or (t == "array" and p.get("items", {}).get("type") in ("string", "number")), (name, k)
        assert p.get("description"), (name, k)
    assert set(required) <= set(params), name

    def deco(fn):
        REGISTRY[name] = Tool(name, summary, description, params, list(required), returns, cost, timeout_s, fn)
        return fn
    return deco


# ---------------------------------------------------------------------------------------------- input checking
def _type_ok(v: Any, t: str) -> bool:
    if t == "boolean":
        return isinstance(v, bool)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if t == "string":
        return isinstance(v, str)
    return False


def _check_value(name: str, v: Any, p: Dict) -> None:
    t = p["type"]
    if t == "array":
        if not isinstance(v, list):
            raise ToolError("invalid_input", f"'{name}' must be an array.")
        if "minItems" in p and len(v) < p["minItems"]:
            raise ToolError("invalid_input", f"'{name}' needs at least {p['minItems']} item(s).")
        if "maxItems" in p and len(v) > p["maxItems"]:
            raise ToolError("invalid_input", f"'{name}' takes at most {p['maxItems']} items.")
        for x in v:
            _check_value(f"{name}[]", x, p["items"])
        return
    if not _type_ok(v, t):
        raise ToolError("invalid_input", f"'{name}' must be a{'n' if t[0] in 'aeiou' else ''} {t}.")
    if "enum" in p and v not in p["enum"]:
        opts = ", ".join(map(str, p["enum"]))
        raise ToolError("invalid_input", f"'{name}' must be one of: {opts}.")
    if "minimum" in p and v < p["minimum"]:
        raise ToolError("invalid_input", f"'{name}' must be at least {p['minimum']}.")
    if "maximum" in p and v > p["maximum"]:
        raise ToolError("invalid_input", f"'{name}' must be at most {p['maximum']}.")


def check_input(t: Tool, body: Any) -> Dict[str, Any]:
    """Validated arguments with defaults filled in, or ToolError('invalid_input')."""
    if body is None:
        body = {}
    if not isinstance(body, dict):
        raise ToolError("invalid_input", "The request body must be a JSON object of parameters.")
    extra = sorted(set(body) - set(t.params))
    if extra:
        allowed = ", ".join(t.params) or "none"
        raise ToolError("invalid_input", f"Unknown parameter '{extra[0]}'. Parameters of {t.name}: {allowed}.")
    missing = [k for k in t.required if k not in body]
    if missing:
        raise ToolError("invalid_input", f"Missing required parameter '{missing[0]}'.")
    out = {}
    for k, p in t.params.items():
        if k in body:
            _check_value(k, body[k], p)
            out[k] = body[k]
        elif "default" in p:
            out[k] = p["default"]
    return out


# ---------------------------------------------------------------------------------------------- output hygiene
# Partner (Bellwether) data never leaves through this service, whatever modules are switched on. Tools do not ask
# for it; this pass is the second line: keys that name it are dropped, and a result that still mentions it is
# refused (the caller gets an internal error, the log gets the reason).
PARTNER_RE = re.compile(r"bellwether", re.I)

# Error texts from the sources can carry URLs, hosts and paths; the caller gets a plain sentence instead.
UNSAFE_RE = re.compile(r"https?://|[A-Za-z]:\\|/[\w.-]+/|\b\d{1,3}(\.\d{1,3}){3}\b|Traceback|Error\b|Exception\b|"
                       r"\bport\b|host=", re.I)
PLAIN_UNAVAILABLE = "Not available right now (the source did not respond)."


def plain(msg: Any) -> str:
    """A source's error text if it is already a plain sentence, otherwise a generic one."""
    s = str(msg or "").strip()
    return s if s and len(s) < 200 and not UNSAFE_RE.search(s) else PLAIN_UNAVAILABLE


def clean(x: Any) -> Any:
    """Drop partner keys; replace error texts from the sources with plain sentences."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if PARTNER_RE.search(str(k)):
                continue
            if isinstance(k, str) and (k == "error" or k.endswith("_error")) and isinstance(v, str):
                out[k] = plain(v)
            elif k == "errors" and isinstance(v, dict):
                out[k] = {ek: plain(ev) for ek, ev in v.items() if not PARTNER_RE.search(str(ek))}
            else:
                out[k] = clean(v)
        return out
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def finite(x: Any) -> Any:
    """NaN and infinity become None (JSON has no such numbers); dicts and lists are walked."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, numbers.Real) and not isinstance(x, (bool, int)):
        f = float(x)
        return f if math.isfinite(f) else None
    return x


def iso(v: Any) -> Optional[str]:
    """ISO 8601 with a time zone. Accepts '2027-01-01T11:30Z', datetimes and epoch seconds; None stays None."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return dt.datetime.fromtimestamp(v, dt.timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(v, dt.datetime):
        d = v if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
        return d.isoformat().replace("+00:00", "Z")
    s = str(v).strip()
    try:
        d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return s
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.isoformat().replace("+00:00", "Z")


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
