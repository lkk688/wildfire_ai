#!/usr/bin/env bash
# After a deploy: is the hazard map working? Read-only, finishes within 3 minutes, exit 0 = pass.
# Environment: API_URL (the backend, internal), SITE_URL (the public site), LAB_SERVICE_TOKEN (the service's own).
# Never prints the token.
set -uo pipefail
export API_URL="${API_URL:-http://127.0.0.1:8000}" SITE_URL="${SITE_URL:-http://localhost:3000}"
exec timeout 170 python3 -I - <<'PY'
import json, os, sys, time, urllib.error, urllib.request

API, SITE = os.environ["API_URL"].rstrip("/"), os.environ["SITE_URL"].rstrip("/")
TOKEN = os.environ.get("LAB_SERVICE_TOKEN", "")
MIN_LAYERS = 49
TOOLS = {"weather", "fuel_moisture", "location_report", "active_fires", "layers", "layer_values", "layer_features",
         "fire_weather_history", "fire_spread", "storm_hazards", "home_hardening"}
ORINDA = {"lat": 37.8772, "lng": -122.1797}
failed = []


def req(url, body=None, auth=False, timeout=30):
    """(status, parsed JSON or raw bytes, seconds)"""
    h = {"Content-Type": "application/json", "X-Request-Id": "check-sh"}
    if auth:
        h["Authorization"] = f"Bearer {TOKEN}"
    data = json.dumps(body).encode() if body is not None else None
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout) as r:
            raw, code = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read(), e.code
    except Exception as e:  # noqa: BLE001 - a check reports every failure the same way
        return 0, f"{type(e).__name__}: {e}", time.monotonic() - t0
    try:
        return code, json.loads(raw), time.monotonic() - t0
    except ValueError:
        return code, raw, time.monotonic() - t0


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failed.append(name)


# 1. website and backend
code, _, s = req(f"{SITE}/", timeout=20)
check("site opens", code == 200, f"HTTP {code}, {s:.1f} s")
code, body, _ = req(f"{API}/api/health", timeout=20)
mods = body.get("modules", []) if isinstance(body, dict) else []
check("backend healthy, map module on", code == 200 and "map" in mods, f"HTTP {code}, modules {mods}")

# 2. every data layer built
code, body, _ = req(f"{API}/api/geodata/catalog", timeout=30)
layers = body.get("layers", []) if isinstance(body, dict) else []
missing = [l.get("id") for l in layers if not l.get("available")]
check(f"data layers available (at least {MIN_LAYERS})", code == 200 and len(layers) >= MIN_LAYERS and not missing,
      f"{len(layers) - len(missing)}/{len(layers)} available" + (f", missing {missing}" if missing else ""))

# 3. a map tile from the largest vector layer near Orinda (z12) draws
code, body, s = req(f"{API}/api/geodata/tiles/fhsz/12/657/1581.png", timeout=30)
check("fire hazard zone tile draws", code == 200 and isinstance(body, bytes) and body[:4] == b"\x89PNG", f"HTTP {code}, {s:.1f} s")

# 4. the service's tool list
if not TOKEN:
    check("LAB_SERVICE_TOKEN set", False, "not in the environment")
    print(f"\n{len(failed)} check(s) failed: {', '.join(failed)}")
    sys.exit(1)
code, body, _ = req(f"{API}/service/v1/manifest", auth=True, timeout=20)
names = {t.get("name") for t in body.get("tools", [])} if isinstance(body, dict) else set()
check("tool list complete", code == 200 and names == TOOLS,
      f"HTTP {code}, {len(names)} tools" + (f", missing {sorted(TOOLS - names)}" if TOOLS - names else "")
      + (f", extra {sorted(names - TOOLS)}" if names - TOOLS else ""))
params = [p for t in body.get("tools", []) for p in (t.get("input", {}).get("properties") or {})] if isinstance(body, dict) else []
check("no tool parameter named help", "help" not in params)


# 5. a few tools give results (California points; fire_spread with 1 hour in the Berkeley hills)
def tool(name, args, expect, timeout=60):
    code, body, s = req(f"{API}/service/v1/tools/{name}", args, auth=True, timeout=timeout)
    data = body.get("data") if isinstance(body, dict) and body.get("ok") else None
    err = body.get("error", {}).get("message", "") if isinstance(body, dict) and isinstance(body.get("error"), dict) else body
    ok = code == 200 and data is not None and bool(expect(data))
    check(f"tool {name}", ok, f"HTTP {code}, {s:.1f} s" + ("" if ok else f": {str(err)[:160]}"))


tool("weather", ORINDA, lambda d: d)
tool("location_report", ORINDA, lambda d: d)
tool("layer_values", {**ORINDA, "layers": ["fuel_model", "slope", "burn_probability", "fhsz", "fw_wind_p90"]},
     lambda d: d, timeout=60)
tool("layer_features", {**ORINDA, "layer": "fire_history", "radius_m": 5000, "limit": 5}, lambda d: d)
tool("storm_hazards", {"lat": 37.4266, "lng": -121.9745, "radius_km": 10}, lambda d: d)
tool("fire_spread", {"lat": 37.88, "lng": -122.20, "hours": 1},
     lambda d: (d.get("isochrones") or {}).get("features") and d.get("burned_area_ha", 0) > 0, timeout=90)

# 6. the service is not public
code, _, _ = req(f"{SITE}/service/v1/manifest", timeout=20)
check("service not reachable on the public site", code in (403, 404), f"HTTP {code}")

print(f"\n{len(failed)} check(s) failed: {', '.join(failed)}" if failed else "\nall checks passed")
sys.exit(1 if failed else 0)
PY
