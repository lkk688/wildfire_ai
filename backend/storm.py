"""
Live storm hazards for the map and the agent: where it has rained, which rivers and tide gauges are near or above
flood stage, and where roads are flooded, closed or blocked. All sources are public and need no key.

  - Observed rainfall: NOAA MRMS multi-sensor QPE (radar + gauges, Pass 1, about 1 h behind), 1 km, accumulations over
    the past 1, 6, 24 and 72 h. Bucket noaa-mrms-pds on AWS. Cropped to California and drawn as map tiles here.
  - River and tide gauges: NWS National Water Prediction Service (api.water.noaa.gov/nwps), observed and forecast stage
    with the NWS flood category (action, minor, moderate, major).
  - Road incidents: CHP computer-aided-dispatch feed (media.chp.ca.gov/sa_xml/sa.xml). Only the incident type,
    location and time are passed on; the dispatch notes are used to classify "traffic hazard" incidents but never shown.
  - Coastal water levels: NOAA CO-OPS tide stations, observed level, storm surge and the coming high tides against the
    local coastal flood thresholds.
  - Caltrans: storm-related lane and road closures in effect, and chain controls (cwwp2.dot.ca.gov).
  - FEMA flood zones (NFHL): map tiles from zoom 9 and the zone at a point.
  - Post-fire debris-flow hazard (USGS) is in backend/debris_flow.py.
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from backend import live_sources as live
from backend.deployment import user_agent

UA = {"User-Agent": user_agent()}

# ----------------------------------------------------------------------------- observed rainfall (MRMS)
MRMS = "https://noaa-mrms-pds.s3.amazonaws.com"
RAIN_PRODUCTS = {1: "MultiSensor_QPE_01H_Pass1_00.00", 6: "MultiSensor_QPE_06H_Pass1_00.00",
                 24: "MultiSensor_QPE_24H_Pass1_00.00", 72: "MultiSensor_QPE_72H_Pass1_00.00"}
# California crop of the 0.01 deg CONUS grid (first point 54.995 N, 129.995 W, rows run south)
CA = (-124.6, 32.4, -114.0, 42.1)
_LAT0, _LON0, _D = 54.995, -129.995, 0.01
_R0, _R1 = int(round((_LAT0 - CA[3]) / _D)), int(round((_LAT0 - CA[1]) / _D)) + 1
_C0, _C1 = int(round((CA[0] - _LON0) / _D)), int(round((CA[2] - _LON0) / _D)) + 1
CROP_LAT0, CROP_LON0 = _LAT0 - _R0 * _D, _LON0 + _C0 * _D

# NWS-style rainfall colour classes (inches)
RAIN_CLASSES: List[Tuple[float, str]] = [
    (0.01, "#c6e8f7"), (0.10, "#7fc8ef"), (0.25, "#3b9be0"), (0.50, "#1f5fd1"), (1.00, "#2ca02c"),
    (2.00, "#f2d22e"), (3.00, "#f28e2b"), (5.00, "#d62728"), (8.00, "#b5179e"), (12.0, "#6a00a8")]

_rain: Dict[int, dict] = {}   # hours -> {"key", "valid_utc", "inches" (crop array), "checked"}


def _latest_key(product: str) -> Tuple[str, dt.datetime]:
    now = dt.datetime.now(dt.timezone.utc)
    for back in (0, 1):
        day = (now - dt.timedelta(days=back)).strftime("%Y%m%d")
        r = live._get(f"{MRMS}/", {"list-type": "2", "prefix": f"CONUS/{product}/{day}/"}, timeout=20, headers=UA)
        keys = re.findall(r"<Key>([^<]+\.grib2\.gz)</Key>", r.text)
        if keys:
            k = sorted(keys)[-1]
            t = dt.datetime.strptime(k.rsplit("_", 1)[-1][:15], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc)
            return k, t
    raise FileNotFoundError(f"no MRMS {product} files in the last two days")


def _decode_crop(buf: bytes) -> np.ndarray:
    import eccodes
    h = eccodes.codes_new_from_message(gzip.decompress(buf))
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        lat0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        lon0 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees") - 360
        if abs(lat0 - _LAT0) > 1e-3 or abs(lon0 - _LON0) > 1e-3 or (ni, nj) != (7000, 3500):
            raise ValueError(f"unexpected MRMS grid {ni}x{nj} from {lat0},{lon0}")
        v = eccodes.codes_get_values(h).reshape(nj, ni)[_R0:_R1, _C0:_C1].astype(np.float32)
    finally:
        eccodes.codes_release(h)
    v[v < 0] = np.nan  # -3 = no coverage, -1 = missing
    return v / 25.4  # mm -> inches


_rain_locks = {h: threading.Lock() for h in RAIN_PRODUCTS}
_bg_started = False
REFRESH_S = 300


def _refresh(hours: int) -> dict:
    cur = _rain.get(hours)
    try:
        key, valid = _latest_key(RAIN_PRODUCTS[hours])
        if not cur or cur["key"] != key:
            buf = live._get(f"{MRMS}/{key}", timeout=60, headers=UA).content
            cur = {"key": key, "valid_utc": valid.isoformat(timespec="minutes"), "inches": _decode_crop(buf)}
        cur = {**cur, "checked": time.time()}
        _rain[hours] = cur
        live.STATUS["noaa_mrms_qpe"] = {"ok": True, "checked_at": live._now_iso(), "error": None}
        return cur
    except Exception as e:  # noqa: BLE001
        live.STATUS["noaa_mrms_qpe"] = {"ok": False, "checked_at": live._now_iso(),
                                        "error": f"{type(e).__name__}: {str(e)[:200]}"}
        if cur:  # keep serving the last good grid; its valid time says how old it is
            return cur
        raise


def rain_grid(hours: int) -> dict:
    """Latest observed accumulation over the past `hours` (inches) on the California crop. Kept current by the
    background refresher (start_background); without it, refreshed on use every REFRESH_S seconds."""
    if hours not in RAIN_PRODUCTS:
        raise ValueError(f"hours must be one of {sorted(RAIN_PRODUCTS)}")
    cur = _rain.get(hours)
    if cur and (_bg_started or time.time() - cur["checked"] < REFRESH_S):
        return cur
    with _rain_locks[hours]:
        cur = _rain.get(hours)
        if cur and time.time() - cur["checked"] < REFRESH_S:
            return cur
        return _refresh(hours)


def start_background() -> None:
    """Download the four accumulations at start-up and check for new MRMS files every REFRESH_S seconds; also refresh
    the gauge, CHP, Caltrans and tide feeds."""
    global _bg_started
    if _bg_started:
        return
    _bg_started = True

    def loop():
        while True:
            for h in RAIN_PRODUCTS:
                try:
                    with _rain_locks[h]:
                        _refresh(h)
                except Exception:  # noqa: BLE001  (recorded in live.STATUS; retried next round)
                    pass
            # keep the slower feeds warm so the first map request does not wait for them
            for fn in (gauges, road_incidents, caltrans, tides):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(REFRESH_S)

    threading.Thread(target=loop, name="mrms-rain", daemon=True).start()


def rain_at(lat: float, lon: float) -> dict:
    out = {}
    for h in RAIN_PRODUCTS:
        try:
            g = rain_grid(h)
            r, c = int(round((CROP_LAT0 - lat) / _D)), int(round((lon - CROP_LON0) / _D))
            a = g["inches"]
            v = float(a[r, c]) if 0 <= r < a.shape[0] and 0 <= c < a.shape[1] else float("nan")
            out[f"{h}h"] = None if math.isnan(v) else round(v, 2)
            out["valid_utc"] = g["valid_utc"]
        except Exception as e:  # noqa: BLE001
            out[f"{h}h"] = None
            out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


_LUT = None


def _lut() -> Tuple[np.ndarray, np.ndarray]:
    global _LUT
    if _LUT is None:
        edges = np.array([t for t, _ in RAIN_CLASSES], dtype=np.float32)
        cols = np.zeros((len(RAIN_CLASSES) + 1, 4), np.uint8)
        for k, (_, hx) in enumerate(RAIN_CLASSES):
            cols[k + 1] = [int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16), 205]
        _LUT = (edges, cols)
    return _LUT


@lru_cache(maxsize=4096)
def _tile_png(hours: int, key: str, z: int, x: int, y: int) -> Optional[bytes]:
    from PIL import Image
    a = _rain[hours]["inches"]
    n = 2 ** z
    px = (x + (np.arange(256) + 0.5) / 256) / n * 360 - 180
    py = y + (np.arange(256) + 0.5) / 256
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * py / n))))
    r = np.rint((CROP_LAT0 - lat) / _D).astype(int)
    c = np.rint((px - CROP_LON0) / _D).astype(int)
    rok, cok = (r >= 0) & (r < a.shape[0]), (c >= 0) & (c < a.shape[1])
    if not rok.any() or not cok.any():
        return None
    v = a[np.clip(r, 0, a.shape[0] - 1)[:, None], np.clip(c, 0, a.shape[1] - 1)[None, :]]
    v = np.where(rok[:, None] & cok[None, :], v, np.nan)
    edges, cols = _lut()
    idx = np.searchsorted(edges, np.nan_to_num(v, nan=-1), side="right")  # 0 = below 0.01 in (clear)
    rgba = cols[idx]
    if not rgba[..., 3].any():
        return None
    b = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(b, "PNG", optimize=False)
    return b.getvalue()


def rain_tile(hours: int, z: int, x: int, y: int) -> Optional[bytes]:
    g = rain_grid(hours)
    return _tile_png(hours, g["key"], z, x, y)


def rain_info() -> dict:
    out = {"classes_in": [[t, c] for t, c in RAIN_CLASSES], "products": {},
           "source": "NOAA MRMS multi-sensor QPE (radar + rain gauges), Pass 1, 1 km; NOAA Open Data on AWS"}
    for h in RAIN_PRODUCTS:
        try:
            g = rain_grid(h)
            a = g["inches"]
            out["products"][f"{h}h"] = {"valid_utc": g["valid_utc"], "max_in_ca": round(float(np.nanmax(a)), 2)}
        except Exception as e:  # noqa: BLE001
            out["products"][f"{h}h"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
    return out


# ----------------------------------------------------------------------------- river and tide gauges (NWS NWPS)
NWPS = "https://api.water.noaa.gov/nwps/v1/gauges"
FLOOD_RANK = {"major": 4, "moderate": 3, "minor": 2, "action": 1, "no_flooding": 0}
FLOOD_COLOR = {"major": "#b5179e", "moderate": "#d62728", "minor": "#f28e2b", "action": "#f2d22e",
               "no_flooding": "#2ca02c", "unknown": "#94a3b8"}


def _cat(c: Optional[str]) -> str:
    return c if c in FLOOD_RANK else "unknown"


def _num(v) -> Optional[float]:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v <= -998 else v


@live.cached("nws_nwps_gauges", ttl=600, stale_max=6 * 3600)
def gauges() -> dict:
    """California river and tide gauges with their observed and forecast flood category."""
    d = live._get(NWPS, {"bbox.xmin": CA[0], "bbox.ymin": CA[1], "bbox.xmax": CA[2], "bbox.ymax": CA[3],
                         "srid": "EPSG_4326"}, timeout=45, headers=UA).json()
    feats = []
    for g in d.get("gauges", []):
        st = g.get("status") or {}
        ob, fc = st.get("observed") or {}, st.get("forecast") or {}
        oc, fcat = _cat(ob.get("floodCategory")), _cat(fc.get("floodCategory"))
        worst = max((oc, fcat), key=lambda c: FLOOD_RANK.get(c, -1))
        if g.get("latitude") is None or g.get("longitude") is None:
            continue
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [g["longitude"], g["latitude"]]},
                      "properties": {
                          "lid": g.get("lid"), "name": g.get("name"), "state": (g.get("state") or {}).get("abbreviation"),
                          "observed_stage": _num(ob.get("primary")), "stage_unit": ob.get("primaryUnit") or "",
                          "observed_flow": _num(ob.get("secondary")), "flow_unit": ob.get("secondaryUnit") or "",
                          "observed_category": oc, "observed_time": ob.get("validTime"),
                          "forecast_stage": _num(fc.get("primary")), "forecast_category": fcat,
                          "forecast_time": fc.get("validTime") if _num(fc.get("primary")) is not None else None,
                          "worst_category": worst, "color": FLOOD_COLOR[worst], "rank": FLOOD_RANK.get(worst, -1),
                          "url": f"https://water.noaa.gov/gauges/{g.get('lid')}"}})
    feats.sort(key=lambda f: f["properties"]["rank"])  # flooding gauges drawn on top
    counts: Dict[str, int] = {}
    for f in feats:
        counts[f["properties"]["worst_category"]] = counts.get(f["properties"]["worst_category"], 0) + 1
    return {"type": "FeatureCollection", "features": feats, "counts": counts, "fetched_utc": live._now_iso(),
            "source": "NWS National Water Prediction Service (api.water.noaa.gov/nwps); flood categories from local NWS offices"}


# ----------------------------------------------------------------------------- road incidents (CHP)
CHP = "https://media.chp.ca.gov/sa_xml/sa.xml"
PT = ZoneInfo("America/Los_Angeles")
ROAD_KINDS = {  # kind: (label, colour)
    "flood": ("Roadway flooding", "#1f5fd1"),
    "closure": ("Road closed", "#d62728"),
    "slide": ("Mud / rock slide", "#8c564b"),
    "tree": ("Tree or wires down", "#2ca02c"),
    "hazard": ("Other traffic hazard", "#f28e2b"),
    "weather": ("Wind / snow / chains / road conditions", "#7f7f7f"),
}
_TREE = re.compile(r"\b(TREE|TREES|LIMB|BRANCH|WIRE|WIRES|POLE|POWER\s*LINE)\b")
_WATER = re.compile(r"\b(FLOOD|FLOODED|FLOODING|STANDING WATER|WATER ON|PONDING)\b")
_SLIDE = re.compile(r"\b(MUD|ROCK|ROCKS|SLIDE|LANDSLIDE|BOULDER)\b")


def _kind(log_type: str, notes: str) -> Optional[str]:
    t = log_type.upper()
    if t.startswith("FLOOD"):
        return "flood"
    if t.startswith("CLOSURE"):
        return "closure"
    if t.startswith("SLIDE"):
        return "slide"
    if t.startswith(("WIND", "SNOW", "CHAINS", "1013", "ESCORT FOR ROAD")):
        return "weather"
    if t.startswith("1125-"):
        n = notes.upper()
        if _WATER.search(n):
            return "flood"
        if _SLIDE.search(n):
            return "slide"
        if _TREE.search(n):
            return "tree"
        return "hazard"
    return None


def _unq(s: Optional[str]) -> str:
    return (s or "").strip().strip('"').strip()


@live.cached("chp_incidents", ttl=120, stale_max=3600)
def road_incidents() -> dict:
    """Storm-related CHP incidents statewide: flooding, closures, slides, trees or wires down, other hazards."""
    root = ET.fromstring(live._get(CHP, timeout=30, headers=UA).content)
    feats = []
    for log in root.iter("Log"):
        lt = _unq(log.findtext("LogType"))
        notes = " ".join(_unq(d.findtext("IncidentDetail")) for d in log.iter("details"))
        kind = _kind(lt, notes)
        if not kind:
            continue
        m = re.match(r"(\d+):(\d+)", _unq(log.findtext("LATLON")))
        if not m:
            continue
        lat, lon = int(m.group(1)) / 1e6, -int(m.group(2)) / 1e6
        if not (CA[1] <= lat <= CA[3] and CA[0] <= lon <= CA[2]):
            continue
        try:
            t = dt.datetime.strptime(" ".join(_unq(log.findtext("LogTime")).split()), "%b %d %Y %I:%M%p").replace(tzinfo=PT)
            when = t.astimezone(dt.timezone.utc).isoformat(timespec="minutes")
        except ValueError:
            when = None
        label, color = ROAD_KINDS[kind]
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                      "properties": {"id": log.get("ID"), "kind": kind, "label": label, "color": color,
                                     "chp_type": lt, "location": _unq(log.findtext("Location")),
                                     "location_desc": _unq(log.findtext("LocationDesc")),
                                     "area": _unq(log.findtext("Area")), "time_utc": when}})
    counts: Dict[str, int] = {}
    for f in feats:
        counts[f["properties"]["kind"]] = counts.get(f["properties"]["kind"], 0) + 1
    return {"type": "FeatureCollection", "features": feats, "counts": counts, "fetched_utc": live._now_iso(),
            "kinds": {k: {"label": v[0], "color": v[1]} for k, v in ROAD_KINDS.items()},
            "source": "California Highway Patrol live incident feed (media.chp.ca.gov); state highways and freeways only"}


# ----------------------------------------------------------------------------- coastal water levels (NOAA CO-OPS)
COOPS = "https://api.tidesandcurrents.noaa.gov"
_COOPS_APP = "natural-hazards-map"


def _coops(params: dict) -> dict:
    q = {**params, "datum": "MLLW", "units": "english", "time_zone": "gmt", "format": "json", "application": _COOPS_APP}
    for k in range(3):  # the API answers 504 when busy; a short pause usually clears it
        try:
            d = live._get(f"{COOPS}/api/prod/datagetter", q, timeout=20, headers=UA).json()
            break
        except Exception as e:  # noqa: BLE001
            if k == 2 or not any(c in str(e) for c in ("502", "503", "504", "Timeout", "timed out")):
                raise
            time.sleep(1.5 * (k + 1))
    if "error" in d:
        raise ValueError(d["error"].get("message", "CO-OPS error"))
    return d


@live.cached("noaa_coops_meta", ttl=86400, stale_max=14 * 86400)
def _tide_stations() -> List[dict]:
    """California water-level stations with flood thresholds converted to feet above MLLW."""
    from concurrent.futures import ThreadPoolExecutor
    st = live._get(f"{COOPS}/mdapi/prod/webapi/stations.json", {"type": "waterlevels"}, timeout=45, headers=UA).json()
    ca = [s for s in st.get("stations", []) if s.get("state") == "CA"]

    def meta(s):
        base = f"{COOPS}/mdapi/prod/webapi/stations/{s['id']}"
        try:
            fl = live._get(f"{base}/floodlevels.json", timeout=30, headers=UA).json()
            dat = {d["name"]: d["value"] for d in
                   live._get(f"{base}/datums.json", timeout=30, headers=UA).json().get("datums", [])}
        except Exception:  # noqa: BLE001  some stations have no flood levels or datums published
            fl, dat = {}, {}
        mllw = dat.get("MLLW")
        thr, src = {}, {}
        for lvl in ("minor", "moderate", "major"):
            for org in ("nws", "nos"):  # NWS thresholds are the ones its coastal flood products use
                v = fl.get(f"{org}_{lvl}")
                if v is not None and mllw is not None:
                    thr[lvl], src[lvl] = round(v - mllw, 2), org.upper()
                    break
        return {"id": s["id"], "name": s["name"], "lat": float(s["lat"]), "lon": float(s["lng"]),
                "thresholds_ft_mllw": thr, "threshold_source": src}

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(meta, ca))


def _tide_cat(level: Optional[float], thr: dict) -> str:
    if level is None or not thr:
        return "unknown"
    for lvl in ("major", "moderate", "minor"):
        if lvl in thr and level >= thr[lvl]:
            return lvl
    return "no_flooding"


_pred_cache: Dict[str, tuple] = {}  # station -> (fetched, [(time, ft)] every 6 min, [(time, ft)] high tides)


def _predictions(sid: str):
    """Tide predictions (they do not change) for the next three days, fetched at most every 6 h per station."""
    c = _pred_cache.get(sid)
    if c and time.time() - c[0] < 6 * 3600:
        return c[1], c[2]
    t0 = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=3)).strftime("%Y%m%d %H:%M")
    ts = lambda x: dt.datetime.strptime(x["t"], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)  # noqa: E731
    six = [(ts(x), round(float(x["v"]), 2)) for x in
           _coops({"station": sid, "product": "predictions", "interval": "6", "begin_date": t0, "range": 76})["predictions"]]
    hl = [(ts(x), round(float(x["v"]), 2)) for x in
          _coops({"station": sid, "product": "predictions", "interval": "hilo", "begin_date": t0, "range": 76})["predictions"]
          if x.get("type") == "H"]
    _pred_cache[sid] = (time.time(), six, hl)
    return six, hl


_tides_lock = threading.Lock()


@live.cached("noaa_coops_tides", ttl=360, stale_max=6 * 3600)
def tides() -> dict:
    """Observed water level, storm surge (observed minus predicted tide) and the coming high tides at California
    NOAA tide stations, compared with the local coastal flood thresholds."""
    from concurrent.futures import ThreadPoolExecutor
    now = dt.datetime.now(dt.timezone.utc)

    def one(s):
        p = {"id": s["id"], "name": s["name"], "thresholds_ft_mllw": s["thresholds_ft_mllw"],
             "threshold_source": s["threshold_source"],
             "url": f"https://tidesandcurrents.noaa.gov/waterlevels.html?id={s['id']}"}
        try:
            six, highs = _predictions(s["id"])
        except Exception as e:  # noqa: BLE001
            six, highs = [], []
            p["pred_error"] = f"{type(e).__name__}: {str(e)[:100]}"
        try:
            obs = [x for x in _coops({"station": s["id"], "product": "water_level", "range": 3})["data"]
                   if x.get("v") not in (None, "")]
            ob = obs[-1]
            t_ob = dt.datetime.strptime(ob["t"], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
            p["observed_ft"], p["observed_time"] = round(float(ob["v"]), 2), t_ob.isoformat(timespec="minutes")
            near = min(six, key=lambda x: abs(x[0] - t_ob)) if six else None
            if near and abs(near[0] - t_ob) <= dt.timedelta(minutes=10):
                p["predicted_ft"] = near[1]
                fresh = (now - t_ob) < dt.timedelta(hours=2)
                p["surge_ft"] = round(p["observed_ft"] - near[1], 2) if fresh else None
            else:
                p["surge_ft"] = None
        except Exception as e:  # noqa: BLE001
            p["observed_ft"], p["surge_ft"], p["obs_error"] = None, None, f"{type(e).__name__}: {str(e)[:100]}"
        up = [h for h in highs if now <= h[0] <= now + dt.timedelta(hours=48)]
        surge = max(p.get("surge_ft") or 0.0, 0.0)  # a negative surge is not counted on
        hs = [{"time": t.isoformat(timespec="minutes"), "tide_ft": v, "with_surge_ft": round(v + surge, 2)} for t, v in up]
        p["next_high"] = hs[0] if hs else None
        p["max_high_48h"] = max(hs, key=lambda h: h["with_surge_ft"]) if hs else None
        thr = s["thresholds_ft_mllw"]
        p["observed_category"] = _tide_cat(p.get("observed_ft"), thr)
        p["forecast_category"] = _tide_cat((p.get("max_high_48h") or {}).get("with_surge_ft"), thr)
        p["worst_category"] = max((p["observed_category"], p["forecast_category"]), key=lambda c: FLOOD_RANK.get(c, -1))
        p["rank"], p["color"] = FLOOD_RANK.get(p["worst_category"], -1), FLOOD_COLOR[p["worst_category"]]
        if thr.get("minor") is not None and p.get("max_high_48h"):
            p["margin_to_minor_ft"] = round(thr["minor"] - p["max_high_48h"]["with_surge_ft"], 2)
        return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]}, "properties": p}

    with _tides_lock, ThreadPoolExecutor(4) as ex:
        feats = list(ex.map(one, _tide_stations()))
    if not any(f["properties"].get("observed_ft") is not None for f in feats):
        raise RuntimeError("no CO-OPS observations returned")
    feats.sort(key=lambda f: f["properties"]["rank"])
    return {"type": "FeatureCollection", "features": feats, "fetched_utc": live._now_iso(),
            "note": "Levels in feet above mean lower low water (MLLW). The coming high tides add the current storm surge "
                    "(observed minus predicted, if positive), assuming it persists; waves and wind set-up are not included.",
            "source": "NOAA CO-OPS Tides & Currents (observed water level, tide predictions, NWS/NOS flood thresholds)"}


# ----------------------------------------------------------------------------- Caltrans closures and chain controls
CWWP = "https://cwwp2.dot.ca.gov/data"
_STORM_WORK = re.compile(r"FLOOD|STORM|SLIDE|SLIP|WASH|MUD|ROCK|TREE|WINTER|SNOW|WEATHER|EMERGENCY|POWER LINE|DEBRIS",
                         re.I)
CHAIN = {  # Caltrans status code: (label, colour)
    "R-1": ("R-1: chains required (snow tires excepted)", "#f2d22e"),
    "R-2": ("R-2: chains required (4WD with snow tires excepted)", "#f28e2b"),
    "R-3": ("R-3: chains required on all vehicles", "#d62728"),
    "RC": ("Road closed", "#7f1d1d"),
    "HT": ("Traffic held at checkpoint", "#7f1d1d"),
    "VS": ("Vehicle screening for chains", "#6b7280"), "TS": ("Trucks screened for chains", "#6b7280"),
    "MAX": ("Maximum chain requirement for trucks", "#6b7280"), "TTA": ("Truck-trailers turned around", "#6b7280"),
}


def _cwwp(d: int, kind: str) -> Optional[list]:
    import json as _json
    url = f"{CWWP}/d{d}/{kind}/{kind}StatusD{d:02d}.json"
    try:
        r = live._get(url, timeout=60, headers=UA)
    except Exception as e:  # noqa: BLE001  some districts publish no chain-control file
        if "500" in str(e) or "404" in str(e):
            return None
        raise
    try:
        return _json.loads(r.content)["data"]
    except UnicodeDecodeError:
        return _json.loads(r.content.decode("latin-1"))["data"]


def _f(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@live.cached("caltrans_lcs_cc", ttl=300, stale_max=3 * 3600)
def caltrans() -> dict:
    """Storm-related Caltrans lane and road closures in effect now, and chain controls in effect, statewide."""
    from concurrent.futures import ThreadPoolExecutor
    now = time.time()
    with ThreadPoolExecutor(12) as ex:
        lcs = list(ex.map(lambda d: _cwwp(d, "lcs"), range(1, 13)))
        cc = list(ex.map(lambda d: _cwwp(d, "cc"), range(1, 13)))
    if not any(lcs):
        raise RuntimeError("no Caltrans closure data returned")
    feats, seen = [], set()
    for items in lcs:
        for x in items or []:
            c, loc = x["lcs"]["closure"], x["lcs"]["location"]
            work = c.get("typeOfWork") or ""
            if not _STORM_WORK.search(work):
                continue
            t = c["closureTimestamp"]
            s, e = _f(t.get("closureStartEpoch")) or 0, _f(t.get("closureEndEpoch")) or 0
            indefinite = t.get("isClosureEndIndefinite") == "true"
            if c["code1022"]["isCode1022"] == "true" or c["code1098"]["isCode1098"] == "true":
                continue  # cancelled or already reopened
            in_place = c["code1097"]["isCode1097"] == "true"
            if not (in_place or (s <= now and (indefinite or e >= now))):
                continue
            b, en = loc["begin"], loc["end"]
            la, lo = _f(b.get("beginLatitude")), _f(b.get("beginLongitude"))
            if la is None or lo is None or not (CA[1] <= la <= CA[3] and CA[0] <= lo <= CA[2]):
                continue
            ela, elo = _f(en.get("endLatitude")), _f(en.get("endLongitude"))
            full = (c.get("typeOfClosure") or "").lower() == "full"
            key = (b.get("beginRoute"), b.get("beginLocationName"), en.get("endLocationName"), work,
                   c.get("typeOfClosure"), loc.get("travelFlowDirection"))
            if key in seen:  # the same closure is sometimes logged twice
                continue
            seen.add(key)
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lo, la]}, "properties": {
                "type": "closure", "kind": "full" if full else "partial",
                "label": ("Full closure: " if full else f"{c.get('typeOfClosure')}: ") + work,
                "color": "#7f1d1d" if full else "#ea580c", "work": work, "closure_type": c.get("typeOfClosure"),
                "route": b.get("beginRoute"), "direction": loc.get("travelFlowDirection"),
                "from": ", ".join(v for v in (b.get("beginLocationName"), b.get("beginNearbyPlace")) if v),
                "to": ", ".join(v for v in (en.get("endLocationName"), en.get("endNearbyPlace")) if v),
                "county": b.get("beginCounty"), "lanes_closed": c.get("lanesClosed"),
                "lanes_total": c.get("totalExistingLanes"), "confirmed_in_place": in_place,
                "start_utc": dt.datetime.fromtimestamp(s, dt.timezone.utc).isoformat(timespec="minutes") if s else None,
                "end_utc": None if indefinite or not e else dt.datetime.fromtimestamp(e, dt.timezone.utc).isoformat(timespec="minutes"),
                "end_lat": ela if ela and abs(ela - la) < 0.5 else None,
                "end_lon": elo if elo and abs(elo - lo) < 0.5 else None}})
    for items in cc:
        for x in items or []:
            c = x["cc"]
            sd = c.get("statusData") or {}
            code = (sd.get("status") or "").strip().upper()
            code = "RC" if code == "ROAD CLOSED" else code
            if code not in CHAIN or c.get("inService") == "false":
                continue
            loc = c["location"]
            la, lo = _f(loc.get("latitude")), _f(loc.get("longitude"))
            if la is None or lo is None:
                continue
            ts = sd.get("statusTimestamp") or {}
            try:
                when = dt.datetime.strptime(f"{ts.get('statusDate')} {ts.get('statusTime')}", "%Y-%m-%d %H:%M:%S") \
                    .replace(tzinfo=PT).astimezone(dt.timezone.utc).isoformat(timespec="minutes")
            except ValueError:
                when = None
            label, color = CHAIN[code]
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lo, la]}, "properties": {
                "type": "chain", "kind": code, "label": label, "color": color, "route": loc.get("route"),
                "direction": loc.get("direction"), "from": ", ".join(v for v in (loc.get("locationName"),
                                                                                 loc.get("nearbyPlace")) if v),
                "county": loc.get("county"), "elevation_ft": loc.get("elevation"),
                "description": (sd.get("statusDescription") or "")[:400], "start_utc": when}})
    counts: Dict[str, int] = {}
    for f in feats:
        k = f["properties"]["kind"]
        counts[k] = counts.get(k, 0) + 1
    return {"type": "FeatureCollection", "features": feats, "counts": counts, "fetched_utc": live._now_iso(),
            "source": "Caltrans CWWP2 lane closure system and chain control feeds (cwwp2.dot.ca.gov); storm-related "
                      "closures in effect now (flooding, storm damage, slides, trees, winter closures, emergency work)"}


# ----------------------------------------------------------------------------- FEMA flood zones (NFHL)
FEMA = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"
FEMA_MIN_Z, FEMA_MAX_Z = 9, 17
_FEMA_CACHE = Path(__file__).resolve().parent / "cache" / "fema_nfhl"
_fema_sem = threading.Semaphore(6)
FEMA_ZONES = [  # legend, in FEMA's own colours
    ("1% annual chance (100-year floodplain)", "#00e6ff"), ("Regulatory floodway", "#ff0000"),
    ("0.2% annual chance (500-year)", "#ff8000"), ("Undetermined flood hazard", "#f2e673"),
    ("Levee-related (reduced or undetermined)", "#000000")]


def fema_tile(z: int, x: int, y: int) -> Optional[bytes]:
    """FEMA flood hazard zones as a 256 px Web Mercator tile, cached on disk for 30 days.

    FEMA only draws the zones at large scales (1:36,000 and closer); a lower request dpi makes smaller-scale tiles
    count as that scale, so the zones show from zoom 9 (dpi 2 there; a first request takes a few seconds)."""
    if not FEMA_MIN_Z <= z <= FEMA_MAX_Z:
        return None
    p = _FEMA_CACHE / str(z) / str(x) / f"{y}.png"
    e = p.with_suffix(".empty")
    for f in (p, e):
        if f.exists() and time.time() - f.stat().st_mtime < 30 * 86400:
            return _fema_contrast(p.read_bytes(), z) if f is p else None
    o = 20037508.342789244
    s = 2 * o / 2 ** z
    bbox = f"{-o + x * s},{o - (y + 1) * s},{-o + (x + 1) * s},{o - y * s}"
    scale96 = 559082264.028 / 2 ** z
    dpi = max(1, min(96, int(96 * 30000 / scale96)))
    with _fema_sem:
        r = live._get(f"{FEMA}/export", {"bbox": bbox, "bboxSR": 3857, "imageSR": 3857, "size": "256,256", "dpi": dpi,
                                         "format": "png32", "transparent": "true", "layers": "show:28", "f": "image"},
                      timeout=60, headers=UA)
    if not r.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError("FEMA export did not return an image")
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))
    p.parent.mkdir(parents=True, exist_ok=True)
    if not a[..., 3].any():
        e.touch()
        return None
    p.write_bytes(r.content)
    return _fema_contrast(r.content, z)


def _fema_contrast(png: bytes, z: int) -> bytes:
    """FEMA draws the zones at about 30% opacity; at county scale (zoom 11 and out) they vanish over the rain layer,
    so make them more opaque there."""
    if z >= 12:
        return png
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).copy()
    a[..., 3] = np.minimum(255, a[..., 3].astype(np.uint16) * 5 // 2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _fema_label(zone: str, sub: str) -> str:
    sub_u = (sub or "").upper()
    if "FLOODWAY" in sub_u:
        return "Regulatory floodway inside the 1% annual chance floodplain (highest flood hazard)"
    if zone.startswith("V"):
        return "Coastal high-hazard area: 1% annual chance flood with waves"
    if zone.startswith("A"):
        return "1% annual chance floodplain (100-year): Special Flood Hazard Area"
    if zone == "X" and "0.2" in sub_u:
        return "0.2% annual chance flood (500-year) or shallow 1% flooding"
    if zone == "X" and "LEVEE" in sub_u:
        return "Area with reduced flood hazard due to a levee"
    if zone == "X":
        return "Minimal flood hazard"
    if zone == "D":
        return "Undetermined flood hazard"
    return zone


@lru_cache(maxsize=2048)
def _fema_zone(lat4: float, lon4: float) -> dict:
    d = live._get(f"{FEMA}/28/query", {"geometry": f"{lon4},{lat4}", "geometryType": "esriGeometryPoint", "inSR": 4326,
                                       "spatialRel": "esriSpatialRelIntersects", "returnGeometry": "false", "f": "json",
                                       "outFields": "FLD_ZONE,ZONE_SUBTY,SFHA_TF,STATIC_BFE,DEPTH"},
                  timeout=30, headers=UA).json()
    if "error" in d:
        raise RuntimeError(str(d["error"])[:150])
    fs = d.get("features") or []
    if not fs:
        return {"zone": None, "label": "No FEMA flood map at this point"}
    a = fs[0]["attributes"]
    z, sub = a.get("FLD_ZONE") or "", a.get("ZONE_SUBTY") or ""
    bfe = a.get("STATIC_BFE")
    return {"zone": z, "subtype": sub.title() if sub else None, "sfha": a.get("SFHA_TF") == "T",
            "label": _fema_label(z, sub), "base_flood_elevation_ft": bfe if bfe and bfe > -9000 else None,
            "url": f"https://msc.fema.gov/portal/search?AddressQuery={lat4}%2C{lon4}"}


def fema_zone_at(lat: float, lon: float) -> dict:
    """FEMA flood zone at a point (effective NFHL)."""
    out = _fema_zone(round(lat, 4), round(lon, 4))
    live.STATUS["fema_nfhl"] = {"ok": True, "checked_at": live._now_iso(), "error": None}
    return out


# ----------------------------------------------------------------------------- point summary
def _km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2 +
         math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


_point_pool = None


def point_summary(lat: float, lon: float, radius_km: float = 10.0, part_timeout: float = 12.0) -> dict:
    """Storm hazards at and around a point: observed rainfall, NWS alerts in effect, nearby gauges near or above flood
    stage (and the nearest gauges), CHP road incidents, Caltrans closures and chain controls, nearby tide stations,
    the FEMA flood zone and the post-fire debris-flow basin. Parts run in parallel; a part that does not answer
    within part_timeout seconds is reported as unavailable instead of holding up the rest."""
    from concurrent.futures import ThreadPoolExecutor
    global _point_pool
    if _point_pool is None:
        _point_pool = ThreadPoolExecutor(16, thread_name_prefix="storm-point")

    def near(fc, km_max):
        for f in fc["features"]:
            lo, la = f["geometry"]["coordinates"]
            d = _km(lat, lon, la, lo)
            if d <= km_max:
                yield f["properties"], round(d, 1)

    def p_gauges():
        gs = [{**{k: p[k] for k in ("lid", "name", "observed_stage", "stage_unit", "observed_category",
                                    "observed_time", "forecast_stage", "forecast_category", "forecast_time",
                                    "worst_category", "url")}, "km": d} for p, d in near(gauges(), 1e9)]
        gs.sort(key=lambda g: g["km"])
        return {"gauges_flooding_nearby": [g for g in gs if g["km"] <= 3 * radius_km
                                           and FLOOD_RANK.get(g["worst_category"], -1) >= 1],
                "nearest_gauges": [g for g in gs if g["worst_category"] != "unknown"][:3]}

    def p_roads():
        rs = [{k: p[k] for k in ("label", "kind", "location", "area", "time_utc")} | {"km": d}
              for p, d in near(road_incidents(), radius_km)]
        return {"road_incidents_nearby": sorted(rs, key=lambda r: r["km"])}

    def p_caltrans():
        cs = [{k: p.get(k) for k in ("type", "kind", "label", "route", "from", "to", "start_utc", "end_utc")} | {"km": d}
              for p, d in near(caltrans(), 2 * radius_km)]
        return {"caltrans_nearby": sorted(cs, key=lambda r: r["km"])}

    def p_tides():
        ts = [{k: p.get(k) for k in ("name", "observed_ft", "observed_time", "surge_ft", "next_high", "max_high_48h",
                                     "thresholds_ft_mllw", "worst_category", "margin_to_minor_ft", "url")} | {"km": d}
              for p, d in near(tides(), 40)]
        return {"tide_stations_nearby": sorted(ts, key=lambda r: r["km"])[:2]}

    def p_fema():
        try:
            return {"fema_flood_zone": fema_zone_at(lat, lon)}
        except Exception as e:
            live.STATUS["fema_nfhl"] = {"ok": False, "checked_at": live._now_iso(),
                                        "error": f"{type(e).__name__}: {str(e)[:200]}"}
            raise

    def p_debris():
        from backend import debris_flow
        return {"debris_flow": debris_flow.at_point(lat, lon)}

    parts = {"rain": lambda: {"rain_in": rain_at(lat, lon)}, "alerts": lambda: {"alerts": live.nws_alerts(lat, lon)},
             "gauges": p_gauges, "roads": p_roads, "caltrans": p_caltrans, "tides": p_tides, "fema": p_fema,
             "debris_flow": p_debris}
    futs = {k: _point_pool.submit(fn) for k, fn in parts.items()}
    out: dict = {"lat": lat, "lng": lon, "radius_km": radius_km}
    deadline = time.time() + part_timeout
    for k, f in futs.items():
        try:
            out.update(f.result(timeout=max(0.1, deadline - time.time())))
        except TimeoutError:
            out[f"{k}_error"] = f"no answer within {part_timeout:.0f} s (still loading; try again shortly)"
        except Exception as e:  # noqa: BLE001
            out[f"{k}_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    out.setdefault("rain_in", {})
    out["sources"] = ["NOAA MRMS QPE", "NWS alerts (api.weather.gov)", "NWS NWPS gauges", "CHP live incidents",
                      "Caltrans closures and chain controls", "NOAA CO-OPS tides", "FEMA NFHL flood zones",
                      "USGS post-fire debris-flow assessments"]
    return out
