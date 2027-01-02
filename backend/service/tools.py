"""
The hazard tools offered under /service/v1. Each tool is one stateless, read-only call that uses
the same sources as the public map. Partner data and the vision and copilot modules are not offered here.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, List, Optional

import requests

from backend import live_sources as live
from backend.service.contract import ToolError, ToolResult, iso, now_iso, plain, tool

# ---------------------------------------------------------------------------------------------- shared pieces
CA = (-124.6, 32.3, -114.0, 42.2)  # California with a small margin: min_lng, min_lat, max_lng, max_lat

LAT = {"type": "number", "minimum": -90, "maximum": 90, "description": "Latitude, degrees (WGS84)."}
LNG = {"type": "number", "minimum": -180, "maximum": 180, "description": "Longitude, degrees (WGS84)."}

SRC = {
    "hrrr": ("NOAA HRRR", "https://registry.opendata.aws/noaa-hrrr-pds/"),
    "open_meteo": ("NOAA HRRR via Open-Meteo", "https://open-meteo.com/"),
    "nws": ("National Weather Service alerts", "https://api.weather.gov/"),
    "cdec": ("CDEC RAWS stations (California Department of Water Resources)", "https://cdec.water.ca.gov/"),
    "wrc": ("USDA Forest Service, Wildfire Risk to Communities", "https://wildfirerisk.org/"),
    "fhsz": ("CAL FIRE Fire Hazard Severity Zones", "https://www.fire.ca.gov/"),
    "worldcover": ("ESA WorldCover 2021", "https://esa-worldcover.org/"),
    "frap": ("CAL FIRE FRAP fire perimeters", "https://www.fire.ca.gov/"),
    "buildings": ("Microsoft US Building Footprints", "https://github.com/microsoft/USBuildingFootprints"),
    "landfire": ("LANDFIRE (USGS / USFS)", "https://landfire.gov/"),
    "wfigs": ("NIFC WFIGS current perimeters", "https://data-nifc.opendata.arcgis.com/"),
    "calfire_inc": ("CAL FIRE incidents", "https://www.fire.ca.gov/incidents"),
    "firms": ("NASA FIRMS VIIRS 375 m", "https://firms.modaps.eosdis.nasa.gov/"),
    "gridmet": ("gridMET daily weather 2000-2025", "https://www.climatologylab.org/gridmet.html"),
    "cdi": ("California Department of Insurance, Safer from Wildfires", "https://www.insurance.ca.gov/"),
    "calfire_ds": ("CAL FIRE defensible space and home hardening", "https://www.readyforwildfire.org/"),
}


def source(key: str, time: Any = None, **extra) -> Dict[str, Any]:
    name, url = SRC[key]
    return {"name": name, "url": url, "time": iso(time), **extra}


def in_california(lat: float, lng: float) -> None:
    if not (CA[1] <= lat <= CA[3] and CA[0] <= lng <= CA[2]):
        raise ToolError("no_result", "The point is outside California; this service covers California only.")


def upstream(name: str, fn: Callable, *a, **kw):
    """Run a call to an outside source; if the source is down, a 502 with a plain sentence naming it."""
    try:
        return fn(*a, **kw)
    except ToolError:
        raise
    except (requests.RequestException, ConnectionError, TimeoutError, OSError) as e:
        raise ToolError("upstream_down", f"{name} is not responding. Try again in a few minutes.") from e


def km_between(lat1, lng1, lat2, lng2) -> float:
    dx = (lng2 - lng1) * 111.32 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, (lat2 - lat1) * 110.574)


def box(lat: float, lng: float, radius_km: float):
    dlat = radius_km / 110.574
    dlng = radius_km / (111.32 * max(math.cos(math.radians(lat)), 0.1))
    return (lng - dlng, lat - dlat, lng + dlng, lat + dlat)


def parts(jobs: Dict[str, Callable], timeout: float):
    """Run independent source calls at once. Returns (results, unavailable) with a plain sentence per failure."""
    res, bad = {}, {}
    ex = ThreadPoolExecutor(max_workers=len(jobs))
    futs = {k: ex.submit(fn) for k, fn in jobs.items()}
    wait(futs.values(), timeout=timeout)
    for k, f in futs.items():
        if not f.done():
            res[k], bad[k] = None, f"No answer within {timeout:.0f} s."
            continue
        try:
            res[k] = f.result()
        except ToolError as e:
            res[k], bad[k] = None, e.message
        except Exception as e:  # noqa: BLE001
            res[k], bad[k] = None, plain(str(e))
    ex.shutdown(wait=False)
    return res, bad


def _size(x) -> int:
    return len(json.dumps(x, default=str))


def shorten(data: Dict[str, Any], lists: List[str], keep: int = 20) -> Optional[Dict[str, Any]]:
    """A brief for the model when data is over 20 KB: the named lists cut to their first items, with totals."""
    if _size(data) <= 20_000:
        return None
    b = dict(data)
    for k in lists:
        v = b.get(k)
        if isinstance(v, list) and len(v) > keep:
            b[k] = v[:keep]
            b[f"{k}_total"] = len(v)
            b[f"{k}_note"] = f"first {keep} of {len(v)}; the full list is in data"
    return b


def _gis():
    from backend.services import GISDataService
    return GISDataService()


def _pst(s: Optional[str]) -> Optional[str]:
    """CDEC times are Pacific Standard Time all year ('2027-01-01 03:00')."""
    if not s:
        return None
    try:
        d = dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone(dt.timedelta(hours=-8)))
    except ValueError:
        return None
    return d.isoformat()


# ---------------------------------------------------------------------------------------------- weather
def _weather(lat: float, lng: float) -> Dict[str, Any]:
    w = upstream("The weather model (NOAA HRRR)", _gis().get_weather, lat, lng)
    return w


def _shape_weather(w: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "temp_f": w.get("temperature_f"), "humidity_pct": w.get("relative_humidity_pct"),
        "wind_mph": w.get("wind_speed_mph"), "gust_mph": w.get("wind_gust_mph"),
        "wind_from_deg": w.get("wind_direction_deg"), "wind_from": w.get("wind_direction_cardinal"),
        "precip_in_per_h": w.get("precip_in_per_h"), "cloud_pct": w.get("cloud_pct"),
        "valid_time": iso(w.get("valid_time_utc")), "model_run": iso(w.get("model_run_utc")),
        "grid_point": {"lat": w.get("grid_lat"), "lng": w.get("grid_lon")},
        "alerts": [{"event": a.get("event"), "severity": a.get("severity"), "headline": a.get("headline"),
                    "onset": iso(a.get("onset")), "ends": iso(a.get("ends"))} for a in w.get("alerts") or []],
        "alerts_available": "alerts_error" not in w,
        "red_flag_warning": bool(w.get("red_flag_warning")),
    }


def _weather_sources(w: Dict[str, Any]) -> List[Dict[str, Any]]:
    key = "open_meteo" if "Open-Meteo" in str(w.get("source", "")) else "hrrr"
    out = [source(key, w.get("model_run_utc") or w.get("valid_time_utc"))]
    if "alerts_error" not in w:
        out.append(source("nws", now_iso()))
    return out


@tool("weather", summary="Current weather and NWS alerts at a point in California.",
      description="Current temperature, relative humidity, wind speed, gusts and wind direction at a point in "
                  "California from the NOAA HRRR 3 km model for the current hour, plus the National Weather Service "
                  "alerts in effect there (for example Red Flag, Flood or High Wind warnings). Values are a model "
                  "grid cell, not a station reading.",
      params={"lat": LAT, "lng": LNG}, required=["lat", "lng"],
      returns="temp_f, humidity_pct, wind_mph, gust_mph, wind_from_deg, wind_from, precip_in_per_h, cloud_pct, "
              "valid_time, model_run, alerts[] (event, severity, headline, onset, ends), red_flag_warning.",
      timeout_s=30)
def weather(a):
    in_california(a["lat"], a["lng"])
    w = _weather(a["lat"], a["lng"])
    notes = "HRRR 3 km model values for the hour, not a station reading."
    if "alerts_error" in w:
        notes += " NWS alerts could not be retrieved; alerts is empty for that reason, not because none are in effect."
    return ToolResult(_shape_weather(w), _weather_sources(w), notes)


# ---------------------------------------------------------------------------------------------- fuel moisture
READINGS = ("fuel_moisture_10h_pct", "air_temp_f", "rel_humidity_pct", "wind_speed_mph", "wind_dir_deg",
            "wind_gust_mph")


def _stations(lat: float, lng: float, radius_km: float, limit: int = 20) -> List[Dict[str, Any]]:
    fc = upstream("CDEC (RAWS fuel moisture stations)", live.fuel_moisture, box(lat, lng, radius_km))
    rows = []
    for f in fc.get("features", []):
        slng, slat = f["geometry"]["coordinates"][:2]
        d = km_between(lat, lng, slat, slng)
        if d > radius_km:
            continue
        p = f.get("properties", {})
        times = [_pst(p.get(f"{k}_time_pst")) for k in READINGS if p.get(f"{k}_time_pst")]
        rows.append({"station_id": p.get("station_id"), "name": p.get("station_name"), "county": p.get("county"),
                     "operator": p.get("operator"), "elevation_ft": _num(p.get("elevation_ft")),
                     "lat": slat, "lng": slng, "distance_km": round(d, 1),
                     **{k: p.get(k) for k in READINGS}, "time": max((t for t in times if t), default=None)})
    rows.sort(key=lambda r: r["distance_km"])
    return rows[:limit]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@tool("fuel_moisture", summary="Latest readings of RAWS fuel-moisture stations near a point.",
      description="Latest hourly readings from California RAWS weather stations (CDEC) within radius_km of a point, "
                  "nearest first: 10-hour dead fuel stick moisture (%), air temperature, relative humidity and wind. "
                  "Low 10-hour fuel moisture (under about 8 %) means fine dead fuels ignite and burn easily. Station "
                  "coverage is sparse in cities.",
      params={"lat": LAT, "lng": LNG,
              "radius_km": {"type": "number", "minimum": 1, "maximum": 150, "default": 50,
                            "description": "Search radius in km around the point."}},
      required=["lat", "lng"],
      returns="stations[] nearest first (station_id, name, county, lat, lng, distance_km, fuel_moisture_10h_pct, "
              "air_temp_f, rel_humidity_pct, wind_speed_mph, wind_dir_deg, wind_gust_mph, time).",
      timeout_s=30)
def fuel_moisture(a):
    in_california(a["lat"], a["lng"])
    st = _stations(a["lat"], a["lng"], a["radius_km"])
    latest = max((s["time"] for s in st if s["time"]), default=None)
    notes = None if st else f"No RAWS station is reporting within {a['radius_km']:g} km of this point."
    return ToolResult({"stations": st}, [source("cdec", latest)] if st else [source("cdec")], notes)


# ---------------------------------------------------------------------------------------------- location report
@tool("location_report", summary="Wildfire-relevant facts about one location from several public sources.",
      description="A summary of one location in California: current HRRR weather and NWS alerts, USDA annual burn "
                  "probability, CAL FIRE Fire Hazard Severity Zone, ESA WorldCover land cover around the point, past "
                  "CAL FIRE fire perimeters that include it, Microsoft building footprints within radius_m, the "
                  "terrain slope mix and the nearest RAWS fuel-moisture reading. Each part comes from its own source; "
                  "a part that does not answer is listed in unavailable and the rest is still returned.",
      params={"lat": LAT, "lng": LNG,
              "radius_m": {"type": "number", "minimum": 5, "maximum": 500, "default": 40,
                           "description": "Radius in metres for buildings and land cover (land cover uses at least 50)."}},
      required=["lat", "lng"],
      returns="weather{...}, usda_burn_probability{annual_burn_probability, pct_per_year, one_in_n_years}, "
              "fhsz{zone, responsibility_area}, land_cover{at_point, within_radius_pct}, past_fires[], "
              "buildings{count, footprint_area_m2, nearest_m}, slope_share_pct{lt15, 15_30, 30_50, ge50}, "
              "nearest_fuel_station{...}, unavailable{part: reason}.",
      timeout_s=30)
def location_report(a):
    lat, lng, r = a["lat"], a["lng"], a["radius_m"]
    in_california(lat, lng)

    def nearest():
        st = _stations(lat, lng, 60, limit=5)
        return next((s for s in st if s.get("fuel_moisture_10h_pct") is not None), None)

    jobs = {
        "weather": lambda: _weather(lat, lng),
        "usda_burn_probability": lambda: upstream("USDA Wildfire Risk to Communities", live.wrc_bp_at, lat, lng),
        "fhsz": lambda: upstream("CAL FIRE FHSZ", live.fhsz_at, lat, lng),
        "land_cover": lambda: upstream("ESA WorldCover", live.land_cover_around, lat, lng, max(r, 50.0)),
        "past_fires": lambda: upstream("CAL FIRE fire perimeters", live.historic_fires_at, lat, lng),
        "buildings": lambda: upstream("Microsoft building footprints", live.buildings_within, lat, lng, r),
        "slope_share_pct": lambda: upstream("LANDFIRE slope", live.slope_at, lat, lng),
        "nearest_fuel_station": nearest,
    }
    res, bad = parts(jobs, timeout=20)
    if len(bad) == len(jobs):
        raise ToolError("upstream_down", "None of the sources for this report answered. Try again in a few minutes.")
    w = res.pop("weather")
    data = {"lat": lat, "lng": lng, "radius_m": r, "weather": _shape_weather(w) if w else None, **res,
            "unavailable": bad}
    if isinstance(data.get("buildings"), dict) and data["buildings"].get("nearest_m") is not None:
        data["buildings"] = {**data["buildings"], "nearest_m": round(data["buildings"]["nearest_m"], 1)}
    srcs = _weather_sources(w) if w else []
    for k, key in (("usda_burn_probability", "wrc"), ("fhsz", "fhsz"), ("land_cover", "worldcover"),
                   ("past_fires", "frap"), ("buildings", "buildings"), ("slope_share_pct", "landfire")):
        if k not in bad:
            srcs.append(source(key))
    if data.get("nearest_fuel_station"):
        srcs.append(source("cdec", data["nearest_fuel_station"].get("time")))
    notes = "USDA burn probability describes the landscape as of the end of 2020."
    if bad:
        notes += " Unavailable parts: " + ", ".join(bad) + "."
    return ToolResult(data, srcs, notes)


# ---------------------------------------------------------------------------------------------- active fires
def _poly_km(geom: Dict, lat: float, lng: float) -> Optional[float]:
    from shapely.geometry import Point, shape
    try:
        g = shape(geom)
    except Exception:  # noqa: BLE001
        return None
    k = math.cos(math.radians(lat))
    # distance in a local equirectangular frame (km)
    from shapely.affinity import scale
    gs = scale(g, xfact=111.32 * k, yfact=110.574, origin=(0, 0))
    return round(gs.distance(Point(lng * 111.32 * k, lat * 110.574)), 1)


@tool("active_fires", summary="Active wildfires now: incidents, perimeters and satellite detections.",
      description="Wildfires burning now in California: CAL FIRE incidents, NIFC WFIGS current fire perimeters and "
                  "NASA FIRMS VIIRS satellite heat detections from the last 24 hours. Give lat, lng and radius_km "
                  "for fires near a point (nearest first), or leave out lat and lng for all of California. "
                  "Satellite detections include some non-fire heat sources such as industrial sites.",
      params={"lat": LAT, "lng": LNG,
              "radius_km": {"type": "number", "minimum": 1, "maximum": 500, "default": 50,
                            "description": "Search radius in km; used only with lat and lng."}},
      returns="scope, incidents[] (name, county, location, acres, percent_contained, started, updated, lat, lng, distance_km), "
              "perimeters[] (name, acres, percent_contained, discovered, updated, distance_km), "
              "satellite_detections{count_24h, items[] (lat, lng, acquired, frp_mw, confidence, distance_km)}.",
      timeout_s=45)
def active_fires(a):
    lat, lng = a.get("lat"), a.get("lng")
    if (lat is None) != (lng is None):
        raise ToolError("invalid_input", "Give both 'lat' and 'lng', or neither for all of California.")
    point = lat is not None
    if point:
        in_california(lat, lng)
    rad = a["radius_km"]
    bbox = box(lat, lng, rad) if point else live.CA_BBOX
    res, bad = parts({
        "incidents": lambda: upstream("CAL FIRE incidents", live.calfire_incidents, live.CA_BBOX),
        "perimeters": lambda: upstream("NIFC WFIGS", live.current_perimeters, live.CA_BBOX),
        "firms": lambda: upstream("NASA FIRMS", live.firms_hotspots, bbox),
    }, timeout=40)
    if len(bad) == 3:
        raise ToolError("upstream_down", "The active-fire sources are not responding. Try again in a few minutes.")

    def near(rows):
        if point:
            rows = [r for r in rows if r["distance_km"] is not None and r["distance_km"] <= rad]
            rows.sort(key=lambda r: r["distance_km"])
        return rows

    inc = []
    for f in (res["incidents"] or {}).get("features", []):
        p, c = f.get("properties", {}), (f.get("geometry") or {}).get("coordinates") or [None, None]
        row = {"name": p.get("name"), "county": p.get("county"), "location": p.get("location"),
               "acres": p.get("acres"), "percent_contained": p.get("percent_contained"),
               "started": iso(p.get("started")), "updated": iso(p.get("updated")), "url": p.get("url"),
               "lat": c[1], "lng": c[0],
               "distance_km": round(km_between(lat, lng, c[1], c[0]), 1) if point and c[0] is not None else None}
        inc.append(row)
    per = []
    for f in (res["perimeters"] or {}).get("features", []):
        p = f.get("properties", {})
        per.append({"name": p.get("name"), "acres": p.get("acres"), "percent_contained": p.get("percent_contained"),
                    "discovered": iso(p.get("discovered")), "updated": iso(p.get("perimeter_updated")),
                    "type": p.get("type"),
                    "distance_km": _poly_km(f["geometry"], lat, lng) if point and f.get("geometry") else None})
    det = []
    for f in (res["firms"] or {}).get("features", []):
        p, c = f.get("properties", {}), f["geometry"]["coordinates"]
        det.append({"lat": c[1], "lng": c[0], "acquired": iso(p.get("acquired_utc")), "frp_mw": p.get("frp_mw"),
                    "confidence": p.get("confidence"), "sensor": p.get("sensor"),
                    "distance_km": round(km_between(lat, lng, c[1], c[0]), 1) if point else None})
    inc, per, det = near(inc), near(per), near(det)
    if not point:
        det.sort(key=lambda r: -(r["frp_mw"] or 0))
    data = {"scope": f"within {rad:g} km of {lat:.4f}, {lng:.4f}" if point else "California",
            "incidents": inc[:200], "perimeters": per[:200],
            "satellite_detections": {"count_24h": len(det), "items": det[:100]}, "unavailable": bad}
    srcs = [source(k, now_iso()) for k, part in (("calfire_inc", "incidents"), ("wfigs", "perimeters"),
                                                 ("firms", "firms")) if part not in bad]
    brief = shorten(data, ["incidents", "perimeters"])
    if brief:
        brief["satellite_detections"] = {"count_24h": len(det), "items": det[:20]}
    notes = "Satellite detections are strongest first when the scope is California." if not point else None
    if bad:
        notes = ((notes + " ") if notes else "") + "Unavailable parts: " + ", ".join(bad) + "."
    return ToolResult(data, srcs, notes, brief)


# ---------------------------------------------------------------------------------------------- data layers
def _catalog():
    from backend import geodata
    return geodata.catalog()


def _groups() -> List[str]:
    from backend.geodata.catalog import RASTERS, VECTOR_LAYERS
    seen = []
    for spec in list(RASTERS.values()) + list(VECTOR_LAYERS.values()):
        g = spec.get("group")
        if g and g not in seen:
            seen.append(g)
    return seen


def _layer_ids():
    from backend.geodata.catalog import RASTERS, VECTOR_LAYERS
    return list(RASTERS), list(VECTOR_LAYERS)


RASTER_IDS, VECTOR_IDS = _layer_ids()
KEEP = ("id", "title", "group", "type", "units", "source", "date", "res", "licence", "available")


@tool("layers", summary="List the statewide California data layers (ids, units, sources).",
      description="The statewide California data layers held by this service: LANDFIRE fuels and terrain (30 m), "
                  "USFS Wildfire Risk to Communities hazard (burn probability, flame length, exposure), gridMET "
                  "fire-weather climatology 2000-2025, imagery and vegetation indices, CAL FIRE hazard zones and "
                  "fire history, ignition points, fuel treatments and building footprints. Gives each layer's id, "
                  "title, units, source, date and licence; the ids are the input of layer_values and layer_features.",
      params={"group": {"type": "string", "enum": _groups(), "description": "Only layers of this group."}},
      returns="layers[] (id, title, group, type raster|vector, units, source, date, res, licence, available).",
      timeout_s=15)
def layers(a):
    g = a.get("group")
    rows = [{k: l.get(k) for k in KEEP} for l in _catalog() if not g or l.get("group") == g]
    return ToolResult({"layers": rows}, [], "Layer ids are stable; available=false means the data is not on this server.")


def _layer_sources(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for part in ("rasters", "vectors"):
        for v in (d.get(part) or {}).values():
            if isinstance(v, dict) and v.get("source") and v["source"] not in seen:
                seen.add(v["source"])
                out.append({"name": v["source"], "url": None, "time": None, "edition": v.get("date")})
    return out


@tool("layer_values", summary="Values of the California data layers at a point or within a radius.",
      description="Values of the statewide data layers at one point, or summary statistics within radius_m of it "
                  "(mean, percentiles, class shares; counts and nearest features for vector layers). Covers fuel "
                  "model, canopy, slope, burn probability, flame length, exposure, land cover, vegetation indices, "
                  "fire-weather climatology, hazard zones, past fires, ignitions, fuel treatments and buildings. "
                  "Layer ids are those listed by the layers tool; without layers, all layers except aerial imagery are "
                  "returned. The first query of a new area can take up to a minute while tiles are fetched from their sources.",
      params={"lat": LAT, "lng": LNG,
              "radius_m": {"type": "number", "minimum": 10, "maximum": 5000,
                           "description": "Radius in metres for area statistics; leave out for the value at the point."},
              "layers": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 60,
                         "description": "Layer ids from the layers tool."}},
      required=["lat", "lng"],
      returns="rasters{id: {title, units, value | mean, p10, median, p90, max, class_share}}, "
              "vectors{id: {...}}, fire_weather_wind_rose.",
      timeout_s=90)
def layer_values(a):
    from backend import geodata
    lat, lng = a["lat"], a["lng"]
    in_california(lat, lng)
    ls = a.get("layers")
    if ls:
        unknown = [x for x in ls if x not in RASTER_IDS and x not in VECTOR_IDS]
        if unknown:
            raise ToolError("invalid_input", f"Unknown layer id '{unknown[0]}'. Use the layers tool for the ids.")
    if a.get("radius_m"):
        d = upstream("A data-layer source", geodata.area, lng, lat, radius_m=float(a["radius_m"]), layers=ls)
    else:
        d = upstream("A data-layer source", geodata.point, lng, lat, layers=ls)
    brief = None
    if _size(d) > 20_000:  # drop the descriptive fields the model does not need
        drop = {"source", "licence", "date", "title"}
        brief = {k: ({lid: {kk: vv for kk, vv in v.items() if kk not in drop} if isinstance(v, dict) else v
                      for lid, v in d[k].items()} if k in ("rasters", "vectors") and isinstance(d.get(k), dict) else d[k])
                 for k in d}
    return ToolResult(d, _layer_sources(d), "Dataset editions are given per source (edition).", brief)


BUILDINGS_MAX_RADIUS_M = 5000   # footprints are dense: a 20 km radius in a city is hundreds of thousands


@tool("layer_features", summary="Vector features near a point: ignitions, past fires, treatments, buildings.",
      description="Features of one vector data layer within radius_m of a point, nearest first, with their "
                  "attributes (no geometry): 'ignitions' (wildfire origins since 1992 with cause and size), "
                  "'fire_history' (CAL FIRE perimeters since 1950), 'fhsz' (hazard zones), 'treatments_calfire', "
                  "'treatments_rx', 'treatments_calvtp', 'treatments_federal' (fuel treatments) or 'buildings' "
                  "(radius_m at most 5000 for buildings).",
      params={"lat": LAT, "lng": LNG,
              "layer": {"type": "string", "enum": VECTOR_IDS, "description": "Vector layer id."},
              "radius_m": {"type": "number", "minimum": 10, "maximum": 20000, "default": 2000,
                           "description": "Search radius in metres (at most 5000 for buildings)."},
              "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50,
                        "description": "Most features to return, nearest first."}},
      required=["lat", "lng", "layer"],
      returns="layer, title, total (within the radius), returned, features[] (attributes, distance_m), source, date.",
      timeout_s=60)
def layer_features(a):
    from backend import geodata
    in_california(a["lat"], a["lng"])
    if a["layer"] == "buildings" and float(a["radius_m"]) > BUILDINGS_MAX_RADIUS_M:
        raise ToolError("invalid_input", f"radius_m is at most {BUILDINGS_MAX_RADIUS_M} for buildings "
                                         "(footprints are dense); use a smaller radius.")
    d = upstream("A data-layer source", geodata.features, a["layer"], lon=a["lng"], lat=a["lat"],
                 radius_m=float(a["radius_m"]), limit=int(a["limit"]))
    srcs = [{"name": d.get("source"), "url": None, "time": None, "edition": d.get("date")}] if d.get("source") else []
    return ToolResult(d, srcs, None, shorten(d, ["features"]))


@tool("fire_weather_history", summary="Fire-weather climatology 2000-2025 at a point (gridMET).",
      description="How often and in what conditions fire weather occurs at a point: from the 4 km gridMET cell, "
                  "2000-2025, the number of fire-weather days per year and per month (energy release component at or "
                  "above the cell's 90th percentile), the wind-direction mix on those days and the 10 worst days "
                  "with wind, minimum humidity and 100-hour fuel moisture. It describes seasonal danger and gives "
                  "realistic wind scenarios for fire_spread.",
      params={"lat": LAT, "lng": LNG}, required=["lat", "lng"],
      returns="cell{lat, lng}, years, erc_p90_threshold, fire_weather_days_per_year, "
              "fire_weather_days_per_year_by_month{1..12}, wind_rose_on_fire_weather_days{N..NW}, "
              "top_erc_days[] (date, erc, wind_mean_m_s, wind_from_deg, rh_min_pct, fm100_pct).",
      timeout_s=60)
def fire_weather_history(a):
    from backend.geodata.query import fire_weather
    in_california(a["lat"], a["lng"])
    d = upstream("gridMET", fire_weather, a["lng"], a["lat"])
    if not d:
        raise ToolError("no_result", "There is no gridMET fire-weather record for this point (for example over water).")
    d = dict(d)
    if isinstance(d.get("cell"), dict) and "lon" in d["cell"]:
        d["cell"] = {"lat": d["cell"]["lat"], "lng": d["cell"]["lon"]}
    d.pop("source", None)
    return ToolResult(d, [source("gridmet", None, edition="2000-2025")],
                      "Climatology of past days, not a forecast.")


# ---------------------------------------------------------------------------------------------- fire spread
@tool("fire_spread", summary="Simulate one fire from an ignition point for a few hours (planning scenario).",
      description="Simulates one wildfire from an ignition point on 30 m LANDFIRE fuels: Rothermel surface spread, "
                  "crown fire, terrain and a uniform wind, without spotting or suppression. Returns burned area per "
                  "hour, flame length, crown-fire share and buildings exposed. Weather not given defaults to the "
                  "point's fire-weather-day conditions (gridMET 2000-2025). A planning scenario, not a forecast of a "
                  "real fire.",
      params={"lat": LAT, "lng": LNG,
              "hours": {"type": "number", "minimum": 0.5, "maximum": 12, "default": 6,
                        "description": "Burning time in hours."},
              "wind_ms": {"type": "number", "minimum": 0, "maximum": 40,
                          "description": "10-m wind speed in m/s."},
              "wind_from_deg": {"type": "number", "minimum": 0, "maximum": 360,
                                "description": "Direction the wind blows from, degrees clockwise from north."},
              "rh_min": {"type": "number", "minimum": 1, "maximum": 100,
                         "description": "Minimum relative humidity, %."},
              "fm100": {"type": "number", "minimum": 1, "maximum": 40,
                        "description": "100-hour dead fuel moisture, %."}},
      required=["lat", "lng"],
      returns="ignition{lat, lng}, weather{wind_ms_10m, wind_from_deg, rh_min_pct, fm100_pct, defaults_used_for}, "
              "hours, burned_area_ha, flame_length_m, crown_fire_share, buildings_exposed, "
              "hourly[] (hours, area_ha); data also has isochrones (GeoJSON perimeter per hour).",
      cost="heavy", timeout_s=90)
def fire_spread(a):
    from backend.firesim import api as fa
    in_california(a["lat"], a["lng"])
    kw = {k: float(a[k]) for k in ("hours", "wind_ms", "wind_from_deg", "rh_min", "fm100") if a.get(k) is not None}
    try:
        r = upstream("A fuel or weather data source", fa.simulate, float(a["lat"]), float(a["lng"]), **kw)
    except fa.NoWeatherRecord as e:
        raise ToolError("no_result", f"No fire could be simulated here: {e}") from e
    if not r.get("success"):
        raise ToolError("no_result", f"No fire could be simulated here: {plain(r.get('error'))}")
    r = {k: v for k, v in r.items() if k != "success"}
    iso_fc = r.get("isochrones") or {}
    hourly = [{kk: vv for kk, vv in (f.get("properties") or {}).items()} for f in iso_fc.get("features", [])]
    srcs_raw = r.pop("sources", None)
    srcs = [{"name": k, "url": None, "time": None, "edition": str(v)} for k, v in (srcs_raw or {}).items()] \
        if isinstance(srcs_raw, dict) else []
    brief = {k: v for k, v in r.items() if k != "isochrones"} | {"hourly": hourly}
    r["hourly"] = hourly
    return ToolResult(r, srcs, "Planning scenario, not a forecast: uniform weather, no spotting, no suppression.",
                      brief)


# ---------------------------------------------------------------------------------------------- storm
@tool("storm_hazards", summary="Live storm and flood hazards at and around a point in California.",
      description="Storm and flood conditions at and around a point in California: observed rainfall over the past "
                  "1, 6, 24 and 72 hours (NOAA MRMS radar and gauges), NWS alerts in effect, river gauges near or "
                  "above flood stage and the nearest gauges (observed and forecast NWS flood category), CHP road "
                  "incidents within radius_km (flooding, closures, slides, trees or wires down), Caltrans storm "
                  "closures and chain controls, nearby NOAA tide stations (surge and next high tides against coastal "
                  "flood levels), the FEMA flood zone at the point and the USGS post-fire debris-flow hazard if the "
                  "point is in a recent burn area. CHP and Caltrans cover state highways only.",
      params={"lat": LAT, "lng": LNG,
              "radius_km": {"type": "number", "minimum": 1, "maximum": 50, "default": 10,
                            "description": "Search radius in km for road incidents."}},
      required=["lat", "lng"],
      returns="rain_in{1h, 6h, 24h, 72h}, alerts[], gauges_flooding_nearby[], nearest_gauges[], "
              "road_incidents_nearby[], caltrans_nearby[], tide_stations_nearby[], fema_flood_zone, debris_flow, "
              "unavailable{part: reason}.",
      timeout_s=45)
def storm_hazards(a):
    from backend.storm import point_summary
    in_california(a["lat"], a["lng"])
    d = dict(upstream("The storm data sources", point_summary, a["lat"], a["lng"], float(a["radius_km"])))
    names = d.pop("sources", None) or []
    bad = {k[:-6]: plain(v) for k, v in d.items() if k.endswith("_error") and isinstance(v, str)}
    d = {k: v for k, v in d.items() if not k.endswith("_error")}
    d["unavailable"] = bad
    srcs = [{"name": n, "url": None, "time": now_iso()} for n in names if isinstance(n, str)]
    notes = "CHP and Caltrans cover state highways; local streets can flood where nothing is shown."
    if bad:
        notes += " Unavailable parts: " + ", ".join(bad) + "."
    return ToolResult(d, srcs, notes, shorten(d, ["road_incidents_nearby", "caltrans_nearby", "nearest_gauges"]))


# ---------------------------------------------------------------------------------------------- reference
@tool("home_hardening", summary="California home-hardening and defensible-space measures (reference).",
      description="A short reference list of California home-hardening and defensible-space measures: the "
                  "structure measures recognised by the California Department of Insurance 'Safer from Wildfires' "
                  "framework and CAL FIRE's defensible-space zones 0-2. Static guidance, not an inspection of a "
                  "particular home.",
      returns="cdi_framework, structure_hardening[], defensible_space_zones[], community.",
      timeout_s=5)
def home_hardening(a):
    data = {
        "cdi_framework": "California Department of Insurance 'Safer from Wildfires' (10 CCR 2644.9): admitted insurers "
                         "must recognise listed mitigation measures in pricing.",
        "structure_hardening": ["Class A fire-rated roof", "6 inches of noncombustible vertical clearance at the base "
                                "of exterior walls", "Ember- and flame-resistant vents", "Multi-pane or tempered windows",
                                "Enclosed eaves"],
        "defensible_space_zones": ["Zone 0 (0-5 ft): ember-resistant zone", "Zone 1 (5-30 ft): lean, clean and green",
                                   "Zone 2 (30-100 ft): reduced fuel"],
        "community": "Firewise USA recognition is one of the community measures listed by the CDI.",
    }
    return ToolResult(data, [source("cdi"), source("calfire_ds")],
                      "Reference guidance; confirm current requirements with CAL FIRE and the CDI.")
