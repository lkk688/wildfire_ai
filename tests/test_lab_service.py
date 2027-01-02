"""
Tests for the /service/v1 service API.

All outside sources are fakes; real network access is blocked, so a missing fake fails instead of calling a website.
Run: python -m pytest tests/ -q
"""

import json
import logging
import re
import threading
import time

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

import pandas as pd

from backend import live_sources as live
import backend.firesim.api as FA
from backend.service import contract as C
from backend.service import tools as T
from backend.service.router import router

REAL_SIMULATE = FA.simulate

TOKEN = "test-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
P = {"lat": 37.8572, "lng": -122.2460}          # Berkeley hills
LEAK = re.compile(r"/srv/|/home/|/data/|10\.2\.3\.4|host=|port=|Traceback|Error\(", re.I)


# ---------------------------------------------------------------------------------------------- fakes
def fc(features):
    return {"type": "FeatureCollection", "features": features}


def pt(lng, lat, props):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lng, lat]}, "properties": props}


WEATHER = {"source": "NOAA HRRR 3 km, run 2027-01-01T09:00Z (+2 h), from NOAA open data on AWS",
           "model_run_utc": "2027-01-01T09:00Z", "valid_time_utc": "2027-01-01T11:00Z", "grid_lat": 37.85,
           "grid_lon": -122.25, "temperature_f": 45.4, "relative_humidity_pct": 79, "wind_speed_mph": 6.1,
           "wind_gust_mph": 12.0, "wind_direction_deg": 250, "wind_direction_cardinal": "WSW",
           "precip_in_per_h": 0.0, "cloud_pct": 40,
           "alerts": [{"event": "Flood Watch", "severity": "Moderate", "headline": "Flood Watch until Jan 2",
                       "onset": "2026-12-31T10:00:00-08:00", "ends": "2027-01-02T04:00:00-08:00"}],
           "red_flag_warning": False}

STATION = pt(-122.30, 37.90, {"station_id": "PUL", "station_name": "Pulgas", "county": "San Mateo",
                             "operator": "SFPUC", "elevation_ft": "644", "fuel_moisture_10h_pct": 26,
                             "fuel_moisture_10h_pct_time_pst": "2027-01-01 03:00", "air_temp_f": 46,
                             "air_temp_f_time_pst": "2027-01-01 03:00", "rel_humidity_pct": 96,
                             "wind_speed_mph": 1, "wind_dir_deg": 150, "wind_gust_mph": 4})

SQUARE = {"type": "Polygon", "coordinates": [[[-122.30, 37.80], [-122.20, 37.80], [-122.20, 37.90],
                                              [-122.30, 37.90], [-122.30, 37.80]]]}


class FakeGIS:
    def __init__(self, weather=None):
        self.w = weather or WEATHER

    def get_weather(self, lat, lng):
        return dict(self.w)

    def bellwether_at(self, lat, lng):  # partner data: a tool that asks for it fails the test
        raise AssertionError("partner data requested")


def install_fakes(mp, weather=None):
    mp.setattr(T, "_gis", lambda: FakeGIS(weather))
    mp.setattr(live, "fuel_moisture", lambda bbox: fc([STATION]))
    mp.setattr(live, "wrc_bp_at", lambda lat, lng: {"annual_burn_probability": 0.0012, "pct_per_year": 0.12,
                                                     "one_in_n_years": 833})
    mp.setattr(live, "fhsz_at", lambda lat, lng: {"zone": "Very High", "responsibility_area": "LRA"})
    mp.setattr(live, "land_cover_around", lambda lat, lng, r: {"at_point": "Tree cover",
                                                               "within_radius_pct": {"Tree cover": 60.0}})
    mp.setattr(live, "historic_fires_at", lambda lat, lng: [{"name": "TUNNEL", "year": 1991, "acres": 1600}])
    mp.setattr(live, "buildings_within", lambda lat, lng, r: {"count": 3, "footprint_area_m2": 467.7,
                                                              "nearest_m": 28.89})
    mp.setattr(live, "slope_at", lambda lat, lng: {"lt15": 40.0, "15_30": 35.0, "30_50": 20.0, "ge50": 5.0})
    mp.setattr(live, "calfire_incidents", lambda bbox=None: fc([pt(-122.20, 37.88, {
        "name": "Grizzly Fire", "acres": 12, "percent_contained": 40, "county": "Alameda",
        "started": "2027-01-01T08:00:00Z", "updated": "2027-01-01T10:00:00Z", "url": "https://www.fire.ca.gov/x"})]))
    mp.setattr(live, "current_perimeters", lambda bbox: fc([{"type": "Feature", "geometry": SQUARE, "properties": {
        "name": "GRIZZLY", "acres": 12.3, "percent_contained": 40, "discovered": "2027-01-01T08:00Z",
        "perimeter_updated": "2027-01-01T10:00Z", "type": "WF"}}]))
    mp.setattr(live, "firms_hotspots", lambda bbox: fc([pt(-122.21, 37.87, {
        "sensor": "VIIRS NOAA-20", "frp_mw": 3.2, "confidence": "nominal", "acquired_utc": "2027-01-01T09:19Z"})]))

    from backend import geodata
    from backend.geodata import query as gq
    mp.setattr(T, "_catalog", lambda: [
        {"id": "fuel_model", "title": "Fire behaviour fuel model", "group": "Fuels and terrain (LANDFIRE, 30 m)",
         "type": "raster", "units": "class", "source": "LANDFIRE", "date": "LF2025", "res": 30, "licence": "public",
         "available": True},
        {"id": "ignitions", "title": "Ignition points", "group": "Official hazard and history", "type": "vector",
         "units": None, "source": "NIFC InFORM", "date": "1992-2026", "res": None, "licence": "public",
         "available": True}])
    raster = {"title": "Slope", "value": 12.0, "units": "degrees", "source": "LANDFIRE", "date": "LF2020"}
    mp.setattr(geodata, "point", lambda lng, lat, layers=None: {"lon": lng, "lat": lat, "rasters": {"slope": raster},
                                                                "vectors": {}})
    mp.setattr(geodata, "area", lambda lng, lat, radius_m, layers=None: {
        "area": {"lon": lng, "lat": lat, "radius_m": radius_m},
        "rasters": {"slope": {**raster, "mean": 14.2, "p90": 30.0}}, "vectors": {}})
    mp.setattr(geodata, "features", lambda layer, lon, lat, radius_m, limit: {
        "layer": layer, "title": "Ignition points", "total": 700, "returned": min(limit, 700),
        "features": [{"IncidentName": f"F{i}", "cause": "Undetermined", "acres": 0.1, "distance_m": 10.0 * i}
                     for i in range(min(limit, 700))], "source": "NIFC InFORM", "date": "1992-2026"})
    mp.setattr(gq, "fire_weather", lambda lng, lat: {
        "cell": {"lat": 37.858, "lon": -122.267}, "years": [2000, 2025], "erc_p90_threshold": 46.0,
        "fire_weather_days_per_year": 41.4, "fire_weather_days_per_year_by_month": {"10": 10.0},
        "wind_rose_on_fire_weather_days": {"W": 0.58}, "top_erc_days": [{"date": "2020-10-17", "erc": 68.0}],
        "source": "gridMET"})

    import backend.firesim.api as fa
    iso = fc([{"type": "Feature", "geometry": SQUARE, "properties": {"hours": h, "area_ha": 10.0 * h}}
              for h in (1, 2)])
    mp.setattr(fa, "simulate", lambda lat, lng, **kw: {
        "success": True, "ignition": {"lat": lat, "lng": lng},
        "weather": {"wind_ms_10m": 5.2, "wind_from_deg": 270, "rh_min_pct": 14, "fm100_pct": 7.5,
                    "defaults_used_for": []},
        "hours": kw.get("hours", 6), "burned_area_ha": 20.0, "flame_length_m": {"median": 1.1, "p90": 3.0},
        "crown_fire_share": {"torching": 0.1, "active": 0.0}, "buildings_exposed": 4,
        "buildings_reached_with_house_to_house": 9, "isochrones": iso, "method": "Rothermel",
        "sources": {"LANDFIRE": "LF2025 fuels"}})

    import backend.storm as storm
    mp.setattr(storm, "point_summary", lambda lat, lng, radius_km=10.0: {
        "lat": lat, "lng": lng, "radius_km": radius_km, "rain_in": {"1h": 0.1, "24h": 1.2},
        "alerts": [], "gauges_flooding_nearby": [], "nearest_gauges": [], "road_incidents_nearby": [],
        "caltrans_nearby": [], "tide_stations_nearby": [], "fema_flood_zone": {"zone": "X"}, "debris_flow": None,
        "tides_error": "HTTPSConnectionPool(host='10.2.3.4', port=443): Max retries exceeded with url: /srv/x",
        "sources": ["NOAA MRMS QPE", "NWS alerts (api.weather.gov)"]})


CALLS = {
    "weather": P, "fuel_moisture": P, "location_report": P, "active_fires": P, "layers": {},
    "layer_values": P, "layer_features": {**P, "layer": "ignitions"}, "fire_weather_history": P,
    "fire_spread": {**P, "hours": 2}, "storm_hazards": P, "home_hardening": {},
}


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*a, **kw):
        raise requests.ConnectionError("network access is blocked in tests")
    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)
    monkeypatch.setattr(requests.Session, "request", blocked)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LAB_SERVICE_TOKEN", TOKEN)
    monkeypatch.delenv("HAZARDMAP_MODULES", raising=False)   # every module on, partner included
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def post(client, name, body, headers=AUTH):
    return client.post(f"/service/v1/tools/{name}", json=body, headers=headers)


# ---------------------------------------------------------------------------------------------- 1. manifest
def test_manifest_follows_the_rules(client):
    r = client.get("/service/v1/manifest", headers=AUTH)
    assert r.status_code == 200
    m = r.json()
    assert m["contract"] == 1 and re.match(r"^[a-z][a-z0-9]{1,15}$", m["service"])
    assert m["service"] not in {"login", "logout", "whoami", "version", "update", "transfer", "upload", "download"}
    assert re.match(r"^\d+\.\d+\.\d+$", m["version"]) and m["title"] and m["summary"] and m["site_url"]
    names = [t["name"] for t in m["tools"]]
    assert len(names) == len(set(names)) == 11
    for t in m["tools"]:
        assert re.match(r"^[a-z][a-z0-9_]{1,39}$", t["name"]), t["name"]
        assert t["summary"] and t["description"] and t["returns"]
        assert t["cost"] in ("light", "heavy") and 0 < t["timeout_s"] <= 90
        inp = t["input"]
        assert inp["type"] == "object" and inp["additionalProperties"] is False
        assert set(inp["required"]) <= set(inp["properties"])
        for k, p in inp["properties"].items():
            assert set(p) <= {"type", "description", "enum", "minimum", "maximum", "default", "items", "minItems",
                              "maxItems"}, (t["name"], k)
            assert p["description"]
            if p["type"] == "array":
                assert p["items"]["type"] in ("string", "number") and set(p["items"]) == {"type"}
            else:
                assert p["type"] in ("number", "integer", "string", "boolean"), (t["name"], k)
        if "lat" in inp["properties"] or "lng" in inp["properties"]:
            assert {"lat", "lng"} <= set(inp["properties"])
    assert next(t for t in m["tools"] if t["name"] == "fire_spread")["cost"] == "heavy"


# ---------------------------------------------------------------------------------------------- 2. every tool
@pytest.mark.parametrize("name", list(CALLS))
def test_each_tool_succeeds(client, monkeypatch, name):
    install_fakes(monkeypatch)
    r = post(client, name, CALLS[name])
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ok"] is True and "data" in d and isinstance(d["sources"], list)
    assert set(d) <= {"ok", "data", "brief", "sources", "notes"}
    for s in d["sources"]:
        assert s.get("name")
        if s.get("time"):
            assert re.search(r"(Z|[+-]\d\d:\d\d)$", s["time"]), s
    model_view = d.get("brief", d["data"])
    assert len(json.dumps(model_view)) <= 20_000
    assert len(r.content) <= 2_000_000
    assert not LEAK.search(r.text), name


def test_results_are_shaped(client, monkeypatch):
    install_fakes(monkeypatch)
    w = post(client, "weather", P).json()["data"]
    assert w["temp_f"] == 45.4 and w["valid_time"] == "2027-01-01T11:00:00Z" and w["alerts"][0]["event"] == "Flood Watch"
    st = post(client, "fuel_moisture", P).json()["data"]["stations"][0]
    assert st["time"] == "2027-01-01T03:00:00-08:00" and st["distance_km"] < 10
    fs = post(client, "fire_spread", {**P, "hours": 2}).json()
    assert "isochrones" in fs["data"] and "isochrones" not in fs["brief"]
    assert fs["brief"]["hourly"] == [{"hours": 1, "area_ha": 10.0}, {"hours": 2, "area_ha": 20.0}]
    lf = post(client, "layer_features", {**P, "layer": "ignitions", "limit": 500}).json()
    assert len(lf["data"]["features"]) == 500 and len(lf["brief"]["features"]) == 20
    af = post(client, "active_fires", {**P, "radius_km": 20}).json()["data"]
    assert af["incidents"][0]["name"] == "Grizzly Fire" and af["perimeters"][0]["distance_km"] == 0.0
    storm = post(client, "storm_hazards", P).json()
    assert storm["data"]["unavailable"]["tides"] == C.PLAIN_UNAVAILABLE   # raw error text replaced


def test_statewide_active_fires_and_outside_california(client, monkeypatch):
    install_fakes(monkeypatch)
    assert post(client, "active_fires", {}).json()["data"]["scope"] == "California"
    r = post(client, "active_fires", {"lat": 37.8})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_input"
    r = post(client, "weather", {"lat": 40.7, "lng": -74.0})          # New York
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_result"


# ---------------------------------------------------------------------------------------------- 3. bad input
@pytest.mark.parametrize("name,body,word", [
    ("weather", {"lat": 37.8}, "lng"),                                  # missing
    ("weather", {**P, "region": "san_bruno"}, "region"),                # extra
    ("weather", {"lat": "37.8", "lng": -122.2}, "lat"),                 # wrong type
    ("weather", {"lat": True, "lng": -122.2}, "lat"),                   # boolean is not a number
    ("weather", {"lat": 95, "lng": -122.2}, "lat"),                     # out of range
    ("fuel_moisture", {**P, "radius_km": 0}, "radius_km"),
    ("layer_features", {**P, "layer": "bellwether_1yr"}, "layer"),      # not in the enum
    ("layer_features", {**P, "layer": "ignitions", "limit": 2.5}, "limit"),
    ("layer_features", {**P, "layer": "ignitions", "limit": 501}, "limit"),
    ("layer_values", {**P, "layers": "slope"}, "layers"),               # not an array
    ("layer_values", {**P, "layers": [1]}, "layers"),                   # wrong item type
    ("layer_values", {**P, "layers": ["not_a_layer"]}, "not_a_layer"),
    ("fire_spread", {**P, "hours": 48}, "hours"),
    ("home_hardening", {"x": 1}, "x"),
])
def test_bad_input_is_422(client, monkeypatch, name, body, word):
    install_fakes(monkeypatch)
    r = post(client, name, body)
    assert r.status_code == 422, r.text
    e = r.json()
    assert e["ok"] is False and e["error"]["code"] == "invalid_input" and word in e["error"]["message"]


def test_body_must_be_an_object(client):
    r = client.post("/service/v1/tools/weather", content=b"[1, 2]", headers=AUTH)
    assert r.status_code == 422
    r = client.post("/service/v1/tools/weather", content=b"{not json", headers=AUTH)
    assert r.status_code == 422


def test_unknown_tool_is_404(client):
    r = post(client, "get_model_evaluation", {})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_tool"


# ---------------------------------------------------------------------------------------------- 4. token
def test_token(client, monkeypatch):
    h = client.get("/service/v1/health")
    assert h.status_code == 200 and h.json() == {"status": "ok", "version": C.VERSION}
    assert client.get("/service/v1/manifest").status_code == 401
    assert client.get("/service/v1/manifest", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/service/v1/manifest", headers={"Authorization": TOKEN}).status_code == 401   # no scheme
    assert post(client, "weather", P, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert post(client, "nope", {}, headers={}).status_code == 401           # no probing of tool names
    monkeypatch.delenv("LAB_SERVICE_TOKEN")
    assert client.get("/service/v1/manifest", headers=AUTH).status_code == 503
    assert post(client, "weather", P).status_code == 503
    assert client.get("/service/v1/health").status_code == 200
    monkeypatch.setenv("LAB_SERVICE_TOKEN", "")
    assert client.get("/service/v1/manifest", headers={"Authorization": "Bearer "}).status_code == 503


# ---------------------------------------------------------------------------------------------- 5. partner data
def test_no_partner_data_with_every_module_on(client, monkeypatch):
    from backend import deployment
    assert deployment.enabled("partner")
    install_fakes(monkeypatch)
    assert not re.search("bellwether", client.get("/service/v1/manifest", headers=AUTH).text, re.I)
    for name, body in CALLS.items():
        r = post(client, name, body)
        assert r.status_code == 200 and not re.search("bellwether", r.text, re.I), name


def test_partner_keys_from_a_source_are_dropped(client, monkeypatch):
    install_fakes(monkeypatch, weather={**WEATHER, "bellwether": {"prob_1yr": 0.2}})
    monkeypatch.setattr(live, "slope_at", lambda lat, lng: {"lt15": 50.0, "bellwether_5yr": 0.3})
    r = post(client, "location_report", P)
    assert r.status_code == 200 and not re.search("bellwether", r.text, re.I)


def test_a_result_that_mentions_partner_data_is_refused(client, monkeypatch):
    install_fakes(monkeypatch)
    monkeypatch.setattr(live, "fhsz_at", lambda lat, lng: {"zone": "Bellwether 1-year 0.2"})
    r = post(client, "location_report", P)
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal"
    assert "bellwether" not in r.text.lower()


# ---------------------------------------------------------------------------------------------- 6. sources down
def down(*a, **kw):
    raise requests.ConnectionError("HTTPConnectionPool(host='10.2.3.4', port=8080): Max retries exceeded with "
                                   "url: /srv/hazardmap/data/ca (Caused by NewConnectionError)")


@pytest.mark.parametrize("name,patch", [
    ("weather", lambda mp: mp.setattr(FakeGIS, "get_weather", lambda self, lat, lng: down())),
    ("fuel_moisture", lambda mp: mp.setattr(live, "fuel_moisture", down)),
    ("active_fires", lambda mp: [mp.setattr(live, f, down) for f in
                                 ("calfire_incidents", "current_perimeters", "firms_hotspots")]),
    ("layer_values", lambda mp: mp.setattr(__import__("backend.geodata", fromlist=["x"]), "point", down)),
    ("layer_features", lambda mp: mp.setattr(__import__("backend.geodata", fromlist=["x"]), "features", down)),
    ("fire_weather_history", lambda mp: mp.setattr(__import__("backend.geodata.query", fromlist=["x"]),
                                                   "fire_weather", down)),
    ("fire_spread", lambda mp: mp.setattr(__import__("backend.firesim.api", fromlist=["x"]), "simulate", down)),
    ("storm_hazards", lambda mp: mp.setattr(__import__("backend.storm", fromlist=["x"]), "point_summary", down)),
    ("location_report", lambda mp: [mp.setattr(FakeGIS, "get_weather", lambda self, lat, lng: down())] +
        [mp.setattr(live, f, down) for f in ("wrc_bp_at", "fhsz_at", "land_cover_around", "historic_fires_at",
                                             "buildings_within", "slope_at", "fuel_moisture")]),
])
def test_source_down_is_502_without_internals(client, monkeypatch, name, patch):
    install_fakes(monkeypatch)
    patch(monkeypatch)
    r = post(client, name, CALLS[name])
    assert r.status_code == 502, r.text
    e = r.json()["error"]
    assert e["code"] == "upstream_down" and e["message"].endswith(".")
    assert not LEAK.search(r.text) and "/" not in e["message"]


def test_one_source_down_keeps_the_rest(client, monkeypatch):
    install_fakes(monkeypatch)
    monkeypatch.setattr(live, "fhsz_at", down)
    r = post(client, "location_report", P)
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["fhsz"] is None and "fhsz" in d["unavailable"] and d["buildings"]["count"] == 3
    assert not LEAK.search(r.text)


# ---------------------------------------------------------------------------------------------- limits
def test_internal_error_hides_details(client, monkeypatch):
    install_fakes(monkeypatch)
    monkeypatch.setattr(live, "fuel_moisture", lambda bbox: (_ for _ in ()).throw(ValueError("/srv/secret bad")))
    r = post(client, "fuel_moisture", P)
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal" and "srv" not in r.text


def test_heavy_tool_concurrency_is_capped(client, monkeypatch):
    import backend.firesim.api as fa
    install_fakes(monkeypatch)
    gate, started = threading.Event(), threading.Semaphore(0)
    real = fa.simulate

    def slow(lat, lng, **kw):
        started.release()
        gate.wait(10)
        return real(lat, lng, **kw)
    monkeypatch.setattr(fa, "simulate", slow)
    results = []
    threads = [threading.Thread(target=lambda: results.append(post(client, "fire_spread", P).status_code))
               for _ in range(2)]
    for t in threads:
        t.start()
    assert started.acquire(timeout=5) and started.acquire(timeout=5)   # both slots busy
    r = post(client, "fire_spread", P)
    assert r.status_code == 429 and r.json()["error"]["code"] == "busy" and r.headers["Retry-After"]
    gate.set()
    for t in threads:
        t.join(10)
    assert results == [200, 200]
    assert post(client, "fire_spread", P).status_code == 200            # slots are free again


def test_timeout_is_504(client, monkeypatch):
    install_fakes(monkeypatch)
    monkeypatch.setattr(C.REGISTRY["home_hardening"], "timeout_s", 1)
    real = C.REGISTRY["home_hardening"].fn
    monkeypatch.setattr(C.REGISTRY["home_hardening"], "fn", lambda a: (time.sleep(2), real(a))[1])
    r = post(client, "home_hardening", {})
    assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"


def test_plain_keeps_sentences_and_hides_internals():
    assert C.plain("no answer within 12 s (still loading; try again shortly)").startswith("no answer")
    for bad in ("ConnectionError: HTTPSConnectionPool(host='x', port=443)", "see https://x.y/z",
                "file /srv/hazardmap/data missing", "10.0.0.1 refused", "Traceback (most recent call last)"):
        assert C.plain(bad) == C.PLAIN_UNAVAILABLE


def test_main_app_serves_the_service_without_site_limits(monkeypatch):
    monkeypatch.setenv("HAZARDMAP_MODULES", "map")
    monkeypatch.setenv("LAB_SERVICE_TOKEN", TOKEN)
    from backend.main import app
    c = TestClient(app)
    assert c.get("/service/v1/health").json()["status"] == "ok"
    for _ in range(3):
        assert c.get("/service/v1/manifest", headers=AUTH).status_code == 200


# ---------------------------------------------------------------------------------------------- review fixes
def test_fire_spread_over_water_is_422(client, monkeypatch):
    """A point with no gridMET record (the sea off San Francisco) is no_result, not a 500 from the simulator."""
    install_fakes(monkeypatch)
    monkeypatch.setattr(FA, "simulate", REAL_SIMULATE)
    monkeypatch.setattr(FA.L, "fire_weather_days", lambda lon, lat, pct=90: pd.DataFrame())
    r = post(client, "fire_spread", {"lat": 37.70, "lng": -122.70, "hours": 1})
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "no_result" and "water" in r.json()["error"]["message"]


def test_nan_and_infinity_become_null(client, monkeypatch):
    install_fakes(monkeypatch)
    real = C.REGISTRY["home_hardening"].fn
    monkeypatch.setattr(C.REGISTRY["home_hardening"], "fn", lambda a: C.ToolResult(
        {"a": float("nan"), "b": [1.5, float("inf"), -float("inf")], "c": {"d": float("nan")}, "n": 3},
        real(a).sources))
    r = post(client, "home_hardening", {})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json"), r.text
    assert r.json()["data"] == {"a": None, "b": [1.5, None, None], "c": {"d": None}, "n": 3}


def test_each_call_is_logged(client, monkeypatch):
    install_fakes(monkeypatch)
    lg = logging.getLogger("hazard.service")
    assert lg.isEnabledFor(logging.INFO) and lg.handlers      # on without any logging setup by the server
    seen = []

    class Keep(logging.Handler):
        def emit(self, rec):
            seen.append(rec.getMessage())
    h = Keep()
    lg.addHandler(h)
    try:
        post(client, "home_hardening", {}, headers={**AUTH, "X-Request-Id": "req-123"})
        post(client, "home_hardening", {}, headers={"Authorization": "Bearer wrong", "X-Request-Id": "req\n456"})
    finally:
        lg.removeHandler(h)
    assert re.fullmatch(r"tool=home_hardening status=200 ms=\d+ request_id=req-123", seen[0]), seen
    assert re.fullmatch(r"tool=home_hardening status=401 ms=\d+ request_id=req_456", seen[1]), seen


def test_buildings_radius_is_capped(client, monkeypatch):
    install_fakes(monkeypatch)
    r = post(client, "layer_features", {**P, "layer": "buildings", "radius_m": 20000})
    assert r.status_code == 422 and "radius_m" in r.json()["error"]["message"]
    assert post(client, "layer_features", {**P, "layer": "buildings", "radius_m": 5000}).status_code == 200
