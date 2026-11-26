"""
Replays of past fires with known building damage (CAL FIRE DINS), to test the spread model and the building-exposure
metric against what happened.

For each fire: pre-fire LANDFIRE fuels (the edition before the fire year), the InFORM point of origin and discovery
time, hourly HRRR weather (wind, humidity, temperature per 3 km cell, interpolated to the 30 m grid), and gridMET
100-h moisture of the day. The fire spreads hour by hour with that hour's weather (minimum travel time restarted from
the burned area each hour). A small ensemble perturbs the origin and the wind speed.

Outputs per fire: arrival-time raster, overlap with the final perimeter (CAL FIRE FRAP), and for each DINS structure a
set of scores to compare with its damage class.
"""
from dataclasses import dataclass
import datetime as dt
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from backend import geodata
from backend.geodata import vectors
from backend.geodata.catalog import fuel_layer
from backend.geodata.config import DERIVED

from . import fuels
from .landscape import emc
from .spread import Grid, Weather, behaviour, spot_edges

log = logging.getLogger("firesim.replay")
OUT = DERIVED / "firesim" / "replay"
DINS_PATH = Path("/data/wildfire_benchmark_data/calfire_dins/full/dins_full.parquet")
DESTROYED = {"Destroyed (>50%)", "Major (25-50%)"}
SURVIVED = {"No Damage", "Affected (>0-10%)", "Minor (10-25%)"}

# role: "dev" fires may be used to make modelling choices; "test" fires are run once with the frozen protocol
# (see docs/FIRE_SPREAD.md, "Historical replays"). Test = the 2024+ events of the VLM test split.
FIRES = {
    "tubbs_2017": dict(dins="Tubbs", inform="tubbs", frap="TUBBS", year=2017, role="dev"),
    "thomas_2017": dict(dins="Thomas", inform="Thomas", frap="THOMAS", year=2017, role="dev"),
    "camp_2018": dict(dins="Camp", inform="Camp", frap="CAMP", year=2018, role="dev"),
    "woolsey_2018": dict(dins="Woolsey", inform="Woolsey", frap="WOOLSEY", year=2018, role="dev"),
    "carr_2018": dict(dins="Carr", inform="CARR", frap="CARR", year=2018, role="dev"),
    "kincade_2019": dict(dins="Kincade", inform="Kincade", frap="KINCADE", year=2019, role="dev"),
    "glass_2020": dict(dins="Glass", inform="GLASS", frap="GLASS", year=2020, role="dev"),
    "eaton_2025": dict(dins="Eaton", inform="EATON", frap="EATON", year=2025, role="test"),
    "palisades_2025": dict(dins="Palisades", inform="Palisades", frap="PALISADES", year=2025, role="test"),
    # 2024 events of the VLM test split, planned as test supplements (added 2026-11-25 after the v2 freeze)
    "airport_2024": dict(dins="Airport", inform="Airport", frap="AIRPORT", year=2024, role="test"),
    "borel_2024": dict(dins="Borel", inform="BOREL", frap="BOREL", year=2024, role="test"),
    "bridge_2024": dict(dins="Bridge", inform="BRIDGE", frap="BRIDGE", year=2024, role="test"),
    "mountain_2024": dict(dins="Mountain", inform="MOUNTAIN", frap="MOUNTAIN", year=2024, role="test"),
    "park_2024": dict(dins="Park", inform="PARK", frap="PARK", year=2024, role="test"),
}


@dataclass
class Protocol:
    """Frozen settings. Change them only on dev fires, and record the change in the validation plan."""
    hours: int = 24
    buffer_km: float = 3.0
    max_half_km: float = 25.0
    expose_m: float = 30.0
    flame_m: float = 1.2
    sep_m: float = 10.0
    hop_min: float = 30.0
    origin_jitter_m: float = 300.0
    wind_scales: tuple = (0.8, 1.0, 1.2)
    spot_k: float = 100.0  # spotting distance per m/s of 10-m wind (m); protocol v2 (frozen 2026-11-25), v1 was 0
    ember_m: float = 30.0  # a building within this distance of an ember landing is ember-exposed


# ----------------------------------------------------------------------------- inputs
def fire_info(key):
    f = dict(FIRES[key])
    ig = vectors.load("ignitions")
    m = ig[(ig["IncidentName"] == f["inform"]) & ig["discovered"].str.startswith(str(f["year"]))]
    if not len(m):  # 2025 January fires were discovered on the 7th/8th: allow the year to be the discovery year
        m = ig[ig["IncidentName"] == f["inform"]]
    o = m.sort_values("acres", ascending=False).iloc[0]
    f.update(lon=float(o.geometry.x), lat=float(o.geometry.y), start_utc=o["discovered_utc"], acres=float(o["acres"]))
    fh = vectors.load("fire_history")
    p = fh[(fh["FIRE_NAME"].str.strip().str.upper() == f["frap"]) & (fh["YEAR_"].astype(str) == str(f["year"]))]
    f["perimeter"] = p.sort_values("GIS_ACRES", ascending=False).geometry.iloc[0] if len(p) else None
    d = pd.read_parquet(DINS_PATH)
    d = d[(d["INCIDENTNAME"] == f["dins"]) & d["INCIDENTSTARTDATE_ISO"].astype(str).str.startswith(str(f["year"]))]
    d = d[d["DAMAGE"].isin(DESTROYED | SURVIVED)].dropna(subset=["LATITUDE", "LONGITUDE"])
    f["dins"] = d.assign(destroyed=d["DAMAGE"].isin(DESTROYED).astype(int))[
        ["GLOBALID", "DAMAGE", "destroyed", "STRUCTURECATEGORY", "LATITUDE", "LONGITUDE"]].reset_index(drop=True)
    return f


def window(f, prm):
    """Lon/lat box: perimeter and DINS structures, buffered, at most max_half_km from the origin."""
    xs = list(f["dins"]["LONGITUDE"]) + [f["lon"]]
    ys = list(f["dins"]["LATITUDE"]) + [f["lat"]]
    if f["perimeter"] is not None:
        b = f["perimeter"].bounds
        xs += [b[0], b[2]]; ys += [b[1], b[3]]
    k = 1 / 111.0
    kx = k / math.cos(math.radians(f["lat"]))
    w, e = min(xs) - prm.buffer_km * kx, max(xs) + prm.buffer_km * kx
    s, n = min(ys) - prm.buffer_km * k, max(ys) + prm.buffer_km * k
    w, e = max(w, f["lon"] - prm.max_half_km * kx), min(e, f["lon"] + prm.max_half_km * kx)
    s, n = max(s, f["lat"] - prm.max_half_km * k), min(n, f["lat"] + prm.max_half_km * k)
    return (w, s, e, n)


def landscape(bbox, year):
    land, tr = {}, None
    names = {"fuel": "fuel_model", "slope_deg": "slope", "aspect_deg": "aspect", "cc": "canopy_cover",
             "ch_m": "canopy_height_lf", "cbh_m": "canopy_base_height", "cbd": "canopy_bulk_density"}
    used = {}
    for k, base in names.items():
        lid = fuel_layer(base, year)
        w = geodata.raster_window(lid, bbox, res=30)
        a = w["array"][0].astype("float64")
        nd = a == w["nodata"]
        if w["scale"]:
            a = a * w["scale"]
        a[nd] = 99 if k == "fuel" else (-1 if k == "aspect_deg" else 0)
        if tr is not None and a.shape != land["fuel"].shape:
            raise RuntimeError(f"{lid} grid differs")
        land[k], tr = a, tr or w["transform"]
        used[k] = f'{lid}: {w["source"]} ({w["date"]})'
    land["fuel"] = land["fuel"].astype(int)
    return land, tr, used


def hrrr_hours(start_utc, hours, cache_dir):
    """Hourly HRRR (1-h forecasts of the previous hour's run) from the hour of discovery on."""
    from backend import noaa_grid as N
    t0 = dt.datetime.strptime(start_utc, "%Y-%m-%dT%H:%MZ").replace(tzinfo=dt.timezone.utc)
    h0 = int(t0.timestamp() // 3600)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for k in range(hours + 1):
        p = cache_dir / f"hrrr_{h0 + k}.npy"
        if not p.exists():
            # A few archive hours are missing: fall back to the 2- or 3-h forecast of an earlier run, same valid hour
            for lead in (1, 2, 3):
                try:
                    a, _ = N.fetch_hour("hrrr", h0 + k - lead, lead)
                    break
                except FileNotFoundError:
                    if lead == 3:
                        raise
            np.save(p, a)
        out.append(np.load(p))
    return out, (t0.minute + 0.0)


def gridmet_fm100(lon, lat, day):
    dc = DERIVED / "gridmet_daily"
    g = json.loads((dc / "grid.json").read_text())
    la, lo = np.asarray(g["lat"]), np.asarray(g["lon"])
    r, c = int(np.argmin(np.abs(la - lat))), int(np.argmin(np.abs(lo - lon)))
    days = np.load(dc / "days_since_1900.npy")
    i = int(np.argmin(np.abs(days - (day - dt.date(1900, 1, 1)).days)))
    v = float(np.load(dc / "fm100.npy", mmap_mode="r")[i, r, c])
    return v / 10 if v != g["nodata"] else 10.0


class Sampler:
    """Bilinear sampling of the 0.03 degree California weather grid at the landscape cells."""

    def __init__(self, tr, shape):
        from backend import noaa_grid as N
        self.N = N
        h, w = shape
        rr, cc = np.mgrid[0:h, 0:w]
        x = tr.c + (cc + 0.5) * tr.a
        y = tr.f + (rr + 0.5) * tr.e
        lon, lat = Transformer.from_crs(3310, 4326, always_xy=True).transform(x, y)
        self.coords = np.array([(lat - N.LAT0) / N.D, (lon - N.LON0) / N.D])
        self.shape = shape

    def field(self, arr, name):
        N = self.N
        a = arr[N.FIELDS.index(name)].astype("float64")
        a[a == N.MISSING] = np.nan
        a /= N.SCALE[name]
        a = np.where(np.isfinite(a), a, np.nanmean(a))
        return map_coordinates(a, self.coords, order=1, mode="nearest")

    def weather(self, arr, fm100, month):
        u = self.field(arr, "u_mph10") / 2.2369363
        v = self.field(arr, "v_mph10") / 2.2369363
        rh = self.field(arr, "rh")
        t_f = self.field(arr, "temp_f10")
        d1 = np.clip(emc(rh, t_f), 2, 30) / 100
        late = month in (6, 7, 8, 9, 10, 11)
        return Weather(wind_ms=np.hypot(u, v), wind_from_deg=np.degrees(np.arctan2(-u, -v)) % 360, d1=d1,
                       d10=d1 + 0.01, d100=fm100 / 100, herb=0.30 if late else 0.60, woody=0.70 if late else 1.00)


# ----------------------------------------------------------------------------- spread with hourly weather
def spread_hourly(land, grid, wx_hours, origin_cell, hours, minute0, wind_scale=1.0, spot_k=0.0):
    """Arrival time (minutes after discovery), flame length and crown fire at arrival, with weather changing every
    hour, and the number of ember landings per cell (from cells burning within the hour, spotting only)."""
    n = grid.n
    h, w = grid.shape
    t = np.full(n, np.inf)
    t[origin_cell] = 0.0
    fl = np.zeros(n)
    crown = np.zeros(n, np.int8)
    ember = np.zeros(n, np.float32)
    burnable = np.zeros(n, bool)
    burnable[np.unique(np.concatenate([grid.src, grid.dst]))] = True
    burnable[origin_cell] = True
    for k in range(hours):
        wx = wx_hours[min(k, len(wx_hours) - 1)]
        if wind_scale != 1.0:
            wx = Weather(**{**wx.__dict__, "wind_ms": wx.wind_ms * wind_scale})
        fb = behaviour(land, wx)
        g = grid.weights(fb)
        t_end = (k + 1) * 60.0 - minute0
        burned = np.isfinite(t)
        # restart from the burned cells that still border unburned fuel
        front = burned & binary_dilation((~burned & burnable).reshape(h, w), structure=np.ones((5, 5), bool)).ravel()  # 16-neighbour reach
        src = np.nonzero(front)[0]
        if not len(src):
            break
        S = n
        coo = g.tocoo()
        ss, sd, sw = spot_edges(fb, wx.wind_ms, wx.wind_from_deg, (h, w), grid.cell, spot_k)
        # embers from cells that already burned (front or not) also land this hour
        burned_src = np.isfinite(t[ss])
        rows = np.concatenate([coo.row, ss, np.full(len(src), S)])
        cols = np.concatenate([coo.col, sd, src])
        vals = np.concatenate([coo.data, sw, t[src]])
        if burned_src.any():  # spot sources that burned earlier connect through the super source
            extra = np.unique(ss[burned_src & ~np.isin(ss, src)])
            rows = np.concatenate([rows, np.full(len(extra), S)])
            cols = np.concatenate([cols, extra])
            vals = np.concatenate([vals, t[extra]])
        G = csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
        d = dijkstra(G, directed=True, indices=S, limit=t_end)[:n]
        new = np.isfinite(d) & ~burned
        start_k = max(k * 60.0 - minute0, 0.0)
        t[new] = np.maximum(d[new], start_k)
        fl[new] = fb["fl"].ravel()[new]
        crown[new] = fb["crown"].ravel()[new]
        if len(ss):  # embers this hour from sources burning in the last hour
            live = (t[ss] <= t_end) & (t[ss] >= start_k - 60.0)
            np.add.at(ember, sd[live], 1.0)
    return t, fl, crown, ember


# ----------------------------------------------------------------------------- scoring
def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(order) + 1, dtype=float)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_ci(y, s, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s, float)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        vals.append(auroc(y[i], s[i]))
    v = np.array(vals); v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)] if len(v) else [None, None]


def run_fire(key, prm=None, tag=""):
    prm = prm or Protocol()
    out = OUT / (key + tag)
    out.mkdir(parents=True, exist_ok=True)
    f = fire_info(key)
    bbox = window(f, prm)
    land, tr, used = landscape(bbox, f["year"])
    h, w = land["fuel"].shape
    to3310 = Transformer.from_crs(4326, 3310, always_xy=True)
    ox, oy = to3310.transform(f["lon"], f["lat"])
    burnable = np.isin(land["fuel"], list(fuels.FBFM40))
    grid = Grid(burnable, tr.a)
    # weather
    arrs, minute0 = hrrr_hours(f["start_utc"], prm.hours, OUT / "_hrrr" / key)
    day = dt.datetime.strptime(f["start_utc"], "%Y-%m-%dT%H:%MZ").date()
    fm100 = gridmet_fm100(f["lon"], f["lat"], day)
    samp = Sampler(tr, (h, w))
    wx_hours = [samp.weather(a, fm100, day.month) for a in arrs]
    # origins: the reported point and 4 points origin_jitter_m away, moved to the nearest burnable cell
    rb, cb = np.nonzero(burnable)

    def cell_of(x, y):
        r, c = int((y - tr.f) / tr.e), int((x - tr.c) / tr.a)
        k = int(np.argmin((rb - r) ** 2 + (cb - c) ** 2))
        return int(rb[k] * w + cb[k])

    j = prm.origin_jitter_m
    origins = [cell_of(ox + dx, oy + dy) for dx, dy in ((0, 0), (j, 0), (-j, 0), (0, j), (0, -j))]
    runs, embers = [], []
    for o in origins:
        for ws in prm.wind_scales:
            t, fl, cr, em = spread_hourly(land, grid, wx_hours, o, prm.hours, minute0, ws, prm.spot_k)
            runs.append((t, fl, cr))
            embers.append(em)
            log.info("%s origin %d wind x%.1f: %.0f ha", key, o, ws, np.isfinite(t).sum() * tr.a ** 2 / 1e4)
    # structures
    dins = f["dins"]
    bx, by = to3310.transform(dins["LONGITUDE"].values, dins["LATITUDE"].values)
    br = np.clip(((by - tr.f) / tr.e).astype(int), 0, h - 1)
    bc = np.clip(((bx - tr.c) / tr.a).astype(int), 0, w - 1)
    inside = (((by - tr.f) / tr.e) >= 0) & (((by - tr.f) / tr.e) < h) & (((bx - tr.c) / tr.a) >= 0) & (((bx - tr.c) / tr.a) < w)
    bcell = br * w + bc
    exp_runs, arr_runs = [], []
    for t, fl, cr in runs:
        # flames >= flame_m in burnable fuel, or embers landing in non-burnable cells (urban blocks)
        flaming = (np.isfinite(t) & ((fl >= prm.flame_m) | ~burnable.ravel())).reshape(h, w)
        if flaming.any():
            dist, (ir, ic) = distance_transform_edt(~flaming, sampling=tr.a, return_indices=True)
            d_b = np.maximum(dist.ravel()[bcell] - tr.a / 2, 0)
            t_src = t[(ir.ravel() * w + ic.ravel())[bcell]]
        else:
            d_b = np.full(len(bcell), np.inf); t_src = np.full(len(bcell), np.inf)
        exp_runs.append(d_b <= prm.expose_m)
        arr_runs.append(np.where(d_b <= prm.expose_m, t_src, np.inf))
    exp_p = np.mean(exp_runs, axis=0)
    first = np.min(arr_runs, axis=0)
    # house-to-house among the structures (DINS points, separation measured centre to centre minus 2 x 8 m)
    from scipy.spatial import cKDTree
    pts = np.c_[bx, by]
    tree = cKDTree(pts)
    pairs = tree.query_pairs(prm.sep_m + 16.0, output_type="ndarray")
    chain_runs = []
    for e_r, a_r in zip(exp_runs, arr_runs):
        nb = len(pts)
        if e_r.any() and len(pairs):
            rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.full(e_r.sum(), nb)])
            cols = np.concatenate([pairs[:, 1], pairs[:, 0], np.nonzero(e_r)[0]])
            vals = np.concatenate([np.full(2 * len(pairs), prm.hop_min), np.maximum(a_r[e_r], 1e-3)])
            G = csr_matrix((vals, (rows, cols)), shape=(nb + 1, nb + 1))
            tb = dijkstra(G, directed=True, indices=nb, limit=prm.hours * 60)[:nb]
            chain_runs.append(np.isfinite(tb) | e_r)
        else:
            chain_runs.append(e_r)
    chain_p = np.mean(chain_runs, axis=0)
    # baselines that use only pre-fire information
    wild = np.isin(land["fuel"], [c for c in fuels.FBFM40]).reshape(h, w)
    d_fuel = distance_transform_edt(~wild, sampling=tr.a).ravel()[bcell]
    density = np.array([len(x) - 1 for x in tree.query_ball_point(pts, 50.0)])
    dist_origin = np.hypot(bx - ox, by - oy)
    y = dins["destroyed"].values
    scores = {
        "sim_exposed_share": exp_p,
        "sim_house_to_house_share": chain_p,
        "sim_first_exposure_min (earlier = higher)": -np.where(np.isfinite(first), first, prm.hours * 60 + 1),
        "baseline_near_wildland_fuel (closer = higher)": -d_fuel,
        "baseline_structures_within_50m": density,
        "baseline_near_origin (closer = higher)": -dist_origin,
    }
    res = {
        "fire": key, "role": f["role"], "origin": [f["lon"], f["lat"]], "discovered_utc": f["start_utc"],
        "bbox": bbox, "grid": [h, w], "inputs": used, "fm100": fm100,
        "structures": int(len(y)), "destroyed": int(y.sum()), "inside_window": int(inside.sum()),
        "protocol": prm.__dict__,
        "auroc": {k: {"auroc": round(auroc(y, v), 3), "ci90": auroc_ci(y, v)} for k, v in scores.items()},
        "exposed_any_run": {"destroyed": round(float((exp_p[y == 1] > 0).mean()), 3),
                            "survived": round(float((exp_p[y == 0] > 0).mean()), 3)},
        "house_to_house_any_run": {"destroyed": round(float((chain_p[y == 1] > 0).mean()), 3),
                                   "survived": round(float((chain_p[y == 0] > 0).mean()), 3)},
    }
    # perimeter overlap after `hours`
    burned_any = np.mean([np.isfinite(t) for t, _, _ in runs], axis=0).reshape(h, w)
    if f["perimeter"] is not None:
        from rasterio.features import rasterize
        from shapely.ops import transform as stf
        per = stf(lambda x, y_: to3310.transform(x, y_), f["perimeter"])
        pm = rasterize([(per, 1)], out_shape=(h, w), transform=tr, fill=0).astype(bool)
        sim = burned_any >= 0.5
        inter = (sim & pm).sum()
        res["perimeter"] = {"sim_ha": round(sim.sum() * tr.a ** 2 / 1e4), "final_perimeter_ha_in_window":
                            round(pm.sum() * tr.a ** 2 / 1e4), "share_of_perimeter_burned": round(inter / max(pm.sum(), 1), 3),
                            "share_of_sim_inside_perimeter": round(inter / max(sim.sum(), 1), 3),
                            "sorensen": round(2 * inter / max(sim.sum() + pm.sum(), 1), 3)}
    np.save(out / "burn_share.npy", burned_any.astype("float32"))
    np.save(out / "arrival_min_first_run.npy", runs[len(prm.wind_scales) // 2][0].reshape(h, w).astype("float32"))
    pd.DataFrame({"GLOBALID": dins["GLOBALID"], "destroyed": y, "x": bx, "y": by, "row": br, "col": bc,
                  **{k.split(" ")[0]: v for k, v in scores.items()}}).to_parquet(out / "structure_scores.parquet")
    # every ensemble run, for structure-level features computed offline (scripts/firesim/structure_features.py)
    np.savez_compressed(out / "runs.npz", shape=np.array([h, w]), cell_m=float(tr.a), burnable=burnable,
                        t=np.stack([r[0] for r in runs]).astype(np.float32),
                        fl=np.stack([r[1] for r in runs]).astype(np.float16),
                        crown=np.stack([r[2] for r in runs]).astype(np.int8),
                        ember=np.stack(embers).astype(np.float32))
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "transform.json").write_text(json.dumps(list(tr)[:6]))
    return res


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("fires", nargs="+", help="fire keys, or 'dev'")
    ap.add_argument("--spot-k", type=float, default=None, help="dev exploration: spotting coefficient")
    a = ap.parse_args()
    keys = [k for k, v in FIRES.items() if v["role"] == "dev"] if a.fires == ["dev"] else a.fires
    for k in keys:
        if FIRES[k]["role"] == "test":
            log.warning("%s is a TEST fire: run it only with the frozen protocol", k)
        prm = Protocol() if a.spot_k is None else Protocol(spot_k=a.spot_k)
        r = run_fire(k, prm, tag="" if a.spot_k is None else f"_spot{a.spot_k:g}")
        print(json.dumps({x: r[x] for x in ("fire", "structures", "destroyed", "auroc", "perimeter",
                                             "exposed_any_run") if x in r}, indent=1))
