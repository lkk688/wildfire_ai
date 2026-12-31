"""
Post-fire debris-flow hazard for recent California burn scars, combined with observed rainfall.

Source: USGS Landslide Hazards Program emergency post-fire debris-flow hazard assessments, published on ScienceBase
(PWFDF collection for 2025 onward, and the 2024 archive). Each assessment maps, for every small drainage basin in a
burn area, the likelihood, potential volume and combined hazard class of a debris flow for a range of design storms
(peak 15-minute rainfall intensity), plus the rainfall needed for a 50 % and 75 % chance of a debris flow.

    python -m backend.debris_flow build      # download California assessments, write derived/debris_flow/*.geojson
    python -m backend.debris_flow status

The map colours basins by the combined hazard class for a 24 mm/h peak 15-minute intensity (a moderate design storm
that every assessment includes). The live part: the past-hour MRMS rainfall over each basin is compared with the
basin's USGS 60-minute rainfall threshold (R60_50, R60_75). Debris flows are usually triggered by short bursts, so an
hourly total under the threshold does not mean the 15-minute burst was safe; the flag is a warning, not a forecast.
"""
from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import requests

from backend.geodata.config import DERIVED, RAW
from backend.deployment import user_agent

log = logging.getLogger("debris_flow")
UA = {"User-Agent": user_agent()}
SB_ITEMS = "https://www.sciencebase.gov/catalog/items"
COLLECTIONS = {"pwfdf": "6818f950d4be0208bc3e0165",   # 2025 onward, GeoJSON per assessment
               "2024": "68c325ebd4be0260db1940bf"}    # 2024 archive, shapefiles per assessment
OUT = DERIVED / "debris_flow"
RAWD = RAW / "debris_flow"
DESIGN_I15 = 24   # mm/h; colours use this design storm
HAZARD = {1: ("Low", "#f2d22e"), 2: ("Moderate", "#f28e2b"), 3: ("High", "#d62728")}
KEEP = ["H", "P", "V", "I15_50", "I15_75", "R15_50", "R60_50", "R60_75"]


# ----------------------------------------------------------------------------- build
def _get(url, params=None, timeout=300, tries=3):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if k == tries - 1:
                raise
            log.warning("retry %s: %s", url[:80], e)
            time.sleep(5 * (k + 1))


def _items(parent: str) -> List[dict]:
    out, off = [], 0
    while True:
        d = _get(SB_ITEMS, {"parentId": parent, "format": "json", "max": 100, "offset": off,
                            "fields": "title,spatial,files"}).json()
        out += d.get("items", [])
        off += 100
        if off >= d.get("total", 0) or not d.get("items"):
            return out


_T_NEW = re.compile(r"^(.*?) (\d{4}-\d{2}-\d{2}) v([\d.]+) postfire", re.I)
_T_OLD = re.compile(r"^(.*?) (\d{4}-\d{2}-\d{2}) \((\w+)\) postfire", re.I)


def _in_california(bb: dict) -> bool:
    from pyproj import Transformer
    from shapely.geometry import Point
    from backend.geodata.config import ca_shape
    if not bb:
        return False
    lon, lat = (bb["minX"] + bb["maxX"]) / 2, (bb["minY"] + bb["maxY"]) / 2
    x, y = Transformer.from_crs(4326, 3310, always_xy=True).transform(lon, lat)
    return ca_shape()[1].contains(Point(x, y))


def _select() -> List[dict]:
    """Latest version of every assessment centred in California, with a downloadable vector file."""
    best: Dict[tuple, dict] = {}
    for coll, parent in COLLECTIONS.items():
        for it in _items(parent):
            m = _T_NEW.match(it["title"]) or _T_OLD.match(it["title"])
            bb = (it.get("spatial") or {}).get("boundingBox")
            files = {f["name"]: f for f in it.get("files", [])}
            # some items link GeoJSON.zip to the ScienceBase manager (a sign-in page): prefer public file links
            cands = [files[n] for n in ("GeoJSON.zip", "Shapefiles.zip", "Shapefile.zip") if n in files]
            vec = next((f for f in cands if "/catalog/file/get/" in f["url"]), cands[0] if cands else None)
            if not m or not vec or not _in_california(bb):
                continue
            ver = float(m.group(3)) if coll == "pwfdf" else 0.0
            rec = {"id": it["id"], "fire": m.group(1).replace(" Fire", "").strip(), "start": m.group(2),
                   "version": m.group(3) if coll == "pwfdf" else "2024 archive", "collection": coll,
                   "file": vec["name"], "url": vec["url"], "size": vec.get("size"),
                   "bbox": [round(bb[k], 4) for k in ("minX", "minY", "maxX", "maxY")],
                   "page": f"https://www.sciencebase.gov/catalog/item/{it['id']}"}
            key = (rec["fire"].lower(), rec["start"])
            if key not in best or ver > best[key]["_v"]:
                best[key] = {**rec, "_v": ver}
    # the same file is sometimes published under two names (e.g. a complex and one of its fires)
    seen, out = set(), []
    for r in sorted(best.values(), key=lambda r: (r["start"], r["fire"])):
        sig = (r["size"], tuple(r["bbox"]))
        if sig in seen:
            continue
        seen.add(sig)
        out.append({k: v for k, v in r.items() if k != "_v"})
    return out


def _norm_cols(df):
    ren = {}
    for c in df.columns:
        m = re.match(r"^(H|P|V|Vmin|Vmax)_(\d+)mmh(_LG)?$", c)
        if m:
            ren[c] = f"{m.group(1)}_{m.group(2)}{m.group(3) or ''}"
    return df.rename(columns=ren)


def _layer(path: Path, which: str):
    """Read the basins or perimeter layer from a downloaded GeoJSON.zip / Shapefiles.zip (as data, via GDAL)."""
    import zipfile
    import geopandas as gpd
    names = zipfile.ZipFile(path).namelist()
    pick = [n for n in names if re.search(rf"(^|[-_/]){which}\.(geojson|shp)$", n)]
    if not pick:
        return None
    return gpd.read_file(f"zip://{path}!{pick[0]}").to_crs(4326)


def build() -> dict:
    import geopandas as gpd
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    sel = _select()
    log.info("%d California assessments", len(sel))
    basins, perims, index = [], [], []
    for r in sel:
        d = RAWD / r["id"]
        d.mkdir(parents=True, exist_ok=True)
        p = d / r["file"]
        import zipfile
        if p.exists() and not zipfile.is_zipfile(p):
            p.unlink()  # an error page saved in an earlier run
        if not p.exists() or (r["size"] and p.stat().st_size != r["size"]):
            log.info("download %s %s (%s bytes)", r["fire"], r["start"], r["size"])
            tmp = p.with_suffix(".part")
            for k in range(3):
                tmp.write_bytes(_get(r["url"], timeout=600).content)
                if zipfile.is_zipfile(tmp):
                    break
                time.sleep(10 * (k + 1))
            if not zipfile.is_zipfile(tmp):
                log.warning("skip %s: download is not a zip file", r["fire"])
                tmp.unlink()
                continue
            tmp.rename(p)
        try:
            b, per = _layer(p, "basins"), _layer(p, "perimeter")
        except Exception as e:  # noqa: BLE001
            log.warning("skip %s: %s", r["fire"], e)
            continue
        if b is None or b.empty:
            continue
        b = _norm_cols(b)
        storms = sorted(int(c[2:]) for c in b.columns if re.fullmatch(r"H_\d+", c))
        if not storms:
            continue
        ds = min(storms, key=lambda s: abs(s - DESIGN_I15))
        keep = gpd.GeoDataFrame({
            "fire": r["fire"], "fire_start": r["start"], "assessment": r["id"],
            "design_i15": ds,
            "hazard": pd.to_numeric(b[f"H_{ds}"], errors="coerce").fillna(0).astype(int),
            "p": pd.to_numeric(b[f"P_{ds}"], errors="coerce").round(3),
            "vol_m3": pd.to_numeric(b[f"V_{ds}"], errors="coerce").round(-1),
            **{k.lower(): pd.to_numeric(b[k], errors="coerce").round(1) if k in b else np.nan
               for k in ("I15_50", "I15_75", "R60_50", "R60_75")},
        }, geometry=b.geometry.simplify(0.0002, preserve_topology=True), crs=4326)  # ~20 m
        keep = keep[keep.geometry.notna() & ~keep.geometry.is_empty]
        rp = keep.geometry.representative_point()
        keep["clat"], keep["clon"] = rp.y.round(5), rp.x.round(5)
        basins.append(keep)
        if per is not None and not per.empty:
            g = per.geometry.union_all().simplify(0.0002, preserve_topology=True)
            perims.append(gpd.GeoDataFrame({"fire": [r["fire"]], "fire_start": [r["start"]], "assessment": [r["id"]]},
                                           geometry=[g], crs=4326))
        index.append({**r, "basins": int(len(keep)), "design_i15": ds,
                      "high": int((keep.hazard == 3).sum()), "moderate": int((keep.hazard == 2).sum())})
        log.info("%-28s %s v%s  basins=%d high=%d", r["fire"], r["start"], r["version"], len(keep), index[-1]["high"])
    allb = gpd.GeoDataFrame(pd.concat(basins, ignore_index=True), crs=4326)
    allb.to_file(OUT / "basins.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    if perims:
        gpd.GeoDataFrame(pd.concat(perims, ignore_index=True), crs=4326).to_file(
            OUT / "perimeters.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    meta = {"built_utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), "design_i15_mm_h": DESIGN_I15,
            "assessments": index, "source": "USGS emergency post-fire debris-flow hazard assessments (ScienceBase)"}
    (OUT / "index.json").write_text(json.dumps(meta, indent=1))
    return {"assessments": len(index), "basins": int(len(allb))}


# ----------------------------------------------------------------------------- serving
@lru_cache(maxsize=1)
def _data() -> dict:
    p = OUT / "basins.geojson"
    if not p.exists():
        raise FileNotFoundError("debris-flow layer not built: run python -m backend.debris_flow build")
    b = json.loads(p.read_text())
    per = json.loads((OUT / "perimeters.geojson").read_text()) if (OUT / "perimeters.geojson").exists() else \
        {"type": "FeatureCollection", "features": []}
    meta = json.loads((OUT / "index.json").read_text())
    for f in b["features"]:
        pr = f["properties"]
        pr["hazard_label"], pr["color"] = HAZARD.get(pr.get("hazard"), ("Not rated", "#94a3b8"))
    return {"basins": b, "perimeters": per, "meta": meta}


@lru_cache(maxsize=1)
def _tree():
    from shapely.geometry import shape
    from shapely.strtree import STRtree
    feats = _data()["basins"]["features"]
    geoms = [shape(f["geometry"]) for f in feats]
    pgeoms = [shape(f["geometry"]) for f in _data()["perimeters"]["features"]]
    return STRtree(geoms), geoms, STRtree(pgeoms) if pgeoms else None, pgeoms


def _rain1h_mm(lat: float, lon: float) -> Optional[float]:
    """Highest past-hour MRMS total in the 3x3 cells (about 3 km) around a point, mm."""
    from backend import storm
    g = storm.rain_grid(1)
    a = g["inches"]
    r, c = int(round((storm.CROP_LAT0 - lat) / storm._D)), int(round((lon - storm.CROP_LON0) / storm._D))
    w = a[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
    if w.size == 0 or np.all(np.isnan(w)):
        return None
    return round(float(np.nanmax(w)) * 25.4, 1)


_live_cache: dict = {}


def live_layer() -> dict:
    """Basins with their hazard class and the past-hour rain compared with their 60-minute thresholds."""
    from backend import storm
    d = _data()
    try:
        g = storm.rain_grid(1)
        key, valid = g["key"], g["valid_utc"]
    except Exception as e:  # noqa: BLE001
        key, valid, err = None, None, f"{type(e).__name__}: {str(e)[:120]}"
    else:
        err = None
    if _live_cache.get("key") == key and key is not None:
        return _live_cache["out"]
    feats, n50, n75 = [], 0, 0
    for f in d["basins"]["features"]:
        p = dict(f["properties"])
        rain = _rain1h_mm(p["clat"], p["clon"]) if key else None
        p["rain1h_mm"] = rain
        p["over_r60_50"] = bool(rain is not None and p.get("r60_50") and rain >= p["r60_50"])
        p["over_r60_75"] = bool(rain is not None and p.get("r60_75") and rain >= p["r60_75"])
        n50 += p["over_r60_50"]
        n75 += p["over_r60_75"]
        feats.append({"type": "Feature", "geometry": f["geometry"], "properties": p})
    out = {"type": "FeatureCollection", "features": feats, "perimeters": d["perimeters"],
           "rain_valid_utc": valid, "rain_error": err, "basins_over_r60_50": n50, "basins_over_r60_75": n75,
           "fires": [{k: a[k] for k in ("fire", "start", "version", "page", "basins", "high", "moderate")}
                     for a in d["meta"]["assessments"]],
           "design_i15_mm_h": d["meta"]["design_i15_mm_h"], "built_utc": d["meta"]["built_utc"],
           "source": "USGS emergency post-fire debris-flow hazard assessments; past-hour rain from NOAA MRMS"}
    if key:
        _live_cache.update(key=key, out=out)
    return out


def at_point(lat: float, lon: float, near_km: float = 5.0) -> dict:
    """The assessed basin containing the point, or the nearest assessed burn area within near_km."""
    from shapely.geometry import Point
    tree, geoms, ptree, pgeoms = _tree()
    pt = Point(lon, lat)
    feats = _data()["basins"]["features"]
    for i in tree.query(pt, predicate="intersects"):
        p = dict(feats[int(i)]["properties"])
        rain = _rain1h_mm(lat, lon)
        p["rain1h_mm"] = rain
        p["over_r60_50"] = bool(rain is not None and p.get("r60_50") and rain >= p["r60_50"])
        return {"in_basin": True, "basin": {k: p.get(k) for k in (
            "fire", "fire_start", "hazard", "hazard_label", "p", "vol_m3", "design_i15", "i15_50", "i15_75",
            "r60_50", "r60_75", "rain1h_mm", "over_r60_50")}}
    if ptree is not None:
        i = ptree.nearest(pt)
        if i is not None:
            per = _data()["perimeters"]["features"][int(i)]["properties"]
            g = pgeoms[int(i)]
            from shapely.ops import nearest_points
            q = nearest_points(g, pt)[0]
            km = math.hypot((q.x - lon) * 111.32 * math.cos(math.radians(lat)), (q.y - lat) * 110.57)
            if km <= near_km:
                return {"in_basin": False, "nearest_burn_area": {"fire": per["fire"], "fire_start": per["fire_start"],
                                                                 "km": round(km, 1)}}
    return {"in_basin": False}


def status() -> dict:
    d = _data()
    return {"built_utc": d["meta"]["built_utc"], "assessments": len(d["meta"]["assessments"]),
            "basins": len(d["basins"]["features"]),
            "fires": [f"{a['fire']} {a['start']} (v{a['version']})" for a in d["meta"]["assessments"]]}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    print(json.dumps(build() if cmd == "build" else status(), indent=1))
