"""
Cross-validation with Pyretechnics, step 1 (our environment): export landscapes, weather conditions and our own
fire behaviour to one .npz per landscape.

    python scripts/firesim/xval_export.py --out <dir>
Then, in the Pyretechnics environment:   python scripts/firesim/xval_pyretechnics.py <dir>
Then, back here:                         python scripts/firesim/xval_compare.py <dir>
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.firesim import fuels  # noqa: E402
from backend.firesim.replay import landscape as replay_landscape  # noqa: E402
from backend.firesim.spread import Grid, Weather, behaviour  # noqa: E402

# Landscapes: grass/shrub/urban edge (San Bruno, current fuels) and a forested town before a crown fire
# (Paradise, LANDFIRE 2016, i.e. before the 2018 Camp Fire)
LANDSCAPES = {"san_bruno": ((-122.47, 37.60, -122.42, 37.64), 2025),
              "paradise_pre2018": ((-121.64, 39.73, -121.57, 39.79), 2016)}
# Weather conditions: (10-m wind m/s, wind from deg, 1-h, 10-h, 100-h, herb, woody) moisture as fractions
CONDITIONS = [(2.0, 315, 0.08, 0.09, 0.12, 0.60, 0.90), (5.0, 315, 0.06, 0.07, 0.10, 0.30, 0.70),
              (10.0, 45, 0.04, 0.05, 0.08, 0.30, 0.70), (15.0, 45, 0.03, 0.04, 0.06, 0.30, 0.60)]
SPREAD_MINUTES = 180


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, (bbox, year) in LANDSCAPES.items():
        land, tr, used = replay_landscape(bbox, year)
        h, w = land["fuel"].shape
        burnable = np.isin(land["fuel"], list(fuels.FBFM40))
        grid = Grid(burnable, tr.a)
        ours = {}
        rb, cb = np.nonzero(burnable)
        origin = int(np.argmin((rb - h / 2) ** 2 + (cb - w / 2) ** 2))
        origin_rc = (int(rb[origin]), int(cb[origin]))
        for k, (ws, wd, d1, d10, d100, herb, woody) in enumerate(CONDITIONS):
            wx = Weather(wind_ms=ws, wind_from_deg=wd, d1=d1, d10=d10, d100=d100, herb=herb, woody=woody)
            fb = behaviour(land, wx)
            ours[f"c{k}_ros"] = fb["ros"]; ours[f"c{k}_fl"] = fb["fl"]; ours[f"c{k}_crown"] = fb["crown"]
            ours[f"c{k}_dir"] = np.degrees(fb["dir"]) % 360
            t, _ = grid.arrival(grid.weights(fb), [origin_rc[0] * w + origin_rc[1]], SPREAD_MINUTES)
            ours[f"c{k}_arrival"] = t[0].reshape(h, w)
        np.savez_compressed(
            out / f"{name}.npz", fuel=land["fuel"].astype(np.int32), slope_deg=land["slope_deg"],
            aspect_deg=land["aspect_deg"], cc_pct=land["cc"], ch_m=land["ch_m"], cbh_m=land["cbh_m"], cbd=land["cbd"],
            cell_m=float(tr.a), conditions=np.array(CONDITIONS), origin_rc=np.array(origin_rc),
            spread_minutes=float(SPREAD_MINUTES), **{f"ours_{k}": v for k, v in ours.items()})
        print("wrote", out / f"{name}.npz", (h, w), "inputs:", used["fuel"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    main(Path(ap.parse_args().out))
