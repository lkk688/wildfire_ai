"""
Structure-level features from saved fire replays (backend/firesim/replay.py, runs.npz) and a leave-one-fire-out test of
whether the simulation adds information beyond pre-fire baselines.

Features are computed around every DINS structure, averaged over the ensemble runs. None of them uses a label or a
DINS inspector attribute. Within each fire every feature is turned into a percentile rank, so models compare
structures within a fire, which is what the per-fire AUROC measures.

    python scripts/firesim/structure_features.py [--tag _spot100] [--universe dins|regional] [--out report.md]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.firesim.replay import FIRES, OUT, Protocol  # noqa: E402

BASELINE = ["base_density_50m", "base_density_100m", "base_near_fuel", "base_fuel_share_100m", "base_near_origin"]
SIM = ["sim_exposed", "sim_first_exposure", "sim_heat_100m", "sim_flame_max_60m", "sim_crown_200m", "sim_ember_100m",
       "sim_burned_share_100m", "sim_neighbours_exposed_50m"]


def disk_offsets(radius_m, cell_m):
    r = int(np.ceil(radius_m / cell_m))
    dr, dc = np.mgrid[-r:r + 1, -r:r + 1]
    keep = np.hypot(dr, dc) * cell_m <= radius_m
    return dr[keep], dc[keep]


def around(raster, br, bc, offs, how="sum"):
    """Sum (or max) of raster within a disk around each structure cell; cells outside the grid count as 0."""
    h, w = raster.shape
    dr, dc = offs
    r = br[:, None] + dr[None, :]
    c = bc[:, None] + dc[None, :]
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    v = np.where(ok, raster[np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)], 0)
    return v.max(1) if how == "max" else v.sum(1)


def structure_points(key, d_run, universe):
    """Structures to score. 'dins': DINS-surveyed structures only (conditional on the fire reaching the area).
    'regional': DINS structures plus Microsoft footprints outside the final perimeter (not destroyed). Footprints
    inside the perimeter without a DINS record have an unknown outcome and are left out, and so are footprints within
    20 m of a DINS point (the same building, or a rebuilt one: the footprints are from imagery after 2017-2018 fires)."""
    st = pd.read_parquet(d_run / "structure_scores.parquet")[["GLOBALID", "destroyed", "x", "y"]]
    if universe == "dins":
        return st
    from pyproj import Transformer
    from shapely.ops import transform as stf
    import shapely
    from backend.geodata import vectors
    from backend.firesim.replay import fire_info
    res = json.loads((d_run / "result.json").read_text())
    f = fire_info(key)
    to = Transformer.from_crs(4326, 3310, always_xy=True)
    g = vectors.query("buildings", res["bbox"])
    c = g.geometry.representative_point()
    x, y = to.transform(c.x.to_numpy(), c.y.to_numpy())
    keep = np.ones(len(x), bool)
    if f["perimeter"] is not None:
        per = stf(lambda a, b: to.transform(a, b), f["perimeter"])
        keep &= ~shapely.contains_xy(per, x, y)
    d, _ = cKDTree(st[["x", "y"]].to_numpy()).query(np.c_[x, y], distance_upper_bound=20.0)
    keep &= ~np.isfinite(d)
    extra = pd.DataFrame({"GLOBALID": None, "destroyed": 0, "x": x[keep], "y": y[keep]})
    return pd.concat([st, extra], ignore_index=True)


def fire_features(key, d_run, prm, universe="dins"):
    from scipy.ndimage import distance_transform_edt
    z = np.load(d_run / "runs.npz")
    h, w = (int(v) for v in z["shape"])
    cell = float(z["cell_m"])
    burnable = z["burnable"].reshape(h, w)
    a, _, c0, _, e, f0 = json.loads((d_run / "transform.json").read_text())
    st = structure_points(key, d_run, universe)
    rr, cc = (st["y"].to_numpy() - f0) / e, (st["x"].to_numpy() - c0) / a
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    if universe != "dins":  # DINS points keep the replay's clipping, so both universes share them
        st = st[inside | st["GLOBALID"].notna()].reset_index(drop=True)
        rr, cc = (st["y"].to_numpy() - f0) / e, (st["x"].to_numpy() - c0) / a
    br, bc = np.clip(rr.astype(int), 0, h - 1), np.clip(cc.astype(int), 0, w - 1)
    pts = np.c_[st["x"].to_numpy(), st["y"].to_numpy()]
    res = json.loads((d_run / "result.json").read_text())
    from pyproj import Transformer
    ox, oy = Transformer.from_crs(4326, 3310, always_xy=True).transform(*res["origin"])
    tree = cKDTree(pts)
    nb50 = tree.query_ball_point(pts, 50.0)
    o30, o60, o100, o200 = (disk_offsets(r, cell) for r in (30, 60, 100, 200))
    n_o100 = len(o100[0])
    feats = {k: [] for k in SIM}
    for t, fl, cr, em in zip(z["t"], z["fl"], z["crown"], z["ember"]):
        t, fl, cr, em = (a.reshape(h, w) for a in (t, fl, cr, em))
        fl = fl.astype(np.float32)
        burned = np.isfinite(t)
        # same exposure definition as the replay: flames >= flame_m, or embers reaching a non-burnable (urban) cell
        flaming = burned & ((fl >= prm.flame_m) | ~burnable)
        exposed = around(flaming.astype(np.int32), br, bc, o30) > 0
        tf = np.where(flaming, t, np.inf)
        first = -around(-tf, br, bc, o30, "max")  # min arrival of flaming cells within 30 m
        heat = np.where(burned & burnable, fl ** 2.17, 0.0)  # fireline intensity is proportional to FL^(1/0.46)
        feats["sim_exposed"].append(exposed)
        feats["sim_first_exposure"].append(-np.where(np.isfinite(first), first, prm.hours * 60 + 1))
        feats["sim_heat_100m"].append(around(heat, br, bc, o100))
        feats["sim_flame_max_60m"].append(around(np.where(burned, fl, 0), br, bc, o60, "max"))
        feats["sim_crown_200m"].append(around((burned & (cr > 0)).astype(np.int32), br, bc, o200))
        feats["sim_ember_100m"].append(around(em.astype(np.float32), br, bc, o100))
        feats["sim_burned_share_100m"].append(around((burned & burnable).astype(np.int32), br, bc, o100) / n_o100)
        feats["sim_neighbours_exposed_50m"].append(np.array([exposed[j].sum() - exposed[i] for i, j in enumerate(nb50)]))
    out = pd.DataFrame({k: np.mean(v, axis=0) for k, v in feats.items()})
    out["base_density_50m"] = [len(j) - 1 for j in nb50]
    out["base_density_100m"] = [len(j) - 1 for j in tree.query_ball_point(pts, 100.0)]
    out["base_near_fuel"] = -distance_transform_edt(~burnable, sampling=cell)[br, bc]
    out["base_fuel_share_100m"] = around(burnable.astype(np.int32), br, bc, o100) / n_o100
    out["base_near_origin"] = -np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
    out["destroyed"] = st["destroyed"].to_numpy()
    out["x"], out["y"] = pts[:, 0], pts[:, 1]
    out["GLOBALID"] = st["GLOBALID"].to_numpy()
    return out


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def boot_diff(y, a, b, n=500, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    ds = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        ds.append(auc(y[i], a[i]) - auc(y[i], b[i]))
    return np.percentile(ds, [5, 95])


def block_boot_diff(y, a, b, x, yy, block_m=1000.0, n=500, seed=0):
    """90% interval of AUROC(a) - AUROC(b), resampling 1-km spatial blocks (structures nearby are not independent)."""
    rng = np.random.default_rng(seed)
    blk = pd.factorize(pd.Series(np.floor(x / block_m)).astype(int).astype(str) + "_" +
                       pd.Series(np.floor(yy / block_m)).astype(int).astype(str))[0]
    members = pd.Series(np.arange(len(y))).groupby(blk).apply(np.array).to_list()
    ds = []
    for _ in range(n):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        ds.append(auc(y[i], a[i]) - auc(y[i], b[i]))
    return np.nanpercentile(ds, [5, 95])


def pct(df, cols):
    return pd.DataFrame({c: (rankdata(df[c]) - 0.5) / len(df) for c in cols}, index=df.index)


def lofo(data, cols):
    """Leave-one-fire-out logistic regression on within-fire percentile ranks; returns held-out scores per fire."""
    out = {}
    for f in data:
        tr = [k for k in data if k != f]
        X = np.vstack([pct(data[k], cols).to_numpy() for k in tr])
        y = np.concatenate([data[k]["destroyed"].to_numpy() for k in tr])
        wts = np.concatenate([np.full(len(data[k]), 1.0 / len(data[k])) for k in tr])  # each fire weighs the same
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X, y, sample_weight=wts * len(y) / len(tr))
        out[f] = m.decision_function(pct(data[f], cols).to_numpy())
    return out


def main(tag, out_path, universe="dins", primary=None, baseline=None):
    prm = Protocol()
    data = {}
    for key, v in FIRES.items():
        d = OUT / (key + tag)
        if v["role"] != "dev" or not (d / "runs.npz").exists():
            continue
        data[key] = fire_features(key, d, prm, universe)
        data[key].to_parquet(d / f"structure_features_{universe}.parquet")
    if not data:
        sys.exit(f"no dev fire with runs.npz for tag {tag!r}")
    lines = [f"# Structure-level features, dev fires, runs `{tag}`, structures: {universe}", "",
             "Structures (destroyed): " + ", ".join(f"{k} {len(v)} ({int(v['destroyed'].sum())})"
                                                    for k, v in data.items()), "",
             "Per-fire AUROC (destroyed vs survived among DINS-surveyed structures) of each feature alone.", ""]
    fires = list(data)
    lines += ["| feature | " + " | ".join(fires) + " | mean |", "|---" * (len(fires) + 2) + "|"]
    for c in BASELINE + SIM:
        a = [auc(data[f]["destroyed"].to_numpy(), data[f][c].to_numpy()) for f in fires]
        lines.append(f"| {c} | " + " | ".join(f"{x:.3f}" for x in a) + f" | {np.nanmean(a):.3f} |")
    models = {"baselines": BASELINE, "simulation": SIM, "baselines + simulation": BASELINE + SIM}
    held = {m: lofo(data, cols) for m, cols in models.items()}
    lines += ["", "Leave-one-fire-out logistic regression (fit on the other dev fires, scored on the held-out fire).", "",
              "| model | " + " | ".join(fires) + " | mean |", "|---" * (len(fires) + 2) + "|"]
    for m in models:
        a = [auc(data[f]["destroyed"].to_numpy(), held[m][f]) for f in fires]
        lines.append(f"| {m} | " + " | ".join(f"{x:.3f}" for x in a) + f" | {np.mean(a):.3f} |")
    lines.append("| (baselines + simulation) - baselines, 90% CI | " + " | ".join(
        "[{:+.3f}, {:+.3f}]".format(*boot_diff(data[f]["destroyed"].to_numpy(), held["baselines + simulation"][f],
                                               held["baselines"][f])) for f in fires) + " | |")
    if primary and baseline:
        lines += ["", f"Single pre-specified scores: `{primary}` vs `{baseline}`, 90% CI from 1-km spatial blocks.", "",
                  "| fire | " + primary + " | " + baseline + " | difference [90% CI] |", "|---|---|---|---|"]
        for f in fires:
            df = data[f]
            yv = df["destroyed"].to_numpy()
            a1, a2 = auc(yv, df[primary].to_numpy()), auc(yv, df[baseline].to_numpy())
            lo, hi = block_boot_diff(yv, df[primary].to_numpy(), df[baseline].to_numpy(), df["x"].to_numpy(),
                                     df["y"].to_numpy())
            lines.append(f"| {f} | {a1:.3f} | {a2:.3f} | {a1 - a2:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    # coefficients on all dev fires (what would be frozen for the test fires)
    cols = BASELINE + SIM
    X = np.vstack([pct(data[k], cols).to_numpy() for k in fires])
    y = np.concatenate([data[k]["destroyed"].to_numpy() for k in fires])
    wts = np.concatenate([np.full(len(data[k]), 1.0 / len(data[k])) for k in fires])
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X, y, sample_weight=wts * len(y) / len(fires))
    lines += ["", "Coefficients, baselines + simulation, all dev fires: " +
              ", ".join(f"{c} {b:+.2f}" for c, b in zip(cols, m.coef_[0]))]
    text = "\n".join(lines)
    print(text)
    if out_path:
        Path(out_path).write_text(text + "\n")
        (Path(out_path).with_suffix(".json")).write_text(json.dumps(
            {"tag": tag, "fires": fires, "coef": dict(zip(cols, m.coef_[0].tolist())),
             "intercept": float(m.intercept_[0])}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_spot100")
    ap.add_argument("--universe", choices=["dins", "regional"], default="dins")
    ap.add_argument("--primary", help="pre-specified simulation score for the single-score comparison")
    ap.add_argument("--baseline", help="pre-specified baseline for the single-score comparison")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.tag, a.out, a.universe, a.primary, a.baseline)
