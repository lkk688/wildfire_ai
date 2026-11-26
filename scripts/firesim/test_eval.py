"""
Test-fire evaluation under the frozen protocol v2 (docs/FIRE_SPREAD.md, "Historical replays"). No fitting of any
kind on the test fires except the planned leave-one-fire-out VLM + simulation combination.

  H2   24-h simulated area covers >= 50% of the final perimeter.
  H1a  regional structures: AUROC(sim_burned_share_100m) > AUROC(base_fuel_share_100m), 1-km block 90% CI above 0.
  2nd  DINS-surveyed structures: simulation, density and the pre-fire VLM scores; VLM + simulation.

    python scripts/firesim/test_eval.py [--out report.md]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend.firesim.replay import FIRES, OUT, Protocol  # noqa: E402
from structure_features import auc, block_boot_diff, fire_features  # noqa: E402

PRIMARY, BASELINE, DENSITY = "sim_burned_share_100m", "base_fuel_share_100m", "base_density_50m"
ROOT = Path(__file__).resolve().parents[2]
VLM_RUNS = {"sonnet": "pilot_sonnet_diag", "haiku": "pilot_haiku_diag", "qwen38": "pilot_qwen38_diag"}


def gid(s):
    return str(s).strip("{}").lower()


def vlm_scores():
    """Pre-fire VLM p_destroyed (image evidence, neutral context) on the VLM test buildings, per model."""
    out = {}
    for name, run in VLM_RUNS.items():
        p = ROOT / "output/experiments/vlm_conditions" / run / "raw.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(x) for x in p.open()]
        rows = [r for r in rows if r["evidence"] == "image" and r["context"] == "neutral" and r.get("parse_ok")]
        out[name] = {gid(r["global_id"]): float(r["p_destroyed"]) for r in rows}
    return out


def main(out_path):
    prm = Protocol()
    assert prm.spot_k == 100.0, "protocol v2 is not the default"
    tests = [k for k, v in FIRES.items() if v["role"] == "test" and (OUT / k / "runs.npz").exists()]
    L = ["# Fire replay, test fires (protocol v2, run once)", ""]
    # H2
    L += ["## H2: perimeter coverage after 24 h", "", "| fire | simulated ha | final perimeter ha (in window) | "
          "share of perimeter burned | share of simulation inside | Sorensen | H2 |", "|---|---|---|---|---|---|---|"]
    for k in tests:
        r = json.loads((OUT / k / "result.json").read_text())
        p = r.get("perimeter", {})
        L.append(f"| {k} | {p.get('sim_ha')} | {p.get('final_perimeter_ha_in_window')} | "
                 f"{p.get('share_of_perimeter_burned')} | {p.get('share_of_sim_inside_perimeter')} | {p.get('sorensen')} | "
                 f"{'holds' if p.get('share_of_perimeter_burned', 0) >= 0.5 else 'fails'} |")
    # H1a
    L += ["", f"## H1a: regional structures, `{PRIMARY}` vs `{BASELINE}`", "",
          "| fire | structures (destroyed) | simulation | baseline | difference [90% CI, 1-km blocks] | H1a |",
          "|---|---|---|---|---|---|"]
    feats = {}
    for k in tests:
        df = fire_features(k, OUT / k, prm, "regional")
        df.to_parquet(OUT / k / "structure_features_regional.parquet")
        y = df["destroyed"].to_numpy()
        a1, a2 = auc(y, df[PRIMARY].to_numpy()), auc(y, df[BASELINE].to_numpy())
        lo, hi = block_boot_diff(y, df[PRIMARY].to_numpy(), df[BASELINE].to_numpy(), df["x"].to_numpy(),
                                 df["y"].to_numpy())
        L.append(f"| {k} | {len(df)} ({int(y.sum())}) | {a1:.3f} | {a2:.3f} | {a1 - a2:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                 f"{'holds' if lo > 0 else 'fails'} |")
    # secondary: DINS-surveyed structures
    L += ["", "## Secondary: DINS-surveyed structures (inside the fire)", "",
          "| fire | structures (destroyed) | " + " | ".join(
              ["sim_exposed", PRIMARY, "sim_neighbours_exposed_50m", DENSITY, "base_near_fuel", BASELINE]) +
          f" | {PRIMARY} - {DENSITY} [90% CI] |", "|---" * 9 + "|"]
    for k in tests:
        df = fire_features(k, OUT / k, prm, "dins")
        df.to_parquet(OUT / k / "structure_features_dins.parquet")
        feats[k] = df
        y = df["destroyed"].to_numpy()
        cells = [f"{auc(y, df[c].to_numpy()):.3f}" for c in
                 ["sim_exposed", PRIMARY, "sim_neighbours_exposed_50m", DENSITY, "base_near_fuel", BASELINE]]
        lo, hi = block_boot_diff(y, df[PRIMARY].to_numpy(), df[DENSITY].to_numpy(), df["x"].to_numpy(),
                                 df["y"].to_numpy())
        d = auc(y, df[PRIMARY].to_numpy()) - auc(y, df[DENSITY].to_numpy())
        L.append(f"| {k} | {len(df)} ({int(y.sum())}) | " + " | ".join(cells) + f" | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    # VLM link
    vlm = vlm_scores()
    L += ["", "## Secondary: VLM test buildings (pre-fire image, neutral context)", "",
          "AUROC on the buildings that have both a VLM score and a DINS record. Combination: logistic regression on "
          "within-fire percentile ranks of the VLM score and the simulation score, trained on the other test fire.", "",
          "| model | fire | n (destroyed) | VLM | simulation | density | VLM + simulation |", "|---|---|---|---|---|---|---|"]
    for name, sc in vlm.items():
        sub = {}
        for k in tests:
            df = feats[k].copy()
            df["gid"] = df["GLOBALID"].map(gid)
            df["vlm"] = df["gid"].map(sc)
            sub[k] = df.dropna(subset=["vlm"])
        for k in tests:
            df = sub[k]
            if len(df) < 5 or df["destroyed"].nunique() < 2:
                L.append(f"| {name} | {k} | {len(df)} | | | | |")
                continue
            rk = lambda d, c: (d[c].rank() - 0.5) / len(d)  # noqa: E731
            other = [o for o in tests if o != k and len(sub[o]) >= 5 and sub[o]["destroyed"].nunique() == 2]
            comb = ""
            if other:
                tr = pd.concat([pd.DataFrame({"v": rk(sub[o], "vlm"), "s": rk(sub[o], PRIMARY),
                                              "y": sub[o]["destroyed"]}) for o in other])
                m = LogisticRegression().fit(tr[["v", "s"]], tr["y"])
                comb = f"{auc(df['destroyed'].to_numpy(), m.decision_function(np.c_[rk(df, 'vlm'), rk(df, PRIMARY)])):.3f}"
            y = df["destroyed"].to_numpy()
            L.append(f"| {name} | {k} | {len(df)} ({int(y.sum())}) | {auc(y, df['vlm'].to_numpy()):.3f} | "
                     f"{auc(y, df[PRIMARY].to_numpy()):.3f} | {auc(y, df[DENSITY].to_numpy()):.3f} | {comb} |")
    text = "\n".join(L)
    print(text)
    if out_path:
        Path(out_path).write_text(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    main(ap.parse_args().out)
