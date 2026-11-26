"""
Table of fire replays (backend/firesim/replay.py results): perimeter overlap and structure-level AUROC per fire and
spotting setting.

    python scripts/firesim/replay_summary.py [--out table.md]
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.firesim.replay import OUT  # noqa: E402

SHORT = {"sim_exposed_share": "sim exposed", "sim_house_to_house_share": "sim +h2h",
         "sim_first_exposure_min (earlier = higher)": "sim first", "baseline_near_wildland_fuel (closer = higher)":
         "near fuel", "baseline_structures_within_50m": "density", "baseline_near_origin (closer = higher)": "near origin"}


def main(out=None):
    rows = []
    for p in sorted(OUT.glob("*/result.json")):
        r = json.loads(p.read_text())
        k = r["protocol"].get("spot_k", 0)
        per = r.get("perimeter", {})
        rows.append((r["fire"], r["role"], k, r["structures"], r["destroyed"], per, r["auroc"], r["exposed_any_run"],
                     p.parent.name))
    lines = ["| fire | role | spot k | structures (destroyed) | perimeter burned | sim inside perim. | Sorensen | "
             + " | ".join(SHORT.values()) + " | exposed: destroyed / survived |",
             "|---" * (8 + len(SHORT)) + "|"]
    for fire, role, k, n, nd, per, au, ex, d in sorted(rows, key=lambda x: (x[0], x[2])):
        cells = [f"{au[key]['auroc']:.3f}" if key in au else "" for key in SHORT]
        lines.append(f"| {fire} | {role} | {k:g} | {n} ({nd}) | {per.get('share_of_perimeter_burned', '')} | "
                     f"{per.get('share_of_sim_inside_perimeter', '')} | {per.get('sorensen', '')} | "
                     + " | ".join(cells) + f" | {ex['destroyed']} / {ex['survived']} |")
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    main(ap.parse_args().out)
