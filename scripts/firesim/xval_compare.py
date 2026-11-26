"""
Cross-validation with Pyretechnics, step 3 (our environment): compare our fire behaviour and spread with
Pyretechnics on the same landscapes and weather, and write <dir>/comparison.md.

    python scripts/firesim/xval_compare.py <dir>
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.firesim import fuels  # noqa: E402


def stats(a, b, mask):
    a, b = a[mask], b[mask]
    if not len(a):
        return "no cells"
    rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-6)
    r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
    return (f"n={len(a)}, median ratio ours/pyre {np.median(a / np.maximum(b, 1e-6)):.3f}, "
            f"median |rel diff| {np.median(rel):.3f}, p90 {np.percentile(rel, 90):.3f}, r={r:.3f}")


def main(d_in):
    lines = ["# Our fire model vs Pyretechnics", ""]
    for p in sorted(Path(d_in).glob("*.pyretechnics.npz")):
        name = p.name.replace(".pyretechnics.npz", "")
        d = dict(np.load(Path(d_in) / f"{name}.npz"))
        q = dict(np.load(p))
        burn = np.isin(d["fuel"], list(fuels.FBFM40))
        lines += [f"## {name} ({d['fuel'].shape[0]} x {d['fuel'].shape[1]} cells)", ""]
        lines += [f"- {n}" for n in q.get("notes", [])]
        for k, cond in enumerate(d["conditions"]):
            lines.append(f"\n**Condition {k}**: wind {cond[0]:g} m/s from {cond[1]:g} deg, 1-h {cond[2]:.2f}, "
                         f"100-h {cond[4]:.2f}, herb {cond[5]:.2f}, woody {cond[6]:.2f}")
            ros_o, ros_p = d[f"ours_c{k}_ros"], q[f"c{k}_ros"]
            fl_o, fl_p = d[f"ours_c{k}_fl"], q[f"c{k}_fl"]
            surf = burn & (q[f"c{k}_fire_type"] <= 1) & (d[f"ours_c{k}_crown"] == 0)
            lines.append(f"- head spread rate, surface fire in both: {stats(ros_o, ros_p, surf & (ros_p > 0))}")
            lines.append(f"- flame length, surface fire in both: {stats(fl_o, fl_p, surf & (fl_p > 0))}")
            # fire type agreement (pyretechnics 0 none, 1 surface, 2 passive, 3 active; ours 0 surface, 1 torching,
            # 2 active)
            ft_p = np.where(q[f"c{k}_fire_type"] >= 2, q[f"c{k}_fire_type"] - 1, 0)
            agree = (ft_p == d[f"ours_c{k}_crown"])[burn].mean()
            lines.append(f"- fire type (surface / passive / active) agrees on {agree:.1%} of burnable cells; "
                         f"crown cells ours {(d[f'ours_c{k}_crown'] > 0)[burn].mean():.1%}, "
                         f"pyretechnics {(ft_p > 0)[burn].mean():.1%}")
            # worst fuel models by spread-rate ratio
            worst = []
            for code in np.unique(d["fuel"][surf & (ros_p > 0)]):
                m = surf & (ros_p > 0) & (d["fuel"] == code)
                worst.append((abs(np.log(np.median(ros_o[m] / ros_p[m]))), fuels.name(int(code)),
                              float(np.median(ros_o[m] / ros_p[m])), int(m.sum())))
            worst.sort(reverse=True)
            lines.append("- largest spread-rate ratios by fuel model: " +
                         ", ".join(f"{n} {r:.2f} ({c} cells)" for _, n, r, c in worst[:4]))
            if f"c{k}_arrival" in q:
                a_o, a_p = d[f"ours_c{k}_arrival"], q[f"c{k}_arrival"]
                T = float(d["spread_minutes"])
                bo, bp = np.isfinite(a_o) & (a_o <= T), np.isfinite(a_p) & (a_p <= T)
                inter = (bo & bp).sum()
                lines.append(f"- burned area after {T:.0f} min: ours {bo.sum()} cells, pyretechnics {bp.sum()} cells, "
                             f"Sorensen {2 * inter / max(bo.sum() + bp.sum(), 1):.3f}")
    Path(d_in, "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
