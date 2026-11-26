"""
Cross-validation with Pyretechnics, step 2. Runs in the Pyretechnics environment (needs only numpy and pyretechnics;
it does not import our code). Reads every <name>.npz in <dir> and writes <name>.pyretechnics.npz next to it:

  - per-cell head-fire behaviour (spread rate m/min, flame length m, fire type) for every weather condition;
  - if the level-set spread API is found, the arrival time from the same origin (otherwise skipped, reported).

    python scripts/firesim/xval_pyretechnics.py <dir>
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pyretechnics
from pyretechnics.space_time_cube import SpaceTimeCube
import pyretechnics.burn_cells as bc


def cubes(d, cond):
    h, w = d["fuel"].shape
    shape = (1, h, w)
    ws, wd, d1, d10, d100, herb, woody = cond
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    return {
        "slope": SpaceTimeCube(shape, f32(np.tan(np.radians(d["slope_deg"])))),  # rise / run
        "aspect": SpaceTimeCube(shape, f32(np.where(d["aspect_deg"] < 0, 0, d["aspect_deg"]))),
        "fuel_model": SpaceTimeCube(shape, f32(d["fuel"])),
        "canopy_cover": SpaceTimeCube(shape, f32(d["cc_pct"] / 100.0)),  # fraction
        "canopy_height": SpaceTimeCube(shape, f32(d["ch_m"])),
        "canopy_base_height": SpaceTimeCube(shape, f32(d["cbh_m"])),
        "canopy_bulk_density": SpaceTimeCube(shape, f32(d["cbd"])),
        "wind_speed_10m": SpaceTimeCube(shape, np.float32(ws * 3.6)),  # km/h
        "upwind_direction": SpaceTimeCube(shape, np.float32(wd)),  # direction the wind blows from
        "fuel_moisture_dead_1hr": SpaceTimeCube(shape, np.float32(d1)),
        "fuel_moisture_dead_10hr": SpaceTimeCube(shape, np.float32(d10)),
        "fuel_moisture_dead_100hr": SpaceTimeCube(shape, np.float32(d100)),
        "fuel_moisture_live_herbaceous": SpaceTimeCube(shape, np.float32(herb)),
        "fuel_moisture_live_woody": SpaceTimeCube(shape, np.float32(woody)),
        "foliar_moisture": SpaceTimeCube(shape, np.float32(1.0)),
        "fuel_spread_adjustment": SpaceTimeCube(shape, np.float32(1.0)),
        "weather_spread_adjustment": SpaceTimeCube(shape, np.float32(1.0)),
    }


def spread(d, cond, stc):
    """Level-set spread from the origin. The public entry point differs between versions, so look for it."""
    import pyretechnics.eulerian_level_set as els
    h, w = d["fuel"].shape
    minutes = float(d["spread_minutes"])
    r0, c0 = (int(x) for x in d["origin_rc"])
    if hasattr(els, "spread_fire_with_phi_field"):
        phi = np.ones((h, w), dtype=np.float32)
        phi[r0, c0] = -1.0
        sig = inspect.signature(els.spread_fire_with_phi_field)
        kw = {}
        for name in sig.parameters:
            if name in ("space_time_cubes",):
                kw[name] = stc
            elif name in ("phi_matrix", "phi"):
                kw[name] = phi
            elif name == "cube_resolution":
                kw[name] = (minutes, float(d["cell_m"]), float(d["cell_m"]))
            elif name == "start_time":
                kw[name] = 0.0
            elif name == "max_duration":
                kw[name] = minutes
        out = els.spread_fire_with_phi_field(**kw)
        return np.asarray(out["time_of_arrival"]), "spread_fire_with_phi_field"
    if hasattr(els, "SpreadState") and hasattr(els, "spread_one_timestep"):
        return None, ("found SpreadState/spread_one_timestep but no one-call entry point: "
                      f"signature {inspect.signature(els.spread_one_timestep)}; adapt this function")
    return None, "no spread entry point found in pyretechnics.eulerian_level_set"


def main(d_in):
    print("pyretechnics", getattr(pyretechnics, "__version__", "?"), "from", pyretechnics.__file__)
    for p in sorted(Path(d_in).glob("*.npz")):
        if p.name.endswith(".pyretechnics.npz"):
            continue
        d = dict(np.load(p))
        out, notes = {}, []
        for k, cond in enumerate(d["conditions"]):
            stc = cubes(d, cond)
            r = bc.burn_all_cells_as_head_fire(stc, 0)
            out[f"c{k}_ros"] = np.asarray(r["spread_rate"])
            out[f"c{k}_fl"] = np.asarray(r["flame_length"])
            out[f"c{k}_fire_type"] = np.asarray(r["fire_type"])
            out[f"c{k}_dir"] = np.asarray(r["spread_direction"])
            try:
                toa, how = spread(d, cond, stc)
                if toa is not None:
                    out[f"c{k}_arrival"] = toa
                notes.append(f"c{k} spread: {how}")
            except Exception as e:  # noqa: BLE001
                notes.append(f"c{k} spread failed: {type(e).__name__}: {e}")
        np.savez_compressed(p.with_suffix(".pyretechnics.npz"), notes=np.array(notes), **out)
        print("wrote", p.with_suffix(".pyretechnics.npz"))
        for n in notes:
            print("  ", n)


if __name__ == "__main__":
    main(sys.argv[1])
