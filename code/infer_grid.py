"""Work out the lat/lon of a model whose files have y/x dimensions without
coordinates (DVM_DOS_TEM: y=123, x=720), by matching where it has data
against a land mask from models with known lat/lon on the same spacing.

A land-surface model only has values on land. At the right placement almost
every one of its data cells falls on land in the reference mask; at a wrong
row offset, orientation or longitude start, many fall on ocean. Every
placement is scored, for several reference models, and the result is printed
as a ready-to-paste wiemip_io.GRID_OVERRIDES entry.

Only one time step of each model is read.

Notebook:
    import infer_grid
    best = infer_grid.main("DVM_DOS_TEM", forcing="ukesm", simulation="hl")

Terminal:
    python code/infer_grid.py DVM_DOS_TEM --forcing ukesm --simulation hl
"""

from __future__ import annotations

import argparse

import numpy as np
import xarray as xr

import wiemip_io

# Models seen with global regular 0.5 deg lat/lon grids, and a variable that is
# defined on land only. The first few found with matching spacing are used.
REFERENCES = [
    ("LPJ_GUESS", "cVeg"), ("BiomeE", "cVeg"), ("TEM", "cVeg"), ("VISIT_UT", "cVeg"),
    ("LPJ_EOSIM", "cVeg"), ("EDv3", "cVeg"), ("DLEM", "cVeg"),
    ("BiomeE", "soilT"), ("TEM", "soilT"), ("VISIT_UT", "soilT"),
]


def _valid(a: np.ndarray) -> np.ndarray:
    """Cells holding real data (not NaN and not a fill value such as -1e5, -9999, 1e20)."""
    a = np.asarray(a, dtype="f8")
    return np.isfinite(a) & (a > -9000.0) & (a < 1.0e9)


def _first_slice(path: str, names) -> xr.DataArray | None:
    """First time step (first level) of a variable, read on its own."""
    with xr.open_dataset(path, decode_times=False) as ds:
        name = next((n for n in names if n in ds), None)
        if name is None:
            return None
        v = ds[name]
        for d in v.dims:
            if "time" in d or d in ("layer", "levgrnd", "depth", "pft", "pool", "solth", "lev"):
                v = v.isel({d: 0})
        return v.load()


def target_mask(model: str, forcing: str, simulation: str, variables=("alt", "cSoil", "cVeg", "soilT")):
    """(valid-data mask (y, x) as stored, variable used)."""
    for var in variables:
        try:
            f = wiemip_io.retrieve(var, model, forcing, simulation)
            s = _first_slice(str(f.path), (var, "ALT", "tsl"))
        except FileNotFoundError:
            continue
        if s is not None and s.ndim == 2:
            return _valid(s.values), var
    raise FileNotFoundError(f"{model}: none of {variables} could be read as a 2-D field")


def reference_masks(forcing: str, simulation: str, nx: int, max_refs: int = 3):
    """[(name, lat ascending, lon 0-360 ascending, land mask (lat, lon))] on nx longitudes."""
    out, seen = [], set()
    for model, var in REFERENCES:
        if model in seen or len(out) >= max_refs:
            continue
        try:
            f = wiemip_io.retrieve(var, model, forcing, simulation)
            s = _first_slice(str(f.path), (var,))
        except Exception:
            continue
        if s is None:
            continue
        s = wiemip_io.standardise(s)
        if set(s.dims) != {"lat", "lon"} or s.sizes["lon"] != nx:
            continue
        s = s.transpose("lat", "lon")
        dlat = np.diff(s.lat.values)
        if not np.allclose(dlat, dlat[0], atol=1e-3) or not np.isclose(abs(dlat[0]), 360.0 / nx, atol=1e-3):
            continue                                   # needs a regular grid at the same spacing
        out.append((f"{model}/{var}", s.lat.values, s.lon.values, _valid(s.values)))
        seen.add(model)
    return out


def score(target: np.ndarray, ref: np.ndarray):
    """All placements of target (ny, nx) on ref (NR, nx): rows, orientation, lon start.

    Returns a list of dicts sorted best first. 'on_land' = share of the target's
    data cells that fall on reference land (should be ~1 at the right placement).
    """
    ny, nx = target.shape
    NR = ref.shape[0]
    n_target = target.sum()
    results = []
    for flipped in (False, True):              # flipped: y=0 is the northernmost row
        t = target[::-1] if flipped else target
        for shift in range(0, nx, nx // 2):    # x=0 at lon ~0 or at lon ~-180
            r_all = np.roll(ref, -shift, axis=1)
            for off in range(0, NR - ny + 1):
                r = r_all[off : off + ny]
                hit = np.logical_and(t, r).sum()
                results.append({
                    "on_land": hit / n_target if n_target else 0.0,
                    "land_covered": hit / r.sum() if r.sum() else 0.0,
                    "flipped": flipped, "shift": shift, "offset": off,
                })
    results.sort(key=lambda d: (d["on_land"], d["land_covered"]), reverse=True)
    return results


def as_override(best, lat, lon, ny, model, ref_name) -> dict:
    d = float(lat[1] - lat[0])
    if best["flipped"]:
        lat0, dlat = float(lat[best["offset"] + ny - 1]), -d
    else:
        lat0, dlat = float(lat[best["offset"]]), d
    lon0 = float(lon[best["shift"]])
    if lon0 > 180:
        lon0 -= 360.0
    return dict(ydim="y", xdim="x", lat0=round(lat0, 4), dlat=round(dlat, 4),
                lon0=round(lon0, 4), dlon=round(float(lon[1] - lon[0]), 4),
                source=f"infer_grid.py: data-mask match against {ref_name}, "
                       f"{best['on_land']:.1%} of {model} data cells on land")


def main(model: str = "DVM_DOS_TEM", forcing: str = "ukesm", simulation: str = "hl", max_refs: int = 3):
    target, tvar = target_mask(model, forcing, simulation)
    ny, nx = target.shape
    print(f"{model}: {tvar} first step, grid {ny} x {nx}, {target.sum()} data cells "
          f"({target.mean():.0%} of the grid)")
    refs = reference_masks(forcing, simulation, nx, max_refs)
    if not refs:
        raise RuntimeError(f"no reference model with a regular {360 / nx:g} deg grid of {nx} longitudes found")

    picks = []
    for name, lat, lon, land in refs:
        res = score(target, land)
        best = res[0]
        second = res[1]                              # next best placement (a different one)
        ov = as_override(best, lat, lon, ny, model, name)
        picks.append(ov)
        lat_top = ov["lat0"] + ov["dlat"] * (ny - 1)
        print(f"\nreference {name}:")
        same_kind = second["flipped"] == best["flipped"] and second["shift"] == best["shift"]
        how = (f"same orientation, {abs(second['offset'] - best['offset'])} row(s) away" if same_kind
               else "a different orientation or longitude start")
        print(f"  best:   {best['on_land']:.1%} of {model} data cells on land "
              f"(next best {second['on_land']:.1%}: {how})")
        other = next((r for r in res if (r["flipped"], r["shift"]) != (best["flipped"], best["shift"])), None)
        if other:
            print(f"          best with any other orientation / longitude start: {other['on_land']:.1%}")
        print(f"  means:  y=0 at {ov['lat0']}°, y={ny - 1} at {lat_top:.2f}° "
              f"({'north to south' if ov['dlat'] < 0 else 'south to north'}); x=0 at {ov['lon0']}°")

    keys = {(p["lat0"], p["dlat"], p["lon0"]) for p in picks}
    best_score = max(float(p["source"].split(", ")[1].split("%")[0]) for p in picks)
    print("\nVerdict:")
    if len(keys) == 1 and best_score >= 95:
        print(f"  All {len(picks)} references agree and the match is clear. Add this to wiemip_io.py:")
    elif len(keys) == 1:
        print("  References agree, but the match is weaker than expected (< 95% on land). "
              "Check against the modelling group before relying on it:")
    else:
        print("  References DISAGREE: do not use without confirming with the modelling group. Best guess:")
    print(f'\n  GRID_OVERRIDES["{model}"] = {picks[0]!r}\n')
    return picks[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Infer lat/lon for a y/x model grid.")
    p.add_argument("model", nargs="?", default="DVM_DOS_TEM")
    p.add_argument("--forcing", default="ukesm")
    p.add_argument("--simulation", default="hl")
    a = p.parse_args()
    main(a.model, a.forcing, a.simulation)
