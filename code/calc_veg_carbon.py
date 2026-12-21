"""Vegetation carbon inside the permafrost area: total, pools and PFTs.

Same masks, land weighting and region as calc_carbon_series.py (it reuses its
mask loading), so the numbers line up with the extent and soil-carbon CSVs.

Units: nothing is rescaled. Each value is the file's density (e.g. kg C m-2)
summed over land area in m2, so its unit is the file unit without "m-2"
(e.g. "kg C"), written in each column header. pools_sum and cVeg_minus_pools
are only computed when the parts share a unit. The one unit step is a PFT
cover fraction given in % being divided by 100 (it multiplies an area); it is
recorded in the info JSON. See units.py.

Columns
-------
cVeg                       total vegetation carbon
cLeaf, cWood, cRoot, cOther  vegetation pools (whichever the model provides)
pools_sum                  sum of the pools present
cVeg_minus_pools           cVeg - pools_sum: ~0 when the pools add up to cVeg;
                           a large value means pools are missing or overlap
cLitter, cCwd              dead plant carbon (litter, coarse woody debris);
                           only with include_dead=True, NOT part of cVeg

Per-PFT output (pft=True)
-------------------------
cVegpft is stored two ways across models: carbon per m2 of the PFT's own area
(needs x landCoverFrac) or per m2 of grid cell (summed as is). Both are
computed and compared with cVeg; the one that matches (within 5 %) is used and
recorded in the info JSON. If neither matches, no PFT file is written.

Notebook:
    import calc_veg_carbon as cvc
    cvc.main(run, method="soilt3m", mask_mode="dynamic", pft=True, recompute=True)

CLI:
    python -u code/calc_veg_carbon.py --model CLM --forcing ukesm --simulation hl \
        --method soilt3m [--mask-mode fixed --base-year 2024] [--pft] [--include-dead] [--recompute]

Outputs (per run, in data/processed/<model>_<forcing>_<simulation>/):
  veg_carbon_<method>_<mode>.csv          year, permafrost_extent [m2], cVeg [..], pools [..], checks [..]
  veg_carbon_pft_<method>_<mode>.csv      year, pft, cVeg [..]          (pft=True)
  veg_carbon_<method>_<mode>_info.json    variables, units, PFT convention, notes
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import xarray as xr

import calc_carbon_series as ccs
import calc_permafrost_extent as cpe
import permafrost_defs as pf
import units as U
from wiemip_io import NOLEAP_MONTH_DAYS, PROCESSED_DIR, Run

POOLS = ["cLeaf", "cWood", "cRoot", "cOther"]
DEAD = ["cLitter", "cCwd"]
PFT_FRAC_NAMES = ("landCoverFrac", "pftfrac")
PFT_MATCH_TOL = 0.05


def say(*parts):
    print(*parts, flush=True)


def _paths(run: Run, method: str, mask_mode: str, base_year: int):
    tag = f"{method}_{ccs.mode_tag(mask_mode, base_year)}"
    d = run.processed_dir
    return d / f"veg_carbon_{tag}.csv", d / f"veg_carbon_pft_{tag}.csv", d / f"veg_carbon_{tag}_info.json"


def require_cached(run: Run, method: str, mask_mode: str = "dynamic", base_year: int = 2024,
                   pft: bool = False, with_units: bool = False):
    """{column: (years, values)} from the CSV (names without units; with_units=True
    also returns {column: unit}); with pft=True a DataFrame of the PFT file."""
    main_csv, pft_csv, _ = _paths(run, method, mask_mode, base_year)
    path = pft_csv if pft else main_csv
    if not path.exists():
        raise FileNotFoundError(f"missing {path} -- run calc_veg_carbon.main(run, method={method!r}) first")
    if pft:
        import pandas as pd

        return pd.read_csv(path)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    years = np.array([int(r["year"]) for r in rows])
    data, units = {}, {}
    for c in reader.fieldnames:
        if c == "year":
            continue
        name, unit = U.split_header(c)
        data[name] = (years, np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]))
        units[name] = unit
    return (data, units) if with_units else data


# --------------------------------------------------------------------------
# Annual fields and integration
# --------------------------------------------------------------------------

def _annual_fields(op: pf.Opened, years, block_years: int = 5):
    """Yield (year, annual-mean array) for `years`; static fields (one step) repeat."""
    da = op.da
    if da.sizes["time"] == 1:
        static = da.isel(time=0).values.astype("f8")
        for y in years:
            yield y, static
        return
    year, month = da["year"].values, da["month"].values
    for i in range(0, len(years), block_years):
        ys = years[i : i + block_years]
        t = np.where(np.isin(year, ys))[0]
        vals = da.isel(time=slice(t[0], t[-1] + 1)).values.astype("f8")
        yb, mb = year[t[0] : t[-1] + 1], month[t[0] : t[-1] + 1]
        for y in ys:
            sel = yb == y
            if sel.sum() > 1:
                w = NOLEAP_MONTH_DAYS[mb[sel] - 1].astype("f8")
                yield y, np.tensordot(w / w.sum(), vals[sel], axes=(0, 0))
            else:
                yield y, vals[sel][0]


class Integrator:
    """Sums annual fields x land area [m2] over the permafrost cells of each year (unscaled)."""

    def __init__(self, run, mask, land, mask_mode, base_year):
        self.run, self.mask, self.land = run, mask, land
        self.mask_mode, self.base_year = mask_mode, base_year

    def open(self, var, names=None):
        op = pf.open_variable(self.run, var, names or (var,))
        units = str(op.da.attrs.get("units", ""))
        if U.is_flux(units):
            raise ValueError(f"units '{units}' look like a flux, not a stock")
        label, note = U.carbon_label(var, units)          # "kg m-2" -> "kg C m-2" label only
        if note:
            op.notes.append(note)
        return op, label

    def setup(self, op):
        """Weights (m^2) and per-year cells on this variable's grid; valid years."""
        grid = op.da.isel(time=0).drop_vars(["time", "year", "month"], errors="ignore")
        if op.level_dim:
            grid = grid.isel({op.level_dim: 0}, drop=True)
        m = ccs._align(self.mask, grid, "permafrost mask")
        if self.land is not None:
            weight = ccs._align(self.land, grid, "land area").fillna(0.0).values      # m2
        else:
            import wiemip_io

            weight = wiemip_io.land_weights(self.run.model, self.run.forcing,
                                            self.run.simulation, grid).land_area_m2.fillna(0.0).values
        year = op.da["year"].values
        per_year = 12 if np.median(np.unique(year, return_counts=True)[1]) >= 12 else 1
        years = pf._complete_years(year, per_year)
        if self.mask_mode == "fixed":
            if self.base_year not in m["year"].values:
                raise ValueError(f"base_year {self.base_year} not in the mask")
        else:
            years = years[np.isin(years, m["year"].values)]
        return m, weight, years

    def cells(self, m, y):
        return m.sel(year=self.base_year if self.mask_mode == "fixed" else y).values

    def series(self, var):
        """{year: total} for a 2-D (time, lat, lon) stock, plus info (info['units'])."""
        op, units = self.open(var)
        if op.level_dim:
            raise ValueError(f"{var} has an extra dimension {op.level_dim!r}")
        m, weight, years = self.setup(op)
        out = {int(y): float(np.nansum(a * weight * self.cells(m, y)))
               for y, a in _annual_fields(op, years)}
        return out, {"units_in_file": units or "(none)", "units": U.integrated_unit(units),
                     "files": op.paths, "notes": op.notes}

    def pft_series(self):
        """Per-PFT totals under both conventions: {'as_is': {y: arr}, 'x_frac': {y: arr} or None}."""
        op, units = self.open("cVegpft")
        if not op.level_dim:
            raise ValueError("cVegpft has no PFT dimension")
        pdim = op.level_dim
        m, weight, years = self.setup(op)
        try:
            fop = pf.open_variable(self.run, "landCoverFrac", PFT_FRAC_NAMES)
            fdim = fop.level_dim
            if fdim is None or fop.da.sizes[fdim] != op.da.sizes[pdim]:
                raise ValueError("landCoverFrac PFT axis does not match cVegpft")
            frac_years = years if fop.da.sizes["time"] == 1 else years[np.isin(years, np.unique(fop.da["year"].values))]
        except Exception as e:
            fop, fdim, frac_years = None, None, []
            frac_err = str(e)
        as_is, x_frac = {}, {}
        frac_iter = _annual_fields(fop, frac_years) if fop is not None else iter(())
        frac_units = str(fop.da.attrs.get("units", "")).strip() if fop is not None else ""
        frac_note = ""
        frac_next = next(frac_iter, None)
        for y, a in _annual_fields(op, years):                      # a: (pft, lat, lon)
            cells = self.cells(m, y)
            as_is[int(y)] = np.nansum(a * weight * cells, axis=(1, 2))
            if frac_next is not None and frac_next[0] == y:
                fda = xr.DataArray(frac_next[1], attrs={"units": frac_units})
                f, note = U.fraction(fda, "landCoverFrac")         # % -> 0-1 only; see units.py
                frac_note = frac_note or note
                x_frac[int(y)] = np.nansum(a * f.values * weight * cells, axis=(1, 2))
                frac_next = next(frac_iter, None)
        labels = op.da[pdim].values.tolist() if pdim in op.da.coords else list(range(op.da.sizes[pdim]))
        info = {"pft_dim": pdim, "pft_labels": labels, "units_in_file": units or "(none)",
                "units": U.integrated_unit(units),
                "landCoverFrac": ("found" + (f"; {frac_note}" if frac_note else "")) if fop is not None
                else f"not usable: {frac_err}"}
        return {"as_is": as_is, "x_frac": x_frac or None}, info


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(
    run: Run,
    method: str = "soilt3m",
    mask_mode: str = "dynamic",
    base_year: int = 2024,
    pft: bool = False,
    include_dead: bool = False,
    recompute: bool = False,
):
    if mask_mode not in ("dynamic", "fixed"):
        raise ValueError("mask_mode must be 'dynamic' or 'fixed'")
    if method not in cpe.DYNAMIC_METHODS:
        mask_mode, base_year = "fixed", 2024
    main_csv, pft_csv, info_json = _paths(run, method, mask_mode, base_year)
    if not recompute and main_csv.exists() and (pft_csv.exists() or not pft):
        say(f"Cached {main_csv.relative_to(PROCESSED_DIR.parent)} exists. Pass recompute=True to rebuild.")
        return

    say(f"Vegetation carbon for {run.tag} (mask: {method}, {ccs.mode_tag(mask_mode, base_year)})...")
    mask, land, mask_file, domain = ccs.load_mask(run, method)
    integ = Integrator(run, mask, land, mask_mode, base_year)
    info = {"model": run.model, "forcing": run.forcing, "simulation": run.simulation,
            "permafrost_method": method, "mask_mode": mask_mode,
            "base_year": base_year if mask_mode == "fixed" else None,
            "mask_file": mask_file, "domain": domain, "columns": {}}

    cols: dict[str, dict[int, float]] = {}
    for var in ["cVeg"] + POOLS + (DEAD if include_dead else []):
        try:
            cols[var], info["columns"][var] = integ.series(var)
            y = sorted(cols[var])
            say(f"  {var:8s} {cols[var][y[0]]:.4e} ({y[0]}) -> {cols[var][y[-1]]:.4e} ({y[-1]}) "
                f"[{info['columns'][var]['units']}]")
        except FileNotFoundError:
            info["columns"][var] = {"skipped": "not available"}
        except Exception as e:
            say(f"  skipped {var}: {e}")
            info["columns"][var] = {"skipped": str(e)}

    def unit_of(name):
        return info["columns"].get(name, {}).get("units", "")

    pools = [p for p in POOLS if p in cols]
    pool_units = {unit_of(p) for p in pools}
    if len(pool_units) > 1:
        say(f"  pools have different units {sorted(pool_units)}: pools_sum not computed")
        info["columns"]["pools_sum"] = {"skipped": f"pools have different units {sorted(pool_units)}"}
        pools = []
    if pools:
        years = sorted(set.intersection(*(set(cols[p]) for p in pools)))
        cols["pools_sum"] = {y: sum(cols[p][y] for p in pools) for y in years}
        info["columns"]["pools_sum"] = {"built_from": " + ".join(pools), "units": pool_units.pop()}
        if "cVeg" in cols and unit_of("cVeg") != unit_of("pools_sum"):
            info["columns"]["cVeg_minus_pools"] = {"skipped": "cVeg and pools have different units"}
        elif "cVeg" in cols:
            info["columns"]["cVeg_minus_pools"] = {"built_from": "cVeg - pools_sum", "units": unit_of("cVeg")}
            cols["cVeg_minus_pools"] = {y: cols["cVeg"][y] - cols["pools_sum"][y]
                                        for y in years if y in cols["cVeg"]}
            resid = [abs(v) / max(abs(cols["cVeg"][y]), 1e-12) for y, v in cols["cVeg_minus_pools"].items()]
            if resid:
                info["pools_vs_cVeg_max_rel_diff"] = round(float(max(resid)), 4)
                if max(resid) > 0.05:
                    say(f"  NOTE: pools differ from cVeg by up to {max(resid):.0%} "
                        f"(pools present: {', '.join(pools)})")
    if not cols:
        raise RuntimeError(f"{run.tag}: no vegetation carbon variable available")

    # Per-PFT
    if pft:
        try:
            res, pinfo = integ.pft_series()
            info["pft"] = pinfo
            choice = None
            if "cVeg" in cols and pinfo["units"] != unit_of("cVeg"):
                say(f"  PFT: cVegpft units ({pinfo['units']}) differ from cVeg ({unit_of('cVeg')}); "
                    "convention cannot be checked")
            elif "cVeg" in cols:
                diffs = {}
                for conv, d in res.items():
                    if not d:
                        continue
                    common = [y for y in d if y in cols["cVeg"]]
                    diffs[conv] = max(abs(d[y].sum() - cols["cVeg"][y]) / max(abs(cols["cVeg"][y]), 1e-12)
                                      for y in common) if common else np.inf
                info["pft"]["rel_diff_vs_cVeg"] = {k: round(float(v), 4) for k, v in diffs.items()}
                ok = {k: v for k, v in diffs.items() if v <= PFT_MATCH_TOL}
                choice = min(ok, key=ok.get) if ok else None
            if choice is None:
                say("  PFT: neither convention matches cVeg within 5 % -- no PFT file written")
                info["pft"]["convention"] = "undetermined"
            else:
                label = {"as_is": "per m2 of grid cell (summed as is)",
                         "x_frac": "per m2 of PFT area (x landCoverFrac)"}[choice]
                info["pft"]["convention"] = label
                say(f"  PFT: cVegpft is {label}")
                with open(pft_csv, "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["year", "pft", U.header("cVeg", pinfo["units"])])
                    for y in sorted(res[choice]):
                        for lab, v in zip(pinfo["pft_labels"], res[choice][y]):
                            w.writerow([y, lab, f"{v:.6e}"])
                say(f"  Wrote {pft_csv.name}")
        except FileNotFoundError:
            info["pft"] = {"skipped": "cVegpft not available"}
            say("  PFT: cVegpft not available for this model")
        except Exception as e:
            info["pft"] = {"skipped": str(e)}
            say(f"  PFT skipped: {e}")

    all_years = sorted(set().union(*(set(s) for s in cols.values())))
    extent = ccs.extent_per_year(mask, land, all_years, mask_mode, base_year)
    order = ["cVeg"] + POOLS + ["pools_sum", "cVeg_minus_pools"] + DEAD
    out_cols = [c for c in order if c in cols]
    with open(main_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["year", U.header("permafrost_extent", U.AREA_UNIT)]
                   + [U.header(c, unit_of(c)) for c in out_cols])
        for y in all_years:
            e = extent.get(y)
            w.writerow([y, "" if e is None else f"{e:.6e}"]
                       + ["" if y not in cols[c] else f"{cols[c][y]:.6e}" for c in out_cols])
    info_json.write_text(json.dumps(info, indent=2, default=str))
    say(f"  Wrote {main_csv.name} and {info_json.name}")
    return cols


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Vegetation carbon inside the permafrost area.")
    p.add_argument("--model", required=True)
    p.add_argument("--forcing", required=True)
    p.add_argument("--simulation", required=True)
    p.add_argument("--method", choices=list(cpe.ALL_METHODS), default="soilt3m")
    p.add_argument("--mask-mode", choices=["dynamic", "fixed"], default="dynamic")
    p.add_argument("--base-year", type=int, default=2024)
    p.add_argument("--pft", action="store_true", help="also write per-PFT vegetation carbon")
    p.add_argument("--include-dead", action="store_true", help="add cLitter and cCwd columns")
    p.add_argument("--recompute", action="store_true")
    a = p.parse_args()
    main(Run(a.model, a.forcing, a.simulation), method=a.method, mask_mode=a.mask_mode,
         base_year=a.base_year, pft=a.pft, include_dead=a.include_dead, recompute=a.recompute)
