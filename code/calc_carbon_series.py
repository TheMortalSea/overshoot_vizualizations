"""Annual carbon stocks inside the permafrost area, year by year.

Uses the yearly permafrost masks written by calc_permafrost_extent.py
(methods "soilt3m" or "alt"), so the area integrated over changes with the
permafrost extent. Land weighting is the same area x land fraction used for
the extent (wiemip_io.land_weights), so carbon and extent are consistent.

Two ways to apply the mask (`mask_mode`):
  dynamic   each year's carbon is summed over that year's permafrost cells
            (carbon "in permafrost" as the area shrinks or regrows)
  fixed     every year uses the mask of `base_year` (default 2024): carbon
            change within the original permafrost region, so carbon in thawed
            cells stays in the total

Notebook:
    import calc_carbon_series as ccs
    ccs.main(run, method="soilt3m", mask_mode="dynamic", recompute=True)

CLI:
    python -u code/calc_carbon_series.py --model CLM --forcing gfdl --simulation ml \
        --method soilt3m [--mask-mode fixed --base-year 2024] [--recompute]

Outputs (per run, in data/processed/<model>_<forcing>_<simulation>/):
  carbon_series_<method>_<mode>.csv        year, permafrost_extent [m2], cSoilAbove1m [..],
                                           cSoilBelow1m [..], cSoilTotal [..], cVeg [..], cSoilVeg [..]
  carbon_series_<method>_<mode>_info.json  which variables/sources were used, notes
  (<mode> is "dynamic" or "fixed2024" etc.)

Units: nothing is rescaled. Each stock is the file's density (e.g. kg C m-2)
summed over land area in m2, so its unit is the file's unit without "m-2"
(e.g. "kg C"), written in the column header. Composite columns are only
summed when their parts have the same units. See units.py.

Run calc_permafrost_extent.main(run, method=...) first; this script reads its
permafrost_mask_<method>.nc. Legacy methods ("reccap2", "soilt") only have a
2024 mask, so they always run as fixed.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import xarray as xr

import calc_permafrost_extent as cpe
import permafrost_defs as pf
import units as U
import wiemip_io
from wiemip_io import NOLEAP_MONTH_DAYS, PROCESSED_DIR, Run

DEFAULT_VARS = ["cSoilAbove1m", "cSoilBelow1m", "cSoilTotal", "cVeg", "cSoilVeg"]

# How composite columns are built, in order of preference. Each entry is a list
# of registry variables summed together. (No model provides cSoilTotal or
# cSoilVeg directly; cSoil is total soil carbon for almost all of them.)
COMPOSITES = {
    "cSoilTotal": [["cSoilTotal"], ["cSoil"], ["cSoilAbove1m", "cSoilBelow1m"]],
    "cSoilVeg": [["cSoilVeg"], ["cSoilTotal_series", "cVeg"]],
}


def say(*parts):
    print(*parts, flush=True)


def mode_tag(mask_mode: str, base_year: int) -> str:
    return "dynamic" if mask_mode == "dynamic" else f"fixed{base_year}"


def csv_path(run: Run, method: str, mask_mode: str = "dynamic", base_year: int = 2024):
    return run.processed_dir / f"carbon_series_{method}_{mode_tag(mask_mode, base_year)}.csv"


def info_path(run: Run, method: str, mask_mode: str = "dynamic", base_year: int = 2024):
    return run.processed_dir / f"carbon_series_{method}_{mode_tag(mask_mode, base_year)}_info.json"


def require_cached(
    run: Run, method: str | None = None, mask_mode: str = "dynamic", base_year: int = 2024,
    with_units: bool = False,
):
    """{column: (years, values)} from the CSV, or raise FileNotFoundError.

    Column names are returned without their unit; with_units=True also returns
    {column: unit} read from the header. method=None reads the old
    carbon_series.csv written by the previous version (Pg C, no units in header).
    """
    path = run.processed_dir / "carbon_series.csv" if method is None else csv_path(
        run, method, mask_mode, base_year
    )
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path} -- run calc_carbon_series.main(run, method={method!r}) first"
        )
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    years = np.array([int(r["year"]) for r in rows])
    data, units = {}, {}
    for col in reader.fieldnames:
        if col == "year":
            continue
        name, unit = U.split_header(col)
        data[name] = (years, np.array([float(r[col]) if r[col] != "" else np.nan for r in rows]))
        units[name] = unit
    return (data, units) if with_units else data


# --------------------------------------------------------------------------
# Mask
# --------------------------------------------------------------------------

def load_mask(run: Run, method: str):
    """(mask (year, lat, lon) 0/1 within the extent's region, land area [m2] or None, file, region)."""
    path = cpe.mask_path(run, method)
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path} -- run calc_permafrost_extent.main(run, method={method!r}) first"
        )
    if method not in cpe.DYNAMIC_METHODS:
        built = cpe.cached_method(run)
        if built not in (None, method):
            raise ValueError(f"{path.name} was built with {built!r}, not {method!r}")
    with xr.open_dataset(path) as ds:
        mask = ds["permafrost"].load().fillna(0).astype("u1")      # 0/1, 1 byte per cell
        if "land_area_Mkm2" in ds:
            raise ValueError(f"{path.name} was written by an earlier version (land area in M km2): "
                             "rebuild it with calc_permafrost_extent.main(run, method, recompute=True)")
        land = ds["land_area"].load() if "land_area" in ds else None
        domain = str(ds.attrs.get("domain", "global"))
        ice = str(ds.attrs.get("ice_caps_excluded", "no")).startswith("yes")
    # Same region the extent was summed over (stored with the mask), including
    # whether ice caps were removed, so carbon and extent describe the same cells.
    mask = mask * pf.domain_mask(mask, domain, exclude_ice_caps=ice).astype("u1")   # 1 byte per cell
    domain = domain + (" without ice caps" if ice else "")
    return mask, land, str(path), domain


def _align(field: xr.DataArray, grid: xr.DataArray, what: str) -> xr.DataArray:
    """Put a (…, lat, lon) field on grid's lat/lon; refuse if grids differ."""
    if field.lat.size == grid.lat.size and field.lon.size == grid.lon.size and np.allclose(
        field.lat.values, grid.lat.values, atol=1e-4
    ) and np.allclose(field.lon.values, grid.lon.values, atol=1e-4):
        return field.assign_coords(lat=grid.lat, lon=grid.lon)
    dlat = float(np.abs(np.diff(grid.lat.values)).mean())
    out = field.reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=dlat / 2)
    if out.isnull().all():
        raise ValueError(f"{what} grid does not match the carbon grid")
    return out


# --------------------------------------------------------------------------
# Integration
# --------------------------------------------------------------------------

def integrate(
    run: Run,
    variable: str,
    mask: xr.DataArray,
    land_m2: xr.DataArray | None,
    mask_mode: str,
    base_year: int,
    block_years: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Annual-mean stock of `variable` summed over permafrost cells.

    Returns (years, totals, info); totals are density x land area [m2] with no
    scaling, in units.integrated_unit(file units), given in info["units"].
    """
    op = pf.open_variable(run, variable, (variable,))
    if op.level_dim is not None:
        raise ValueError(f"{variable} has an extra dimension {op.level_dim!r}")
    da = op.da
    units_in = str(da.attrs.get("units", ""))
    if U.is_flux(units_in):
        raise ValueError(f"units '{units_in}' look like a flux, not a stock")
    label, label_note = U.carbon_label(variable, units_in)   # "kg m-2" -> "kg C m-2" label only
    grid = da.isel(time=0).drop_vars(["time", "year", "month"], errors="ignore")

    m = _align(mask, grid, "permafrost mask")
    if land_m2 is not None:
        weight = _align(land_m2, grid, "land area").fillna(0.0).values           # m2
        land_src = "land area [m2] stored with the permafrost mask"
    else:
        w = wiemip_io.land_weights(run.model, run.forcing, run.simulation, grid)
        weight = w.land_area_m2.fillna(0.0).values
        land_src = w.source

    year = da["year"].values
    month = da["month"].values
    per_year = 12 if np.median(np.unique(year, return_counts=True)[1]) >= 12 else 1
    years = pf._complete_years(year, per_year)
    mask_years = m["year"].values
    if mask_mode == "fixed":
        if base_year not in mask_years:
            raise ValueError(f"base_year {base_year} not in mask years {mask_years[0]}-{mask_years[-1]}")
        fixed = m.sel(year=base_year).values
    else:
        years = years[np.isin(years, mask_years)]
        if years.size == 0:
            raise ValueError(f"{variable}: no years in common with the mask")

    out = []
    for i in range(0, years.size, block_years):
        ys = years[i : i + block_years]
        t = np.where(np.isin(year, ys))[0]
        vals = da.isel(time=slice(t[0], t[-1] + 1)).values.astype("f8")
        yb, mb = year[t[0] : t[-1] + 1], month[t[0] : t[-1] + 1]
        for y in ys:
            sel = yb == y
            if per_year == 12:          # noleap month-length weighted annual mean
                wts = NOLEAP_MONTH_DAYS[mb[sel] - 1].astype("f8")
                annual = np.tensordot(wts / wts.sum(), vals[sel], axes=(0, 0))
            else:
                annual = vals[sel][0]
            cells = fixed if mask_mode == "fixed" else m.sel(year=y).values
            out.append(np.nansum(annual * weight * cells))          # density x m2, unscaled
    info = {
        "variable": variable, "units_in_file": units_in or "(none)",
        "units": U.integrated_unit(label), "land_weights": land_src,
        "files": op.paths, "notes": op.notes + ([label_note] if label_note else []),
    }
    return years, np.array(out), info


def extent_per_year(mask: xr.DataArray, land_m2: xr.DataArray | None, years, mask_mode, base_year):
    """Permafrost land area [m2] of the mask actually applied each year."""
    if land_m2 is None:
        return {}
    w = land_m2.fillna(0.0).values
    if mask_mode == "fixed":
        e = float((mask.sel(year=base_year).values * w).sum())
        return {int(y): e for y in years}
    return {int(y): float((mask.sel(year=y).values * w).sum()) for y in years if y in mask.year.values}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(
    run: Run,
    method: str = "soilt3m",
    mask_mode: str = "dynamic",
    base_year: int = 2024,
    variables: list[str] | None = None,
    recompute: bool = False,
):
    if method not in cpe.ALL_METHODS:
        raise ValueError(f"method must be one of {cpe.ALL_METHODS}")
    if mask_mode not in ("dynamic", "fixed"):
        raise ValueError("mask_mode must be 'dynamic' or 'fixed'")
    if method not in cpe.DYNAMIC_METHODS:
        if mask_mode == "dynamic":
            say(f"  {method!r} has only a 2024 mask: using mask_mode='fixed'")
        mask_mode, base_year = "fixed", 2024

    out, info_out = csv_path(run, method, mask_mode, base_year), info_path(run, method, mask_mode, base_year)
    if not recompute and out.exists():
        say(f"Cached {out.relative_to(PROCESSED_DIR.parent)} exists. Pass recompute=True to rebuild.")
        return

    say(f"Calculating carbon series for {run.tag} (mask: {method}, {mode_tag(mask_mode, base_year)})...")
    mask, land, mask_file, domain = load_mask(run, method)
    say(f"  region: {domain} (as used for the extent)")

    wanted = variables or DEFAULT_VARS
    series: dict[str, dict[int, float]] = {}
    info: dict = {
        "model": run.model, "forcing": run.forcing, "simulation": run.simulation,
        "permafrost_method": method, "mask_mode": mask_mode,
        "base_year": base_year if mask_mode == "fixed" else None,
        "mask_file": mask_file, "domain": domain, "columns": {},
    }

    def get(var: str) -> dict[int, float] | None:
        """Series for a registry variable, computed once."""
        if var in series:
            return series[var]
        try:
            yrs, vals, vinfo = integrate(run, var, mask, land, mask_mode, base_year)
        except (FileNotFoundError, ValueError) as e:
            info["columns"].setdefault(var, {"skipped": str(e) if isinstance(e, ValueError) else "not available"})
            return None
        series[var] = dict(zip(yrs.tolist(), vals.tolist()))
        info["columns"].setdefault(var, vinfo)
        return series[var]

    def unit_of(name):
        return info["columns"].get(name, {}).get("units", "")

    columns: dict[str, dict[int, float]] = {}
    for col in wanted:
        say(f"\n--- {col} ---")
        try:
            if col in COMPOSITES:
                for parts in COMPOSITES[col]:
                    pieces = []
                    for p in parts:
                        s = columns.get("cSoilTotal") if p == "cSoilTotal_series" else get(p)
                        if s is None:
                            break
                        pieces.append(s)
                    if len(pieces) == len(parts):
                        names = ["cSoilTotal" if p == "cSoilTotal_series" else p for p in parts]
                        part_units = {unit_of(n) for n in names}
                        if len(part_units) > 1:
                            raise ValueError(f"parts {names} have different units {sorted(part_units)}; "
                                             "not summed (no conversion is done)")
                        common = set.intersection(*(set(s) for s in pieces))
                        columns[col] = {y: sum(s[y] for s in pieces) for y in sorted(common)}
                        info["columns"][col] = {"built_from": " + ".join(names), "units": part_units.pop()}
                        break
                else:
                    raise FileNotFoundError(f"none of {COMPOSITES[col]} available")
            else:
                s = get(col)
                if s is None:
                    raise FileNotFoundError(info["columns"].get(col, {}).get("skipped", f"{col} not available"))
                columns[col] = s
            y = sorted(columns[col])
            say(f"  {col}: {columns[col][y[0]]:.4e} ({y[0]}) -> {columns[col][y[-1]]:.4e} ({y[-1]}) [{unit_of(col)}]"
                + (f"  [from {info['columns'][col]['built_from']}]" if "built_from" in info["columns"].get(col, {}) else ""))
        except Exception as exc:
            say(f"  skipped {col}: {exc}")
            info["columns"][col] = {"skipped": str(exc)}

    if not columns:
        raise RuntimeError(f"Could not compute carbon series for any of {wanted}")

    all_years = sorted(set().union(*(set(s) for s in columns.values())))
    extent = extent_per_year(mask, land, all_years, mask_mode, base_year)
    cols = [c for c in wanted if c in columns]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["year", U.header("permafrost_extent", U.AREA_UNIT)]
                        + [U.header(c, unit_of(c)) for c in cols])
        for y in all_years:
            e = extent.get(y)
            writer.writerow(
                [y, "" if e is None else f"{e:.6e}"]
                + [("" if y not in columns[c] else f"{columns[c][y]:.6e}") for c in cols]
            )
    info_out.write_text(json.dumps(info, indent=2, default=str))
    say(f"\nWrote {out.name} and {info_out.name}")
    return columns


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Carbon stocks inside the permafrost area.")
    p.add_argument("--model", required=True)
    p.add_argument("--forcing", required=True)
    p.add_argument("--simulation", required=True)
    p.add_argument("--method", choices=list(cpe.ALL_METHODS), default="soilt3m",
                   help="which permafrost mask to use (run calc_permafrost_extent first)")
    p.add_argument("--mask-mode", choices=["dynamic", "fixed"], default="dynamic")
    p.add_argument("--base-year", type=int, default=2024, help="mask year for --mask-mode fixed")
    p.add_argument("--recompute", action="store_true")
    a = p.parse_args()
    main(Run(a.model, a.forcing, a.simulation), method=a.method, mask_mode=a.mask_mode,
         base_year=a.base_year, recompute=a.recompute)
