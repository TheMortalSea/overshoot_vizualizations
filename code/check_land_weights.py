"""Check, model by model, where land fraction and cell area come from.

For every registered model this lists Tom's `area_weight_path`, the registry
`sftlf` file, which fields in each file the code would use, and the source
`wiemip_io.land_weights()` actually resolves to for one run. Use it to check
the weighting by hand before trusting extents.

Notebook:
    import check_land_weights as clw
    df = clw.main(forcing="ukesm", simulation="hl")        # all models
    clw.check("CLM", "ukesm", "hl")                        # one model, printed

Terminal:
    python check_land_weights.py --forcing ukesm --simulation hl [--out DIR] [--models CLM JULES]

Writes land_weight_check.csv and .xlsx (default: data/processed/) and prints
the table. Only file headers and one 2-D field per source are read.

Columns
-------
model                  registered model name
grid_from              variable used as the target grid (first of soilT, alt, tas, cVeg found)
override               True if the adapter defines its own area_weight_path
area_weight_path       resolved path (blank if no override; "ERROR: ..." if it failed)
awp_exists             is that file on the bucket right now
awp_vars               variables in it
awp_landfrac / awp_area  which of its fields the code would use for land fraction / area
sftlf_path, sftlf_exists, sftlf_vars, sftlf_landfrac, sftlf_area   same for the registry sftlf file
resolved_source        what land_weights() actually used for this run
land_area_m2           total land area [m2] with that source (global land incl. Antarctica ~1.49e14)
nh_land_area_m2        the same, north of the equator only (~1.0e14)
landfrac_min / max     range of the land fraction used
flags                  things to check by hand (missing file, path not used, odd labels,
                       land area far from ~1.49e14 m2 on a global grid)
notes                  why earlier sources were skipped, suspicious labels, etc.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import wiemip_registry as wr
import xarray as xr
from wiemip_registry.core import WIEAdapter

import wiemip_io

GRID_VARIABLES = ("soilT", "alt", "tas", "cVeg")


def _fields(path) -> tuple[str, str, str]:
    """(all variables, land-fraction field, area field) the code would pick."""
    try:
        with xr.open_dataset(str(path), decode_times=False) as ds:
            names = list(ds.variables)
            lf = next((n for n in wiemip_io.LANDFRAC_NAMES if n in names), "")
            if not lf:
                lf = next((f"{n} (land area)" for n in wiemip_io.LAND_AREA_NAMES if n in names), "")
            if lf:
                long_name = str(ds[lf.split(" ")[0]].attrs.get("long_name", ""))
                units = str(ds[lf.split(" ")[0]].attrs.get("units", ""))
                lf += f" [{units}] '{long_name}'" if (units or long_name) else ""
            area = next((n for n in wiemip_io.AREA_NAMES if n in names), "")
            return ", ".join(ds.data_vars), lf, area
    except MemoryError:
        raise                       # never hide running out of memory
    except Exception as e:
        return f"(unreadable: {type(e).__name__})", "", ""


def _grid(model, forcing, simulation):
    """A 2-D lat/lon field from the run, opened lazily."""
    import permafrost_defs as pf

    names = {"soilT": pf.SOILT_NAMES, "alt": pf.ALT_NAMES}
    skipped = []
    for var in GRID_VARIABLES:
        try:
            # Only the grid is needed: never fall back to the registry's own read,
            # which can load a whole variable into memory.
            op = pf.open_variable(
                wiemip_io.Run(model, forcing, simulation), var, names.get(var, (var,)),
                registry_fallback=False,
            )
        except pf.RegistryReadSkipped:
            skipped.append(var)
            continue
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception:
            continue
        g = op.da.isel(time=0)
        if op.level_dim:
            g = g.isel({op.level_dim: 0})
        return var, g
    return (f"none (file not openable directly: {', '.join(skipped)}; registry read skipped)"
            if skipped else None), None


def check(model: str, forcing: str, simulation: str, verbose: bool = True) -> dict:
    """Audit one model for one run; prints a readable block when verbose."""
    row = {"model": model, "run": f"{forcing}/{simulation}"}

    adapter = wiemip_io._adapter_for(model)
    override = adapter is not None and (
        type(adapter).area_weight_path is not WIEAdapter.area_weight_path
    )
    row["override"] = override
    row.update(area_weight_path="", awp_exists=None, awp_vars="", awp_landfrac="", awp_area="")
    if override:
        try:
            p = adapter.area_weight_path
            row["area_weight_path"] = str(p)
            row["awp_exists"] = p is not None and os.path.exists(str(p))
            if row["awp_exists"]:
                row["awp_vars"], row["awp_landfrac"], row["awp_area"] = _fields(p)
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception as e:
            row["area_weight_path"] = f"ERROR: {type(e).__name__}: {e}"
            row["awp_exists"] = False

    row.update(sftlf_path="", sftlf_exists=False, sftlf_vars="", sftlf_landfrac="", sftlf_area="")
    try:
        f = wr.retrieve_overshoot_variable(
            model=model, forcing=forcing, simulation=simulation, variable="sftlf"
        )
        row["sftlf_path"] = str(f.path)
        row["sftlf_exists"] = bool(f.exists())
        if row["sftlf_exists"]:
            row["sftlf_vars"], row["sftlf_landfrac"], row["sftlf_area"] = _fields(f.path)
    except MemoryError:
        raise                       # never hide running out of memory
    except Exception as e:
        row["sftlf_path"] = f"ERROR: {type(e).__name__}"

    grid_var, grid = _grid(model, forcing, simulation)
    row["grid_from"] = grid_var if grid is not None else (grid_var or "none found")
    if grid is None:
        row.update(resolved_source="(no grid: " + (grid_var or "run has none of " + ", ".join(GRID_VARIABLES)) + ")",
                   land_area_m2=None, nh_land_area_m2=None,
                   landfrac_min=None, landfrac_max=None, notes="")
    else:
        try:
            w = wiemip_io.land_weights(model, forcing, simulation, grid)
            la = w.land_area_m2.values
            nh = (w.landfrac.lat.values > 0)[:, None]
            row.update(
                resolved_source=w.source,
                land_area_m2=float(f"{np.nansum(la):.6e}"),
                nh_land_area_m2=float(f"{np.nansum(la * nh):.6e}"),
                landfrac_min=round(float(w.landfrac.min()), 3),
                landfrac_max=round(float(w.landfrac.max()), 3),
                notes=" | ".join(w.notes),
            )
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception as e:
            row.update(resolved_source=f"ERROR: {type(e).__name__}", notes=str(e)[:200],
                       land_area_m2=None, nh_land_area_m2=None,
                       landfrac_min=None, landfrac_max=None)

    row["flags"] = "; ".join(_flags(row, grid))

    if verbose:
        print(f"\n=== {model} ({forcing}/{simulation}) ===")
        print(f"  area_weight_path : {row['area_weight_path'] or '(no override)'}"
              + (f"  exists={row['awp_exists']}" if override else ""))
        if row["awp_vars"]:
            print(f"      vars: {row['awp_vars']}")
            print(f"      land fraction field: {row['awp_landfrac'] or 'NONE'} | area field: {row['awp_area'] or 'none'}")
        print(f"  sftlf            : {row['sftlf_path'] or '-'}  exists={row['sftlf_exists']}")
        if row["sftlf_vars"]:
            print(f"      vars: {row['sftlf_vars']}")
            print(f"      land fraction field: {row['sftlf_landfrac'] or 'NONE'} | area field: {row['sftlf_area'] or 'none'}")
        print(f"  grid from        : {row['grid_from']}")
        print(f"  USED             : {row['resolved_source']}")
        if row.get("land_area_m2") is not None:
            print(f"  land area        : {row['land_area_m2']:.4e} m2 global, "
                  f"{row['nh_land_area_m2']:.4e} m2 NH; landfrac {row['landfrac_min']}..{row['landfrac_max']}")
        if row.get("notes"):
            print(f"  notes            : {row['notes']}")
        if row["flags"]:
            print(f"  CHECK            : {row['flags']}")
    return row


def _flags(row: dict, grid) -> list[str]:
    """Things worth a manual look."""
    f = []
    if row["override"] and not row["awp_exists"]:
        f.append("area_weight_path defined but file missing")
    if row["awp_exists"] and not row["awp_landfrac"]:
        f.append("area_weight_path file has no land-fraction field")
    if row["override"] and row["awp_exists"] and not str(row.get("resolved_source", "")).startswith("area_weight_path"):
        f.append("area_weight_path exists but was NOT used (see notes)")
    for key in ("awp_landfrac", "sftlf_landfrac"):
        if any(w in str(row[key]).lower() for w in ("lake", "ice", "glacier")):
            f.append(f"{key} label looks wrong: {row[key]}")
    if str(row.get("resolved_source", "")).startswith("fallback"):
        f.append("no land fraction found: landfrac=1 assumed")
    la = row.get("land_area_m2")
    if la is not None and grid is not None:
        span = float(grid.lat.max() - grid.lat.min())
        if span > 150 and not 1.2e14 <= la <= 1.7e14:
            f.append(f"global land area {la:.3e} m2 is far from ~1.49e14")
    return f


COLUMNS = [
    "model", "run", "grid_from", "override", "area_weight_path", "awp_exists", "awp_vars",
    "awp_landfrac", "awp_area", "sftlf_path", "sftlf_exists", "sftlf_vars", "sftlf_landfrac",
    "sftlf_area", "resolved_source", "land_area_m2", "nh_land_area_m2",
    "landfrac_min", "landfrac_max", "flags", "notes",
]


def _write_xlsx(df: pd.DataFrame, out: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        df.to_excel(xl, sheet_name="land_weights", index=False)
        ws = xl.book["land_weights"]
        for cell in ws[1]:
            cell.font = Font(name="Arial", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="305496")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = Font(name="Arial", size=10)
                cell.alignment = Alignment(vertical="top")
        for i, col in enumerate(ws.columns, start=1):
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[get_column_letter(i)].width = min(width + 2, 60)
        ws.freeze_panes = "B2"
        # colour the source actually used
        j = list(df.columns).index("resolved_source") + 1
        colours = {"area_weight_path": "E2EFDA", "registry sftlf": "DDEBF7",
                   "embedded": "FFF2CC", "fallback": "FCE4D6", "ERROR": "F8CBAD", "(no grid": "F2F2F2"}
        for r in range(2, ws.max_row + 1):
            c = ws.cell(row=r, column=j)
            for key, colour in colours.items():
                if str(c.value or "").startswith(key):
                    c.fill = PatternFill("solid", fgColor=colour)
                    break


def main(forcing: str = "ukesm", simulation: str = "hl", models=None,
         out_dir: str | Path | None = None, verbose: bool = True) -> pd.DataFrame:
    models = models or [str(m) for m in wr.models]
    rows = [check(m, forcing, simulation, verbose=verbose) for m in models]
    df = pd.DataFrame(rows)[COLUMNS]

    out_dir = Path(out_dir) if out_dir else wiemip_io.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"land_weight_check_{forcing}_{simulation}"
    df.to_csv(stem.with_suffix(".csv"), index=False)
    _write_xlsx(df, stem.with_suffix(".xlsx"))

    print("\nSummary (source used per model):")
    with pd.option_context("display.max_colwidth", 70, "display.width", 250):
        print(df[["model", "override", "awp_exists", "sftlf_exists", "resolved_source",
                  "land_area_m2", "nh_land_area_m2", "flags"]].to_string(index=False))
    print(f"\nWrote {stem}.xlsx and .csv")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check land-fraction and area sources per model.")
    p.add_argument("--forcing", default="ukesm")
    p.add_argument("--simulation", default="hl")
    p.add_argument("--models", nargs="*", help="default: every model in wr.models")
    p.add_argument("--out", default=None, help="output folder (default: data/processed)")
    a = p.parse_args()
    main(a.forcing, a.simulation, a.models, a.out)
