"""Audit which WIEMIP models define an `area_weight_path`, and where it points.

Run in a notebook cell:      %run audit_area_weights.py
or from a terminal:          python audit_area_weights.py [output_dir]

Writes  area_weight_audit.xlsx  and  area_weight_audit.csv  (default: cwd)
and prints the table. Nothing is read from the model files except, for paths
that exist, the NetCDF variable names (header only, no data).

Columns
-------
model            registered model name
has_override     True if the adapter defines its own `area_weight_path`
                 (False -> base class returns None)
area_weight_path resolved path (None if no override, or "ERROR: ..." if it
                 could not be built)
exists           does that file exist on the mounted bucket right now?
file_vars        variables found in the file (only if it exists)
weights_method   a heuristic read of `_compute_weights`' source:
                   "reads area_weight_path"  - opens the file above
                   "both"                    - opens the file and uses spherical_area()
                   "spherical_area()"        - computes from a lat/lon grid; for models
                                               WITH a path this means the path is not
                                               opened directly (e.g. ORCHIDEE reads its
                                               Areas/CONTFRAC fields via adapter.read)
                 Treat as a pointer to the code, not a substitute for reading it.

Note: for CLM and ORCHIDEE_MICT_CALIPSO, `area_weight_path` is a regular data
file resolved through `self.path(...)`, not a standalone area raster. For the
models with no override, weights are spherical area from the model's own cVeg grid.
Only models in `wr.models` are audited (DVM_DOS_TEM is currently not registered).
"""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import pandas as pd
import wiemip_registry as wr
from wiemip_registry.core import WIEAdapter


def _has_override(adapter: WIEAdapter) -> bool:
    """True if the adapter's class replaces the base-class property."""
    return type(adapter).area_weight_path is not WIEAdapter.area_weight_path


def _weights_method(adapter: WIEAdapter) -> str:
    try:
        src = inspect.getsource(type(adapter)._compute_weights)
    except (OSError, TypeError):
        return "unknown"
    uses_file = "area_weight_path" in src
    uses_sph = "spherical_area" in src
    if uses_file and uses_sph:
        return "both"
    if uses_file:
        return "reads area_weight_path"
    if uses_sph:
        return "spherical_area()"
    return "other"


def _file_vars(path: str) -> str:
    """Variable names in the NetCDF header, or a short reason it could not be read."""
    try:
        import xarray as xr

        with xr.open_dataset(path, decode_times=False) as ds:
            return ", ".join(list(ds.data_vars))
    except Exception as e:  # keep the audit going whatever the file looks like
        return f"(unreadable: {type(e).__name__})"


def audit() -> pd.DataFrame:
    rows = []
    for m in wr.models:
        adapter = m.adapter
        override = _has_override(adapter)

        path, exists, fvars = None, None, ""
        if override:
            try:
                path = str(adapter.area_weight_path)
                exists = os.path.exists(path)
                fvars = _file_vars(path) if exists else ""
            except Exception as e:
                path = f"ERROR: {type(e).__name__}: {e}"
                exists = False

        method = _weights_method(adapter)
        rows.append(
            {
                "model": str(m),
                "has_override": override,
                "area_weight_path": path,
                "exists": exists,
                "file_vars": fvars,
                "weights_method": method,
            }
        )

    df = pd.DataFrame(rows)
    # models with a path first, then alphabetical within each group
    return df.sort_values(["has_override", "model"], ascending=[False, True]).reset_index(
        drop=True
    )


def write_xlsx(df: pd.DataFrame, out: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    n_with = int(df["has_override"].sum())
    summary = pd.DataFrame(
        {
            "metric": [
                "DATA_ROOT",
                "models registered",
                "models with area_weight_path",
                "  ...of which file exists now",
                "models without (spherical area)",
            ],
            "value": [
                str(wr.const.DATA_ROOT),
                len(df),
                n_with,
                int((df["exists"] == True).sum()),  # noqa: E712
                len(df) - n_with,
            ],
        }
    )

    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        df.to_excel(xl, sheet_name="models", index=False)
        summary.to_excel(xl, sheet_name="summary", index=False)

        for ws in xl.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(name="Arial", bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="305496")
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.font = Font(name="Arial")
                    cell.alignment = Alignment(vertical="top", wrap_text=False)
            for i, col in enumerate(ws.columns, start=1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(width + 2, 90)
            ws.freeze_panes = "A2"

        # flag missing files in red
        ws = xl.book["models"]
        exists_col = list(df.columns).index("exists") + 1
        for r in range(2, ws.max_row + 1):
            c = ws.cell(row=r, column=exists_col)
            if c.value is False:
                c.font = Font(name="Arial", color="C00000", bold=True)


def main(out_dir: str | Path = ".") -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = audit()
    df.to_csv(out_dir / "area_weight_audit.csv", index=False)
    write_xlsx(df, out_dir / "area_weight_audit.xlsx")

    with pd.option_context(
        "display.max_colwidth", None, "display.width", 250, "display.max_columns", None
    ):
        print(df.drop(columns=["file_vars"]).to_string(index=False))
    print(f"\nWrote {out_dir / 'area_weight_audit.xlsx'} and .csv")
    return df


if __name__ == "__main__":
    # In a notebook, `%run` leaves `df` defined; sys.argv[1] is only used from a terminal.
    df = main(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ".")