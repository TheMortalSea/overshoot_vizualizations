"""Overview of which WIEMIP models provide what, with soil depth profiles.

Reads the per-model variable dump (the text report listing, for each model,
every variable's dims / units / time axis / runs present, plus a
"not available in any run" line) and writes an Excel workbook:

  permafrost_readiness  one row per model: can definitions 1 (soilT ~3 m) and
                        2 (ALT <= 3 m) be applied, what layer would be used,
                        where land fraction comes from, caveats
  depth_profiles        every depth axis found (model, variable, level, depth)
  availability          model x variable matrix: number of runs present
                        (blank = not available; "in file*" = file found but the
                        variable is stored under another name)
  variable_detail       every variable entry from the dump, one row each
  notes                 definitions and how to read the sheets

Usage:
    python summarise_availability.py variable_dump.txt [out.xlsx]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

TARGET, WINDOW = 3.0, (2.0, 4.0)

FOCUS = [
    "soilT", "soilTemp", "alt", "fdepth", "soilIce", "cSoilFrozen", "tas",
    "sftlf", "landCoverFrac", "cSoil", "cSoilAbove1m", "cSoilBelow1m",
    "cSoilLayers", "cPoolVr", "mrsoLayer", "wtd", "snowDepth", "ch4", "rh", "nbp",
]

# Things seen in the dump that the parser cannot infer on its own.
CAVEATS = {
    "BEPS": "soilT has no depth coordinate; per-cell layer depths come from "
            "soil_layer_top/bottom_depth in the cPoolVr file (used automatically). "
            "Only ukesm runs.",
    "BiomeE": "soilT has a single level (depth unknown) and -1e5 fill values; no ALT.",
    "CARDAMOM_JPL": "3 soil layers with no depths (D_TEMP_LY1-3); no ALT.",
    "CLASSIC": "No data found in any run.",
    "CLM": "Files are split into time chunks (2024-2100 in the registry file); "
           "loaders stitch the siblings. ALT = 42 m where no permafrost.",
    "CoLM": "No ALT: definition 2 uses ALT derived from the soilT profile. sftlf is in %.",
    "DLEM": "No soil temperature or ALT.",
    "DVM_DOS_TEM": "y/x grid without lat/lon coordinates and not registered in wr.models; "
                   "soilT layers have no depths (likely dynamic). Needs regridding first.",
    "EDv3": "No soil temperature or ALT. Land fraction file has area/landFrac/landArea.",
    "ELM": "No data found in any run.",
    "JSBACH": "5 soil layers with no depth coordinate: add confirmed node depths to "
              "KNOWN_LAYER_DEPTHS (standard JSBACH node ~2.68 m would qualify). "
              "sftlf long_name is 'lake mask' -- check it before using as land fraction.",
    "JULES": "soilT first time step is all NaN (check). Land fraction file holds 'land'.",
    "LPJ_EOSIM": "soilT has 8 'pool' levels without depths. ALT ranges 0.1-2 m: "
                 "values at 2 m look like a cap, so ALT <= 3 m cannot separate "
                 "'thaws to 2 m' from 'no permafrost' -- cross-check.",
    "LPJ_GUESS": "SoilT only in hist/ctrl runs; structure unknown.",
    "LPJmL6": "No data found in any run.",
    "LPX_Bern": "Soil column only reaches 1.75 m: no layer in the 2-4 m window.",
    "ORCHIDEE_MICT_CALIPSO": "32 thermal levels to 35.6 m (solth); time dim 'time_counter'. "
                             "Only 5 runs. Land fraction via area_weight_path (Areas/CONTFRAC).",
    "VISIT_UT": "soilT stored as 'tsoil' (layout unknown); -9999 fill values in tas.",
    "TEM": "Soil column only reaches 2.0 m: the bottom layer sits on the edge of the window, "
           "and derived ALT cannot see thaw between 2 and 3 m.",
    "CLM_FATES": "soilT stored as 'tsl', ALT as 'ALT' (registry read renames); tsl is probably on "
                 "the same 20-level depth axis as soilIce (0.01-8.03 m, node 2.99 m). "
                 "Different grid (192x288).",
}

# Models whose Tom adapters define area_weight_path (from audit_area_weights.py).
AREA_WEIGHT_PATH = {"CLM", "ORCHIDEE_MICT_CALIPSO"}


def parse(path: Path) -> dict:
    models, cur, var = {}, None, None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^=== (.+) ===$", line)
        if m:
            cur, var = m.group(1), None
            models[cur] = {"vars": {}, "missing": []}
            continue
        if cur is None:
            continue
        m = re.match(r"^  not available in any run: (.*)$", line)
        if m:
            models[cur]["missing"] = [v.strip() for v in m.group(1).split(",")]
            var = None
            continue
        m = re.match(r"^  ([A-Za-z0-9_]+): (.*)$", line)
        if m:
            var = m.group(1)
            models[cur]["vars"][var] = {"head": m.group(2), "detail": []}
            continue
        if line.startswith("      ") and var:
            models[cur]["vars"][var]["detail"].append(line.strip())
    return models


def describe(entry: dict) -> dict:
    head, det = entry["head"], entry["detail"]
    out = {"dims": "", "units": "", "long_name": "", "in_file_as": "", "time_units": "",
           "steps": None, "first_step": "", "runs_present": None, "runs_list": "",
           "other_vars": "", "depth_axes": []}
    m = re.match(r"\((.*?)\)", head)
    if m:
        out["dims"] = m.group(1)
    if (m := re.search(r"units='([^']*)'", head)):
        out["units"] = m.group(1)
    if (m := re.search(r"long_name='([^']*)'", head)):
        out["long_name"] = m.group(1)
    if (m := re.search(r"file has \[(.*?)\]", head)):
        out["in_file_as"] = m.group(1).replace("'", "")
    for d in det:
        if d.startswith("time:"):
            if (m := re.search(r"\((\d+) steps", d)):
                out["steps"] = int(m.group(1))
            if (m := re.search(r"units='([^']*)'", d)):
                out["time_units"] = m.group(1)
        elif d.startswith("first step:"):
            out["first_step"] = d.split(":", 1)[1].strip()
        elif d.startswith("present in"):
            if (m := re.match(r"present in (\d+)/(\d+) runs: (.*?)(\s+\(detail.*)?$", d)):
                out["runs_present"] = int(m.group(1))
                out["runs_list"] = m.group(3)
        elif d.startswith("other variables in file:"):
            out["other_vars"] = d.split(":", 1)[1].strip()
        elif d.startswith("dim "):
            if (m := re.match(r"dim (\w+): \[(.*?)\]\s*(units='([^']*)')?", d)):
                vals = [float(x) for x in m.group(2).split(",") if x.strip()]
                out["depth_axes"].append((m.group(1), vals, m.group(4) or "", "list"))
            elif (m := re.match(r"dim (\w+): (\d+) values, ([\d.e+-]+) \.\. ([\d.e+-]+)\s*units='([^']*)'", d)):
                out["depth_axes"].append(
                    (m.group(1), [float(m.group(3)), float(m.group(4))], m.group(5), f"range of {m.group(2)}")
                )
            elif "no coordinate values" in d:
                out["depth_axes"].append((d.split()[1].rstrip(":"), [], "", "none"))
    return out


def is_depth(vals, units, kind) -> bool:
    if kind == "none" or len(vals) < 2:
        return False
    n = len(vals)
    if vals == list(range(n)) or vals == list(range(1, n + 1)):
        return False
    return units in ("m", "") and max(vals) > 0.3 and all(b > a for a, b in zip(vals, vals[1:]))


def readiness(models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, prof = [], []
    for model, v in models.items():
        V = v["vars"]
        d = {k: describe(e) for k, e in V.items()}
        for var, info in d.items():
            for dim, vals, units, kind in info["depth_axes"]:
                if is_depth(vals, units, kind) and kind == "list":
                    for i, z in enumerate(vals):
                        prof.append({"model": model, "variable": var, "dim": dim,
                                     "level": i, "depth_m": z})

        st = d.get("soilT")
        st_status, layer, nlev, depth_src, deepest = "", "", "", "", ""
        if st is None:
            st_status = "NO - no soil temperature"
        elif st["in_file_as"]:
            st_status = "CHECK - stored under another name; resolved at run time"
            depth_src = f"file has: {st['in_file_as']}"
        else:
            dims = dict(re.findall(r"(\w+)=(\d+)", st["dims"]))
            lev = [k for k in dims if k not in ("time", "time_counter", "lat", "lon",
                                                "latitude", "longitude", "x", "y")]
            if not lev:
                st_status, nlev = "NO - single level, depth unknown", 1
            else:
                nlev = int(dims[lev[0]])
                axes = {a[0]: a for a in st["depth_axes"]}
                ax = axes.get(lev[0])
                if ax and is_depth(ax[1], ax[2], ax[3]):
                    zs = ax[1]
                    deepest = max(zs)
                    if ax[3] == "list":
                        depth_src = f"coordinate '{lev[0]}'"
                        inwin = [z for z in zs if WINDOW[0] <= z <= WINDOW[1]]
                        if inwin:
                            best = min(inwin, key=lambda z: abs(z - TARGET))
                            layer = f"{best:g} m (level {zs.index(best)})"
                            st_status = "YES"
                            if best in WINDOW:
                                st_status = "YES - edge of window"
                        else:
                            st_status = f"NO - no layer in {WINDOW[0]}-{WINDOW[1]} m (deepest {deepest:g} m)"
                    else:
                        depth_src = f"coordinate '{lev[0]}' ({ax[3]} levels)"
                        st_status = "YES - layer chosen at run time" if deepest >= WINDOW[0] else "NO"
                elif model == "BEPS":
                    st_status, depth_src = "YES - per-cell depths", "cPoolVr soil_layer_top/bottom_depth"
                else:
                    st_status = "NEEDS DEPTHS - layers have no depth values"
                    depth_src = "none in file"

        alt = d.get("alt")
        if alt is None:
            if st_status.startswith("YES"):
                alt_status = "DERIVED - from soilT profile"
            else:
                alt_status = "NO"
        elif alt["in_file_as"]:
            alt_status = f"YES - stored as {alt['in_file_as'].split(',')[-1].strip()}"
        else:
            alt_status = "YES - registry 'alt'"
            rng = re.search(r"range ([\d.e+-]+) \.\. ([\d.e+-]+)", alt["first_step"])
            if rng and float(rng.group(2)) <= TARGET:
                alt_status += f" (max {rng.group(2)} m: likely capped, check)"

        sf = d.get("sftlf")
        if model in AREA_WEIGHT_PATH:
            lf = "area_weight_path"
        elif sf is None:
            lf = "none found -> spherical area, landfrac=1"
        elif sf["in_file_as"]:
            lf = f"sftlf file ({sf['in_file_as']})"
        else:
            lf = f"sftlf ({sf['units']}, '{sf['long_name']}')"

        ref = st or alt or next(iter(d.values()), None)
        rows.append({
            "model": model,
            "variables_available": len(V),
            "def1_soilT_3m": st_status,
            "layer_used_~3m": layer,
            "soilT_levels": nlev,
            "deepest_node_m": deepest,
            "depth_source": depth_src,
            "soilT_runs": st["runs_present"] if st else 0,
            "def2_ALT_le_3m": alt_status,
            "alt_runs": alt["runs_present"] if alt else 0,
            "alt_time_steps": alt["steps"] if alt else "",
            "fdepth": "yes" if "fdepth" in V else "",
            "soilIce": "yes" if "soilIce" in V else "",
            "landfrac_source": lf,
            "grid": re.sub(r"time\w*=\d+,?\s*", "", ref["dims"]).strip(", ") if ref else "",
            "caveats": CAVEATS.get(model, ""),
        })
    return pd.DataFrame(rows), pd.DataFrame(prof)


def availability(models: dict) -> pd.DataFrame:
    allvars = []
    for v in models.values():
        for k in list(v["vars"]) + v["missing"]:
            if k not in allvars:
                allvars.append(k)
    cols = [c for c in FOCUS if c in allvars] + sorted(c for c in allvars if c not in FOCUS)
    rows = []
    for model, v in models.items():
        r = {"model": model}
        for c in cols:
            if c in v["vars"]:
                info = describe(v["vars"][c])
                n = info["runs_present"]
                r[c] = f"{n} in file*" if info["in_file_as"] else n
            else:
                r[c] = None
        rows.append(r)
    return pd.DataFrame(rows)


def detail(models: dict) -> pd.DataFrame:
    rows = []
    for model, v in models.items():
        for var, e in v["vars"].items():
            i = describe(e)
            rows.append({
                "model": model, "variable": var, "dims": i["dims"], "units": i["units"],
                "long_name": i["long_name"], "stored_in_file_as": i["in_file_as"],
                "time_steps": i["steps"], "time_units": i["time_units"],
                "first_step": i["first_step"], "runs_present": i["runs_present"],
                "runs": i["runs_list"], "other_vars_in_file": i["other_vars"],
            })
    return pd.DataFrame(rows)


NOTES = [
    ("Definition 1 (soilT)", "Permafrost if soil T at ~3 m (layer nearest 3 m within 2-4 m) is <= 0 degC "
     "in every month, in at least two consecutive years. Code: permafrost_defs.permafrost_soilt."),
    ("Definition 2 (ALT)", "Permafrost if the annual maximum active-layer thickness is <= 3 m. Registry "
     "'alt' when present, else derived from the soilT profile. Code: permafrost_defs.permafrost_alt."),
    ("Land fraction", "wiemip_io.land_weights: area_weight_path -> registry sftlf file -> fields in the "
     "data file -> spherical area with landfrac=1. Source is written to each run's info JSON."),
    ("Status values", "YES = can run as is; YES - edge of window = chosen node sits on the 2 or 4 m "
     "limit; NEEDS DEPTHS = add confirmed node depths to KNOWN_LAYER_DEPTHS; CHECK = variable stored "
     "under another name, resolved by the registry read; DERIVED = ALT computed from soilT."),
    ("availability sheet", "Number of the 52 runs in which the variable is present. Blank = not available "
     "in any run. 'in file*' = file found but the variable has another name inside it."),
    ("Source", "Parsed from the variable dump file passed on the command line; caveats column combines "
     "parsed facts with observations written into CAVEATS in this script."),
]


def write(path_in: Path, out: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    models = parse(path_in)
    ready, prof = readiness(models)
    sheets = {
        "permafrost_readiness": ready,
        "depth_profiles": prof,
        "availability": availability(models),
        "variable_detail": detail(models),
        "notes": pd.DataFrame(NOTES, columns=["topic", "explanation"]),
    }
    fills = {"YES": "E2EFDA", "DERIVED": "FFF2CC", "CHECK": "FFF2CC",
             "NEEDS": "FCE4D6", "NO": "F2F2F2"}
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        for name, df in sheets.items():
            df.to_excel(xl, sheet_name=name, index=False)
        for ws in xl.book.worksheets:
            wrap = ws.title in ("permafrost_readiness", "notes")
            for cell in ws[1]:
                cell.font = Font(name="Arial", bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="305496")
                cell.alignment = Alignment(vertical="top", wrap_text=True)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.font = Font(name="Arial", size=10)
                    cell.alignment = Alignment(vertical="top", wrap_text=wrap)
            for i, col in enumerate(ws.columns, start=1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                cap = 60 if wrap else 40
                if ws.title == "availability" and i > 1:
                    cap = 8
                ws.column_dimensions[get_column_letter(i)].width = min(max(width + 2, 6), cap)
            ws.freeze_panes = "B2"
        ws = xl.book["permafrost_readiness"]
        heads = [c.value for c in ws[1]]
        for colname in ("def1_soilT_3m", "def2_ALT_le_3m"):
            j = heads.index(colname) + 1
            for r in range(2, ws.max_row + 1):
                c = ws.cell(row=r, column=j)
                key = str(c.value or "").split(" ")[0]
                if key in fills:
                    c.fill = PatternFill("solid", fgColor=fills[key])
        ws = xl.book["availability"]
        for row in ws.iter_rows(min_row=2, min_col=2):
            for c in row:
                if c.value not in (None, ""):
                    c.fill = PatternFill("solid", fgColor="E2EFDA")
                c.alignment = Alignment(horizontal="center")
        for c in ws[1][1:]:
            c.alignment = Alignment(text_rotation=90, horizontal="center")
        ws.row_dimensions[1].height = 110
    print(f"Wrote {out}")


if __name__ == "__main__":
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("wiemip_availability.xlsx")
    write(src, dst)
