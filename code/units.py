"""Every unit decision in the permafrost / carbon code lives in this file.

Policy
------
Outputs stay in the units of the model files. Nothing is converted to Pg,
M km2, K/degC or kg-from-g. Each CSV column header carries its unit, e.g.
"cVeg [kg C]" or "extent [m2]", so conversions can be done on the CSV later.

The only steps that change a unit are the ones the area weighting itself
needs. Each one is recorded in the run's info JSON / notes when it happens:

  1. Fractions in percent -> 0-1 (land fraction, PFT cover fraction),
     because a fraction multiplies an area.               -> fraction()
  2. A cell-area field in km2 -> m2, because WIEMIP stocks are per m2
     (kg m-2), so the area must be in m2 for density x area to be a plain
     mass. Area computed from the lat/lon grid is already m2.  -> area_m2()
  3. Summing a density over area removes the "m-2": "kg C m-2" x m2 -> "kg C".
     The number is not scaled.                            -> integrated_unit()

Thresholds are put into the data's units instead of converting the data:
  - 0 degC is 273.15 when soil temperature is in K, 0 when in degC.  -> freezing_point()
  - ALT and depth thresholds are in metres; non-metre files are refused.  -> check_metres()
"""

from __future__ import annotations

import re

import numpy as np

AREA_UNIT = "m2"


# --------------------------------------------------------------------------
# Headers
# --------------------------------------------------------------------------

def header(name: str, unit: str) -> str:
    """CSV column header with its unit: 'cVeg [kg C]'."""
    return f"{name} [{unit}]"


def split_header(col: str) -> tuple[str, str]:
    """'cVeg [kg C]' -> ('cVeg', 'kg C'); a header without a unit -> (col, '')."""
    m = re.match(r"^(.*?)\s*\[(.*)\]\s*$", col)
    return (m.group(1), m.group(2)) if m else (col, "")


# --------------------------------------------------------------------------
# 1. Fractions
# --------------------------------------------------------------------------

def fraction(da, name: str = "fraction"):
    """(fraction on 0-1, note). Percent (units '%' or values > 1) is divided by 100."""
    da = da.astype("f8")
    units = str(da.attrs.get("units", "")).strip()
    note = ""
    if units == "%":
        da = da / 100.0
        note = f"{name}: units '%' divided by 100 to give 0-1"
    elif float(da.max(skipna=True)) > 1.0 + 1e-6:
        da = da / 100.0
        note = f"{name}: values above 1 (units '{units}') treated as percent, divided by 100"
    return da.clip(0.0, 1.0), note


# --------------------------------------------------------------------------
# 2. Cell area
# --------------------------------------------------------------------------

def area_m2(area, reference_m2, name: str = "area"):
    """(area in m2, note). Units attributes are unreliable in WIEMIP files, so
    the median ratio to the exact spherical cell area decides: ~1 -> already
    m2; ~1e-6 -> km2, multiplied by 1e6."""
    a = area.astype("f8")
    ratio = float(np.nanmedian((a / reference_m2).where(a > 0).values))
    if not np.isfinite(ratio):
        raise ValueError(f"{name} field has no positive values")
    if 0.2 < ratio < 5.0:
        return a, ""
    if 0.2e-6 < ratio < 5.0e-6:
        return a * 1.0e6, f"{name}: km2 (units '{area.attrs.get('units', '')}') multiplied by 1e6 to m2"
    raise ValueError(f"{name} does not look like m2 or km2 (ratio to spherical area {ratio:.3g})")


# --------------------------------------------------------------------------
# 3. Integrated (area-summed) units
# --------------------------------------------------------------------------

_PER_M2 = re.compile(r"\s*(m-2|m\^-2|m\*\*-2|/m2|/m\^2|per m2)\s*$", re.IGNORECASE)


def integrated_unit(density_units: str) -> str:
    """Unit of sum(density x cell area in m2): 'kg C m-2' -> 'kg C'.

    Units that are not per m2 are kept and marked: 'X' -> 'X * m2'.
    """
    u = (density_units or "").strip()
    if not u or u in ("?", "1", "-"):
        return f"(unknown: '{u}') * m2"
    stripped = _PER_M2.sub("", u).strip()
    return stripped if stripped != u else f"{u} * m2"


def is_flux(units: str) -> bool:
    """True for rate units (per second / per year): not a stock."""
    u = (units or "").replace(" ", "").lower()
    return any(s in u for s in ("s-1", "/s", "s^-1", "yr-1", "/yr", "year-1", "day-1", "/day"))


# --------------------------------------------------------------------------
# Thresholds in the data's units
# --------------------------------------------------------------------------

_KELVIN = {"k", "kelvin", "degk", "deg_k"}
_CELSIUS = {"c", "degc", "deg_c", "celsius", "degrees_celsius", "°c", "degree_celsius"}


def freezing_point(units: str) -> tuple[float, str]:
    """(0 degC expressed in the file's temperature units, note)."""
    u = (units or "").replace(" ", "").lower()
    if u in _KELVIN:
        return 273.15, ""
    if u in _CELSIUS:
        return 0.0, ""
    if u == "":
        return 273.15, "soil temperature has no units attribute: assumed K"
    raise ValueError(f"unrecognised temperature units {units!r}")


def valid_temperature_range(units: str) -> tuple[float, float]:
    """Values outside this range are fill values (e.g. -1e5, -9999), set to NaN."""
    fp, _ = freezing_point(units)
    return fp - 123.15, fp + 126.85          # 150-400 K / -123-127 degC


def check_metres(units: str, name: str) -> str:
    """Raise unless units are metres; returns a note ('' or an assumption)."""
    u = (units or "").strip().lower()
    if u in ("m", "meter", "meters", "metre", "metres"):
        return ""
    if u == "":
        return f"{name} has no units attribute: assumed metres"
    raise ValueError(f"{name} units {units!r} are not metres; thresholds are in metres")
