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
    """(fraction on 0-1, notes as one string).

    - Values below 0 or above 100 cannot be a fraction or a percent: they are
      fill values the file did not declare (e.g. 1e20 over ocean), set to
      missing. This runs first, so a fill value cannot make a 0-1 field look
      like percent.
    - Then percent is divided by 100: when units are '%', or when the
      remaining values go above 1 (and so must be on 0-100).
    """
    da = da.astype("f8")
    units = str(da.attrs.get("units", "")).strip()
    notes = []
    bad = (da < -1e-6) | (da > 100.0 + 1e-6)
    n_bad = int(bad.sum())
    if n_bad:
        notes.append(f"{name}: {n_bad} cells outside 0-100 treated as missing (undeclared fill values)")
        da = da.where(~bad)
    if units == "%":
        da = da / 100.0
        notes.append(f"{name}: units '%' divided by 100 to give 0-1")
    elif float(da.max(skipna=True)) > 1.0 + 1e-6:
        da = da / 100.0
        notes.append(f"{name}: values up to {float(da.max(skipna=True)) * 100:.4g} (units '{units}') "
                     "treated as percent, divided by 100")
    return da.clip(0.0, 1.0), "; ".join(notes)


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
    if 0.9 < ratio < 1.1:
        return a, ""
    if 0.9e-6 < ratio < 1.1e-6:
        return a * 1.0e6, f"{name}: km2 (units '{area.attrs.get('units', '')}') multiplied by 1e6 to m2"
    # A full cell area matches the spherical area to within ~10 %. Anything else is
    # not the cell area of this grid (land-only area, another grid, other units):
    # refuse it, so the caller falls back to the spherical area and says why.
    raise ValueError(
        f"{name} is {ratio:.3g}x the spherical cell area of this grid (expected ~1, or ~1e-6 "
        f"for km2; units '{area.attrs.get('units', '')}'): not this grid's cell area, not used"
    )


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


_MASS_PER_M2 = {"kg m-2": "kg C m-2", "kg m^-2": "kg C m-2", "kg m**-2": "kg C m-2", "kg/m2": "kg C m-2",
                "g m-2": "g C m-2", "g m^-2": "g C m-2", "g m**-2": "g C m-2", "g/m2": "g C m-2"}


def carbon_label(variable: str, units: str) -> tuple[str, str]:
    """(units label, note) for a carbon stock. Label only: the value is unchanged.

    WIEMIP follows the CMIP convention that a carbon pool (cVeg, cSoil, cLeaf ...)
    in "kg m-2" is kilograms of carbon per m2, i.e. the same as "kg C m-2". Some
    models write one form, some the other, which would split one variable into
    two columns ("cVeg [kg]" and "cVeg [kg C]"). Carbon variables are labelled
    "kg C m-2" (or "g C m-2") either way.
    """
    u = (units or "").strip()
    if variable.startswith("c") and u in _MASS_PER_M2:
        new = _MASS_PER_M2[u]
        return new, f"{variable}: units '{u}' labelled '{new}' (CMIP carbon-pool convention; value unchanged)"
    return u, ""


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
