"""Permafrost definitions for WIEMIP runs.

Two dynamic definitions, both returning a yearly boolean mask (year, lat, lon):

1. Soil temperature (``permafrost_soilt``)
   A cell is permafrost in year y if the soil temperature at ~3 m (the layer
   nearest TARGET_DEPTH_M inside DEPTH_WINDOW_M) stays at or below 0 degC in
   every month of y, and y belongs to a run of at least two consecutive such
   years ("remains at or below 0 degC for at least two consecutive years").

2. Active layer thickness (``permafrost_alt``)
   A cell is permafrost in year y if the annual maximum ALT is <= 3 m.
   ALT comes from the registry variable "alt" when the model provides it;
   otherwise it is derived from the soil-temperature profile (depth of the
   0 degC crossing of the warmest-month profile, interpolated between nodes).

Both work from the registry (via ``wiemip_io.retrieve``) and handle multi-chunk
files, numeric or decoded time axes, and per-model depth conventions. Each
result carries an ``info`` dict saying which depth/layer/source was used, so the
choice is visible per model in the outputs.

Typical use
-----------
    from wiemip_io import Run
    import permafrost_defs as pf

    run = Run("CLM", "ukesm", "hl")
    res = pf.permafrost_soilt(run)            # definition 1
    res_alt = pf.permafrost_alt(run)          # definition 2
    extent = pf.extent_series(res, domain="nh")   # m2 per year
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing

import units as U
import wiemip_io
from wiemip_io import Run

# 0 degC is applied in the soil temperature's own units (units.freezing_point):
# 273.15 for K files, 0 for degC files. Temperatures are never converted.
TARGET_DEPTH_M = 3.0
DEPTH_WINDOW_M = (2.0, 4.0)     # "3 m or any other depth in the same range"
ALT_THRESHOLD_M = 3.0
MIN_CONSECUTIVE_YEARS = 2

# Names the variable may carry inside the file (registry name first).
SOILT_NAMES = ("soilT", "tsl", "tsoil", "SoilT", "soilTemp", "TSOI")
ALT_NAMES = ("alt", "ALT", "altmax", "ALTMAX")

SPATIAL_DIMS = ("lat", "lon")
TIME_DIM_ALIASES = ("time_counter", "t", "Time")

# Node depths (m) for models whose files carry no depth coordinate. Leave a
# model out (or None) until the depths are confirmed with its group: a wrong
# table silently moves the "3 m" layer. Examples to confirm, NOT active:
#   JSBACH (5 layers): bottoms 0.065, 0.319, 1.232, 4.134, 9.834 m
#                      -> nodes ~0.033, 0.192, 0.776, 2.683, 6.984 m
KNOWN_LAYER_DEPTHS: dict[str, np.ndarray | None] = {}

# Models whose layer depths live in another registry variable's file.
# model -> (registry variable, top-depth name, bottom-depth name)
DEPTH_HELPER_VARIABLES: dict[str, tuple[str, str, str]] = {
    "BEPS": ("cPoolVr", "soil_layer_top_depth", "soil_layer_bottom_depth"),
}

# Yearly values stamped exactly at 1 January 00:00 are ambiguous: some tools
# stamp the start of the averaging period (1 Jan 2024 = year 2024), others the
# end (1 Jan 2025 = year 2024). Set "end" for a model whose yearly files are
# end-stamped; such values are moved back one year. Without a setting they are
# kept on the stamped year and a note asks you to check.
#   CoLM: yearly cSoil/cVeg run from 2025-01-01 to 2301-01-01 while its monthly
#         soilT starts mid-January 2024, so the yearly stamps mark year ends.
ANNUAL_TIME_STAMP: dict[str, str] = {"CoLM": "end"}

# Physically impossible soil temperatures are fill values (BiomeE -1e5, VISIT -9999).
VALID_K = (150.0, 400.0)


class DepthUnavailable(RuntimeError):
    """The model's layer depths are unknown, or no layer lies in the window."""


class UnsupportedGrid(RuntimeError):
    """The variable is not on a regular lat/lon grid (e.g. DVM_DOS_TEM y/x)."""


@dataclass
class PermafrostResult:
    mask: xr.DataArray                 # bool (year, lat, lon)
    info: dict = field(default_factory=dict)

    @property
    def years(self) -> np.ndarray:
        return self.mask["year"].values

    def to_dataset(self) -> xr.Dataset:
        ds = xr.Dataset({"permafrost": self.mask.astype("u1")})
        ds["permafrost"].attrs.update(
            {"long_name": "permafrost (1) / not permafrost (0)", "flag_values": "0 1"}
        )
        ds.attrs.update({k: _attr(v) for k, v in self.info.items()})
        return ds


def _attr(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "; ".join(str(x) for x in v)
    return v if isinstance(v, (str, int, float)) else str(v)


def say(*parts):
    print(*parts, flush=True)


# --------------------------------------------------------------------------
# Time: (year, month) per step, whatever the encoding
# --------------------------------------------------------------------------

def year_month(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """Calendar year and month for every time step.

    Handles decoded datetimes/cftime, CF "<unit> since <date>" numbers
    (hours/days/seconds), "years since <year>" and fractional-year axes
    (LPX 2024.04, VISIT 1850.04). Fractional parts map to months.
    """
    t = da["time"]
    if np.issubdtype(t.dtype, np.datetime64) or t.dtype == object:
        return t.dt.year.values.astype(int), t.dt.month.values.astype(int)

    units = str(t.attrs.get("units") or t.encoding.get("units") or "").strip()
    cal = str(t.attrs.get("calendar") or t.encoding.get("calendar") or "standard")
    v = np.asarray(t.values, dtype="f8")
    low = units.lower()

    if "since" in low and not low.startswith("year"):
        import cftime

        dates = cftime.num2date(v, units, calendar=cal, only_use_cftime_datetimes=True)
        return (
            np.array([d.year for d in dates], dtype=int),
            np.array([d.month for d in dates], dtype=int),
        )
    if low.startswith("year") and "since" in low:
        m = re.search(r"since\s+(?:ad\s+)?(-?\d+)", low)
        yrs = (int(m.group(1)) if m else 0) + v
    elif low in ("yr", "year", "years", "") and np.nanmin(v) > 1000 and np.nanmax(v) < 3000:
        yrs = v
    else:
        raise ValueError(f"cannot interpret time axis (units={units!r})")
    y = np.floor(yrs + 1e-6).astype(int)
    month = np.clip(np.floor((yrs - y) * 12 + 1e-6).astype(int) + 1, 1, 12)
    return y, month


# --------------------------------------------------------------------------
# Opening a (possibly chunked) variable from the registry
# --------------------------------------------------------------------------

@dataclass
class Opened:
    da: xr.DataArray            # dims: time, [level], lat, lon; coords year/month on time
    level_dim: str | None
    paths: list[str]
    datasets: list[xr.Dataset]  # raw datasets, for depth-helper lookups
    notes: list[str] = field(default_factory=list)


def _pick_var(obj, names) -> xr.DataArray | None:
    if isinstance(obj, xr.DataArray):
        return obj
    for n in names:
        if n in obj.data_vars:
            return obj[n]
    big = [v for v in obj.data_vars if obj[v].ndim >= 3]
    return obj[big[0]] if len(big) == 1 else None


def _chunk_paths(path: Path) -> list[Path]:
    """Sibling files that are other time chunks of the same variable."""
    m = re.search(r"[._]\d{4}", path.name)
    if not m:
        return [path]
    prefix = path.name[: m.start()]
    pat = re.compile(re.escape(prefix) + r"[._]\d{4}.*\.nc$")
    sibs = sorted(p for p in path.parent.glob(f"{prefix}*.nc") if pat.match(p.name))
    return sibs or [path]


def _annual_jan1_stamps(da: xr.DataArray, years: np.ndarray) -> bool:
    """True for a yearly series whose every time stamp is 1 January 00:00."""
    if np.unique(years).size != years.size or years.size < 2:
        return False                                  # not one value per year
    t = da["time"]
    if np.issubdtype(t.dtype, np.datetime64) or t.dtype == object:
        dates = list(t.values)
    else:
        units = str(t.attrs.get("units") or t.encoding.get("units") or "")
        if "since" not in units or units.lower().startswith("year"):
            return False                              # plain year numbers: no day to check
        import cftime

        cal = str(t.attrs.get("calendar") or t.encoding.get("calendar") or "standard")
        dates = cftime.num2date(np.asarray(t.values, "f8"), units, calendar=cal,
                                only_use_cftime_datetimes=True)
    try:
        return all(d.month == 1 and d.day == 1 and d.hour == 0 and d.minute == 0 for d in dates)
    except AttributeError:
        d64 = np.asarray(dates, dtype="datetime64[m]")
        return bool(np.all(d64 == d64.astype("datetime64[Y]")))


def _prepare(da: xr.DataArray) -> xr.DataArray:
    """time dim name, (year, month) coords, integer time index, lat/lon conventions."""
    for alias in TIME_DIM_ALIASES:
        if alias in da.dims and "time" not in da.dims:
            da = da.rename({alias: "time"})
    if "time" not in da.dims:
        raise ValueError(f"no time dimension in {da.name} (dims {da.dims})")
    years, months = year_month(da)
    jan1 = _annual_jan1_stamps(da, years)
    da = da.assign_coords(time=np.arange(da.sizes["time"]))
    da = da.assign_coords(year=("time", years), month=("time", months))
    da = wiemip_io.standardise(da)
    da.attrs["_annual_jan1_stamps"] = int(jan1)
    if not all(d in da.dims for d in SPATIAL_DIMS):
        raise UnsupportedGrid(
            f"{da.name}: dims {da.dims} are not lat/lon. If this is a regular lat/lon grid "
            "without coordinates, run infer_grid.py and add the result to "
            "wiemip_io.GRID_OVERRIDES"
        )
    return da


class _StitchedTime(BackendArray):
    """Several time chunks presented as one array, read only when indexed.

    xr.concat would load every chunk into memory (without dask). This keeps
    each chunk lazy: indexing a block of time steps reads just those steps
    from the chunk(s) that hold them.
    """

    def __init__(self, pieces, piece_idx, local_idx):
        self.pieces = pieces                  # lazy DataArrays, same dims, time first
        self.piece_idx = piece_idx            # chunk number for each output time step
        self.local_idx = local_idx            # time index within that chunk
        self.shape = (len(piece_idx),) + tuple(pieces[0].shape[1:])
        self.dtype = pieces[0].dtype

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.OUTER, self._raw
        )

    def _raw(self, key):
        k0, rest = key[0], tuple(key[1:])
        sel = np.arange(self.shape[0])[k0]
        scalar = np.ndim(sel) == 0
        sel = np.atleast_1d(sel)
        if sel.size == 0:
            out_shape = (0,) + tuple(np.empty(self.shape[1:])[rest].shape)
            return np.empty(out_shape, dtype=self.dtype)
        p, loc = self.piece_idx[sel], self.local_idx[sel]
        cuts = np.r_[0, np.nonzero(np.diff(p))[0] + 1, sel.size]
        parts = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            l = loc[a:b]
            t = slice(int(l[0]), int(l[-1]) + 1) if np.all(np.diff(l) == 1) else l
            parts.append(np.asarray(self.pieces[p[a]].variable[(t,) + rest].values))
        out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        return out[0] if scalar else out


def _stitch(pieces: list[xr.DataArray], order_piece: np.ndarray, order_local: np.ndarray,
            year: np.ndarray, month: np.ndarray) -> xr.DataArray:
    """One lazy DataArray from chunk pieces, in the given time order."""
    first = pieces[0]
    var = xr.Variable(
        first.dims,
        indexing.LazilyIndexedArray(_StitchedTime(pieces, order_piece, order_local)),
        attrs=dict(first.attrs),
    )
    coords = {k: v for k, v in first.coords.items() if "time" not in v.dims}
    coords.update(time=np.arange(order_piece.size), year=("time", year), month=("time", month))
    return xr.DataArray(var, coords=coords, name=first.name)


def _open_lazy(path, names):
    """(dataset, variable) opened lazily; nothing is read until indexed."""
    ds = xr.open_dataset(path, decode_times=False)
    return ds, _pick_var(ds, names)


class RegistryReadSkipped(RuntimeError):
    """The file cannot be opened directly and the registry read was not allowed."""


def open_variable(run: Run, variable: str, names: tuple[str, ...],
                  registry_fallback: bool = True) -> Opened:
    """Open every time chunk of a registry variable as one lazily-read array.

    Files are opened directly and lazily; the registry's own read is used only
    when the file cannot be opened or none of `names` is in it. That read may
    load the whole variable into memory, so callers that only need the grid
    pass registry_fallback=False. No data is loaded here otherwise: values are
    read block by block by the code that uses them.
    """
    file = wiemip_io.retrieve(variable, run.model, run.forcing, run.simulation)
    path = Path(str(file.path))
    paths = _chunk_paths(path)
    notes, datasets, pieces = [], [], []
    if len(paths) > 1:
        notes.append(f"{len(paths)} time chunks: " + ", ".join(p.name for p in paths))

    for p in paths:
        da = None
        try:
            ds, da = _open_lazy(p, names)
            datasets.append(ds)
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception as e:
            notes.append(f"{p.name}: direct open failed ({type(e).__name__})")
        if da is None and len(paths) == 1 and not registry_fallback:
            raise RegistryReadSkipped(
                f"{run.tag}/{variable}: {p} cannot be opened directly; the registry read "
                "(which may load the whole variable) was skipped"
            )
        if da is None and len(paths) == 1:
            try:
                da = _pick_var(file.read(), names)    # registry handles renames
                notes.append("variable read through the registry (may load the whole file)")
            except MemoryError:
                raise                       # never hide running out of memory
            except Exception as e:
                notes.append(f"registry read failed ({type(e).__name__})")
        if da is None:
            raise KeyError(f"{run.tag}: none of {names} found in {p.name}")
        da = wiemip_io.apply_grid_override(run.model, da)      # y/x -> lat/lon where configured
        pieces.append(_prepare(da))

    extra = [d for d in pieces[0].dims if d not in ("time", "lat", "lon")]
    if len(extra) > 1:
        raise ValueError(f"{run.tag}/{variable}: unexpected extra dims {extra}")
    level_dim = extra[0] if extra else None
    order_dims = ("time",) + ((level_dim,) if level_dim else ()) + ("lat", "lon")
    pieces = [pc.transpose(*order_dims) for pc in pieces]

    # Yearly series stamped at 1 January: shift if the model is configured as end-stamped.
    if any(pc.attrs.get("_annual_jan1_stamps") for pc in pieces):
        if ANNUAL_TIME_STAMP.get(run.model) == "end":
            pieces = [pc.assign_coords(year=("time", pc["year"].values - 1)) for pc in pieces]
            notes.append("yearly values stamped 1 January of the following year (end of period): "
                         "moved back one year (ANNUAL_TIME_STAMP)")
        else:
            notes.append("yearly values are stamped 1 January 00:00: kept on the stamped year. If they "
                         "mark the END of each year, set ANNUAL_TIME_STAMP['" + run.model + "'] = 'end'")

    # Time order across chunks; duplicated (year, month) steps keep their first occurrence.
    year = np.concatenate([pc["year"].values for pc in pieces])
    month = np.concatenate([pc["month"].values for pc in pieces])
    piece_of = np.concatenate([np.full(pc.sizes["time"], i) for i, pc in enumerate(pieces)])
    local = np.concatenate([np.arange(pc.sizes["time"]) for pc in pieces])
    _, order = np.unique(year * 12 + month, return_index=True)
    if order.size < year.size:
        notes.append(f"dropped {year.size - order.size} duplicated time steps")

    if len(pieces) == 1:
        da = pieces[0].isel(time=order).assign_coords(time=np.arange(order.size))
    else:
        da = _stitch(pieces, piece_of[order], local[order], year[order], month[order])
    da.attrs["wiemip_path"] = str(paths[0])      # lets wiemip_io.get_landfrac look in the data file
    return Opened(da, level_dim, [str(p) for p in paths], datasets, notes)


# --------------------------------------------------------------------------
# Layer depths
# --------------------------------------------------------------------------

def _looks_like_depths(values, attrs) -> bool:
    v = np.asarray(values)
    if not np.issubdtype(v.dtype, np.number) or v.size < 2:
        return False
    v = v.astype("f8")
    n = v.size
    if np.allclose(v, np.arange(n)) or np.allclose(v, np.arange(1, n + 1)):
        return False                     # layer indices, not depths
    if np.any(np.diff(v) <= 0) or v.min() < 0:
        return False
    units = str(attrs.get("units", "")).lower()
    return units in ("m", "meter", "meters", "metre", "metres", "") and v.max() > 0.3


def resolve_depths(run: Run, op: Opened) -> tuple[xr.DataArray, str]:
    """Node depths (m) of the soil layers: (level,) or (level, lat, lon)."""
    da, lev = op.da, op.level_dim
    if lev is None:
        raise DepthUnavailable(f"{run.model}: soil temperature has a single level, depth unknown")
    nlev = da.sizes[lev]

    # 1. coordinate values on the level dimension
    if lev in da.coords and _looks_like_depths(da[lev].values, da[lev].attrs):
        return xr.DataArray(da[lev].values.astype("f8"), dims=lev), f"coordinate '{lev}'"

    # 2. bounds or depth variables in the same file(s)
    for ds in op.datasets:
        for name, var in ds.variables.items():
            dims = var.dims
            if len(dims) == 2 and var.shape == (nlev, 2) and ("bnd" in name or "bound" in name):
                mid = np.asarray(var.values, dtype="f8").mean(axis=1)
                if _looks_like_depths(mid, {"units": var.attrs.get("units", "m")}):
                    return xr.DataArray(mid, dims=lev), f"midpoints of '{name}'"
            if len(dims) == 1 and var.shape == (nlev,) and name not in (lev,) and "depth" in name.lower():
                if _looks_like_depths(var.values, var.attrs):
                    return xr.DataArray(np.asarray(var.values, "f8"), dims=lev), f"variable '{name}'"

    # 3. confirmed per-model table
    known = KNOWN_LAYER_DEPTHS.get(run.model)
    if known is not None and len(known) == nlev:
        return xr.DataArray(np.asarray(known, "f8"), dims=lev), "KNOWN_LAYER_DEPTHS table"

    # 4. per-cell depths stored with another variable (BEPS)
    helper = DEPTH_HELPER_VARIABLES.get(run.model)
    if helper is not None:
        var, top, bot = helper
        try:
            f = wiemip_io.retrieve(var, run.model, run.forcing, run.simulation)
            with xr.open_dataset(str(f.path), decode_times=False) as ds:
                t, b = ds[top].load(), ds[bot].load()
            mid = (t + b) / 2.0
            ldim = [d for d in mid.dims if mid.sizes[d] == nlev and d not in ("lat", "lon", "latitude", "longitude")]
            if len(ldim) == 1:
                mid = wiemip_io.standardise(mid.rename({ldim[0]: lev})).transpose(lev, "lat", "lon")
                mid = mid.assign_coords(lat=da.lat, lon=da.lon)
                return mid, f"per-cell midpoints of {top}/{bot} in {var} file"
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception as e:
            raise DepthUnavailable(f"{run.model}: depth helper {var} unreadable: {e}") from e

    raise DepthUnavailable(
        f"{run.model}: {nlev} layers on dim '{lev}' with no depth information; "
        "add confirmed node depths to KNOWN_LAYER_DEPTHS"
    )


DEPTH_MODES = ("nearest", "shallower", "deeper", "interp", "bracket")
MAX_INTERP_GAP_M = 2.0     # widest node spacing allowed for interp / bracket

# Per-model depth settings that override whatever is passed in (keys as in
# permafrost_soilt: target, window, mode, max_gap, fallback). Examples:
#   DEPTH_OVERRIDES["TEM"] = dict(mode="nearest", window=(2.0, 4.0))   # 2 m bottom node only
#   DEPTH_OVERRIDES["CoLM"] = dict(max_gap=2.0)                         # nodes 2.865 / 4.739 m
DEPTH_OVERRIDES: dict[str, dict] = {}


def _select_nodes(z, target, window, mode, max_gap, fallback):
    """Per-cell node indices k0, k1, weight w and validity, plus a fallback flag.

    z: (nlev,) or (nlev, lat, lon). Outputs have z.shape[1:] (0-d for 1-D z).
    """
    lo, hi = window
    fin = np.isfinite(z)
    inwin = fin & (z >= lo) & (z <= hi)

    def argbest(cost):
        k = np.argmin(cost, axis=0)
        return k, np.isfinite(np.min(cost, axis=0))

    def single(cost):
        k, ok = argbest(cost)
        return k, k, np.zeros(k.shape), ok

    simple = {
        "nearest": lambda: single(np.where(inwin, np.abs(z - target), np.inf)),
        "shallower": lambda: single(np.where(inwin & (z <= target), target - z, np.inf)),
        "deeper": lambda: single(np.where(inwin & (z >= target), z - target, np.inf)),
    }
    if mode in simple:
        k0, k1, w, ok = simple[mode]()
        return k0, k1, w, ok, np.zeros(ok.shape, bool)
    if mode not in ("interp", "bracket"):
        raise ValueError(f"mode must be one of {DEPTH_MODES}, got {mode!r}")

    k0, ok0 = argbest(np.where(fin & (z <= target), target - z, np.inf))
    k1, ok1 = argbest(np.where(fin & (z >= target), z - target, np.inf))
    take = lambda k: np.take_along_axis(z, np.asarray(k)[None], axis=0)[0]
    z0, z1 = take(k0), take(k1)
    ok = ok0 & ok1 & ((z1 - z0) <= max_gap)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(z1 > z0, (target - z0) / (z1 - z0), 0.0)
    used_fb = np.zeros(ok.shape, bool)
    if fallback:
        fk0, fk1, fw, fok, _ = _select_nodes(z, target, window, fallback, max_gap, None)
        use = ~ok & fok
        k0, k1, w = np.where(use, fk0, k0), np.where(use, fk1, k1), np.where(use, fw, w)
        ok, used_fb = ok | use, use
    return k0, k1, w, ok, used_fb


def depth_picker(
    depths: xr.DataArray, lev: str, target: float, window, mode: str,
    max_gap: float = MAX_INTERP_GAP_M, fallback: str | None = "nearest",
):
    """Build pick(block) -> ndarray(time, lat, lon) for the chosen depth.

    Modes (what happens when no node sits exactly at `target`):
      nearest    node closest to target, inside `window`
      shallower  deepest node at or above target, inside `window`
      deeper     shallowest node at or below target, inside `window`
      interp     linear in depth between the two nodes bracketing target,
                 if they are <= `max_gap` apart (window not used)
      bracket    both bracketing nodes must be frozen: uses the warmer of the
                 two each month (conservative; same node limits as interp)
    For interp/bracket, cells that cannot be bracketed (column too shallow,
    nodes too far apart) use `fallback` ("nearest", "shallower", "deeper",
    or None = leave the cell out).
    """
    z = np.asarray(depths.values, dtype="f8")
    zz = z if z.ndim > 1 else z.reshape(-1)
    k0, k1, w, ok, fb = _select_nodes(zz, target, window, mode, max_gap, fallback)
    nodes = np.round(z, 3).tolist() if z.ndim == 1 else "per-cell"
    if not np.any(ok):
        raise DepthUnavailable(
            f"mode={mode!r}: no usable node for {target} m "
            f"(window {window[0]}-{window[1]} m, max_gap {max_gap} m; nodes: {nodes})"
        )
    used = np.unique(np.r_[np.ravel(k0[ok]), np.ravel(k1[ok])])
    remap = np.zeros(zz.shape[0], dtype=int)
    remap[used] = np.arange(used.size)
    per_cell = z.ndim > 1

    def pick(block):
        a = block.isel({lev: used.tolist()}).values          # (t, nused, lat, lon)
        if per_cell:
            t0 = np.take_along_axis(a, remap[k0][None, None], axis=1)[:, 0]
            t1 = np.take_along_axis(a, remap[k1][None, None], axis=1)[:, 0]
        else:
            t0, t1 = a[:, remap[int(k0)]], a[:, remap[int(k1)]]
        out = np.maximum(t0, t1) if mode == "bracket" else (1 - w) * t0 + w * t1
        out = np.asarray(out, dtype="f4")
        if per_cell:
            out[:, ~ok] = np.nan
        return out

    take = lambda k: np.take_along_axis(zz, np.asarray(k)[None], axis=0)[0]
    z0, z1 = take(k0), take(k1)
    eff = np.where(z0 == z1, z0, z0 + w * (z1 - z0))
    if mode == "bracket":
        eff = np.where(z0 == z1, z0, np.maximum(z0, z1))
    if per_cell:
        desc = (f"{mode}, per-cell, effective {np.nanmin(eff[ok]):.2f}-{np.nanmax(eff[ok]):.2f} m; "
                f"fallback ({fallback}) in {int(fb.sum())} of {int(ok.sum())} cells")
        depth_m = float(np.nanmedian(eff[ok]))
    else:
        z0f, z1f = float(z0), float(z1)
        if z0f == z1f:
            desc = f"{mode}: layer {int(k0)} at {z0f:.3f} m" + (f" (fallback {fallback})" if fb else "")
        else:
            desc = (f"bracket: nodes {z0f:.3f} / {z1f:.3f} m, both must be frozen" if mode == "bracket"
                    else f"interp: nodes {z0f:.3f} / {z1f:.3f} m, weight {float(w):.2f} on deeper")
        depth_m = float(eff) if mode != "bracket" else target
    return pick, {"depth_m": depth_m, "depth_choice": desc, "depth_mode": mode,
                  "max_gap_m": max_gap, "fallback": str(fallback)}


# --------------------------------------------------------------------------
# Annual reduction and consecutive-year rule
# --------------------------------------------------------------------------

def _clean_t(a: np.ndarray, units: str) -> np.ndarray:
    """Soil temperature in its own units, with fill values (-1e5, -9999) set to NaN."""
    a = a.astype("f4", copy=False)
    lo, hi = U.valid_temperature_range(units)
    a[(a < lo) | (a > hi)] = np.nan
    return a


def _complete_years(year: np.ndarray, per_year: int) -> np.ndarray:
    ys, counts = np.unique(year, return_counts=True)
    bad = ys[counts != per_year]
    if bad.size:
        warnings.warn(f"dropping {bad.size} incomplete year(s): {bad[:5].tolist()}...")
    return ys[counts == per_year]


def annual_reduce(da: xr.DataArray, pick, reducer=np.max, block_years: int = 10):
    """Apply pick() to time blocks, reduce each complete year -> (years, (ny, lat, lon)).

    NaN in any month propagates (a year with a missing month is not frozen).
    """
    year = da["year"].values
    per_year = int(np.median(np.unique(year, return_counts=True)[1]))
    per_year = 12 if per_year >= 12 else 1
    years = _complete_years(year, per_year)
    out = []
    for i in range(0, years.size, block_years):
        ys = years[i : i + block_years]
        t = np.where(np.isin(year, ys))[0]
        block = da.isel(time=slice(t[0], t[-1] + 1))
        vals = pick(block)
        yb = year[t[0] : t[-1] + 1]
        for y in ys:
            out.append(reducer(vals[yb == y], axis=0))
    return years, np.stack(out)


def consecutive(flags: np.ndarray, years: np.ndarray, min_years: int) -> np.ndarray:
    """True where a year belongs to a run of >= min_years consecutive True years.

    Runs break at gaps in `years`. An isolated True year (e.g. the final year
    with an unfrozen year before it) is not counted.
    """
    f = np.asarray(flags, dtype=bool)
    if min_years <= 1:
        return f
    fwd = np.zeros(f.shape, dtype=np.int16)
    bwd = np.zeros(f.shape, dtype=np.int16)
    contig = np.r_[False, np.diff(years) == 1]
    for t in range(f.shape[0]):
        prev = fwd[t - 1] if (t and contig[t]) else 0
        fwd[t] = (prev + 1) * f[t]
    for t in range(f.shape[0] - 1, -1, -1):
        nxt = bwd[t + 1] if (t + 1 < f.shape[0] and contig[t + 1]) else 0
        bwd[t] = (nxt + 1) * f[t]
    return f & ((fwd + bwd - 1) >= min_years)


def _mask_da(arr, years, like: xr.DataArray, name: str) -> xr.DataArray:
    return xr.DataArray(
        arr, dims=("year", "lat", "lon"),
        coords={"year": years, "lat": like.lat, "lon": like.lon}, name=name,
    )


# --------------------------------------------------------------------------
# Definition 1: soil temperature at ~3 m, two consecutive years
# --------------------------------------------------------------------------

def soilt_at_depth_annual_max(
    run: Run, target: float = TARGET_DEPTH_M, window=DEPTH_WINDOW_M, mode: str = "nearest",
    max_gap: float = MAX_INTERP_GAP_M, fallback: str | None = "nearest",
) -> tuple[xr.DataArray, dict]:
    """Warmest-month soil temperature at ~target m, per year (year, lat, lon), in the file's units."""
    op = open_variable(run, "soilT", SOILT_NAMES)
    depths, depth_src = resolve_depths(run, op)
    pick_raw, choice = depth_picker(depths, op.level_dim, target, window, mode, max_gap, fallback)
    units = str(op.da.attrs.get("units", ""))
    freeze, fnote = U.freezing_point(units)

    def pick(block):
        return _clean_t(pick_raw(block), units)

    years, tmax = annual_reduce(op.da, pick, np.max)
    info = {
        "variable": "soilT",
        "depth_source": depth_src,
        **choice,
        "depth_window_m": f"{window[0]}-{window[1]}",
        "soilT_units": units or "(none)",
        "freezing_point_in_file_units": freeze,
        "files": op.paths,
        "notes": op.notes + ([fnote] if fnote else []),
    }
    out = _mask_da(tmax, years, op.da, "soilT_annual_max")
    out.attrs["units"] = units
    return out, info


def permafrost_soilt(
    run: Run,
    target: float = TARGET_DEPTH_M,
    window=DEPTH_WINDOW_M,
    min_years: int = MIN_CONSECUTIVE_YEARS,
    mode: str = "nearest",
    max_gap: float = MAX_INTERP_GAP_M,
    fallback: str | None = "nearest",
) -> PermafrostResult:
    """Definition 1: T(~3 m) <= 0 degC all year, for >= `min_years` consecutive years.

    Depth options are described in `depth_picker`. Entries in
    DEPTH_OVERRIDES[run.model] replace the arguments for that model.
    """
    opts = dict(target=target, window=window, mode=mode, max_gap=max_gap, fallback=fallback)
    override = DEPTH_OVERRIDES.get(run.model, {})
    opts.update(override)
    target = opts["target"]
    tmax, info = soilt_at_depth_annual_max(run, **opts)
    if override:
        info["depth_override"] = str(override)
    frozen = tmax.values <= info["freezing_point_in_file_units"]   # NaN -> False
    pf = consecutive(frozen, tmax.year.values, min_years)
    info.update(
        {
            "method": "soilt3m",
            "definition": (
                f"soil T at ~{target} m <= 0 degC in every month, "
                f"in >= {min_years} consecutive years"
            ),
            "model": run.model, "forcing": run.forcing, "simulation": run.simulation,
        }
    )
    say(f"  {run.tag}: soilT {info['depth_choice']} ({info['depth_source']})")
    return PermafrostResult(_mask_da(pf, tmax.year.values, tmax, "permafrost"), info)


def depth_sensitivity(
    run: Run,
    modes=DEPTH_MODES,
    domain: str = "nh",
    min_years: int = MIN_CONSECUTIVE_YEARS,
    weights: "wiemip_io.LandWeights | None" = None,
    **depth_kw,
):
    """Extent (m2) per year for each depth mode, plus what each mode used.

    Returns (extents DataFrame indexed by year, one column per mode;
             info DataFrame, one row per mode).
    """
    import pandas as pd

    ext, rows = {}, []
    saved = DEPTH_OVERRIDES.pop(run.model, None)     # compare modes, not overrides
    try:
        for mode in modes:
            try:
                res = permafrost_soilt(run, mode=mode, min_years=min_years, **depth_kw)
            except DepthUnavailable as e:
                rows.append({"mode": mode, "depth_choice": f"unavailable: {e}"})
                continue
            if weights is None:
                weights = wiemip_io.land_weights(run.model, run.forcing, run.simulation, res.mask)
            ext[mode] = pd.Series(extent_series(res, weights, domain), index=res.years)
            rows.append({"mode": mode, "depth_m": res.info["depth_m"],
                         "depth_choice": res.info["depth_choice"],
                         "mean_extent_m2": float(ext[mode].mean())})
    finally:
        if saved is not None:
            DEPTH_OVERRIDES[run.model] = saved
    return pd.DataFrame(ext).rename_axis("year"), pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Definition 2: active layer thickness <= 3 m
# --------------------------------------------------------------------------

def _alt_from_profile(tmax: np.ndarray, z: np.ndarray, freeze: float) -> np.ndarray:
    """Depth (m) of the first 0 degC crossing of an annual-max profile.

    tmax: (nlev, lat, lon) K; z: (nlev,) or (nlev, lat, lon) node depths.
    Returns 0 if the top node never thaws, +inf if no node stays frozen,
    NaN where the column has no data. Taliks below the first frozen node
    are ignored.
    """
    if z.ndim == 1:
        z = np.broadcast_to(z.reshape((-1,) + (1,) * (tmax.ndim - 1)), tmax.shape)
    frozen = tmax <= freeze
    has_data = np.isfinite(tmax).any(axis=0)
    any_frozen = frozen.any(axis=0)
    k = np.argmax(frozen, axis=0)
    km1 = np.maximum(k - 1, 0)
    take = lambda a, i: np.take_along_axis(a, i[None], axis=0)[0]
    zk, tk, zp, tp = take(z, k), take(tmax, k), take(z, km1), take(tmax, km1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.clip((tp - freeze) / (tp - tk), 0.0, 1.0)
    alt = np.where(k == 0, 0.0, zp + np.nan_to_num(frac, nan=1.0) * (zk - zp))
    alt = np.where(any_frozen, alt, np.inf)
    return np.where(has_data, alt, np.nan)


def derive_alt_from_soilt(run: Run, block_years: int = 1) -> tuple[xr.DataArray, dict]:
    """Annual ALT (m) from the soil-temperature profile."""
    op = open_variable(run, "soilT", SOILT_NAMES)
    depths, depth_src = resolve_depths(run, op)
    units = str(op.da.attrs.get("units", ""))
    freeze, fnote = U.freezing_point(units)
    z = depths.values

    def pick(block):
        return _clean_t(block.values, units)              # (t, nlev, lat, lon)

    def reducer(vals, axis=0):
        return _alt_from_profile(np.max(vals, axis=axis), z, freeze)

    years, alt = annual_reduce(op.da, pick, reducer, block_years=block_years)
    info = {
        "alt_source": f"derived from soilT profile ({depth_src})",
        "column_bottom_m": float(np.nanmax(z)),
        "alt_units": "m (layer depths)",
        "soilT_units": units or "(none)",
        "files": op.paths, "notes": op.notes + ([fnote] if fnote else []),
    }
    return _mask_da(alt, years, op.da, "alt"), info


def load_alt_annual(run: Run) -> tuple[xr.DataArray, dict]:
    """Annual-maximum ALT (m): registry 'alt' if present, else derived from soilT."""
    try:
        op = open_variable(run, "alt", ALT_NAMES)
    except (FileNotFoundError, KeyError) as e:
        say(f"  {run.tag}: no registry ALT ({type(e).__name__}); deriving from soilT")
        return derive_alt_from_soilt(run)
    if op.level_dim is not None:
        raise ValueError(f"{run.tag}: alt has an unexpected extra dim {op.level_dim}")
    alt_units = str(op.da.attrs.get("units", ""))
    unote = U.check_metres(alt_units, "alt")              # threshold is in metres

    def pick(block):
        a = block.values.astype("f4")
        a[a < 0] = np.nan
        return a

    years, alt = annual_reduce(op.da, pick, np.max)
    return _mask_da(alt, years, op.da, "alt"), {
        "alt_source": "registry variable 'alt'", "alt_units": alt_units or "(none)",
        "files": op.paths, "notes": op.notes + ([unote] if unote else []),
    }


def _alt_cap(alt: np.ndarray, threshold: float) -> tuple[float | None, list[str]]:
    """Detect a 'no permafrost' sentinel: many cells sitting exactly at the max.

    Models write the column bottom (CLM 42 m) or a cap (LPJ_EOSIM 2 m) where
    no permafrost exists. If that cap is <= threshold, ALT alone cannot tell
    'thaws to 2 m' from 'no permafrost' -- flagged loudly.
    """
    finite = alt[np.isfinite(alt)]
    notes = []
    if finite.size == 0:
        return None, ["ALT has no finite values"]
    cap = float(finite.max())
    share = float(np.isclose(finite, cap, rtol=0, atol=1e-3).mean())
    if share < 0.02:
        return None, notes
    notes.append(f"{share:.0%} of ALT values sit at the maximum {cap:g} m: treated as 'no permafrost'")
    if cap <= threshold:
        msg = (
            f"ALT is capped at {cap:g} m (<= threshold {threshold:g} m): cells at the cap "
            "are excluded, but true ALT values of exactly the cap are lost too. "
            "Cross-check this model against the soil-temperature definition."
        )
        warnings.warn(msg)
        notes.append(msg)
    return cap, notes


def permafrost_alt(
    run: Run, threshold: float = ALT_THRESHOLD_M, min_years: int = 1,
) -> PermafrostResult:
    """Definition 2: annual maximum ALT <= `threshold` m.

    `min_years` > 1 additionally requires that many consecutive qualifying
    years (default 1: the definition as stated, year by year).
    """
    alt, info = load_alt_annual(run)
    a = alt.values
    if info["alt_source"].startswith("derived"):
        cap, notes = None, []          # derived ALT marks no-permafrost as +inf, no sentinel
    else:
        cap, notes = _alt_cap(a, threshold)
    bottom = info.get("column_bottom_m")
    if bottom is not None and bottom < threshold:
        msg = (f"soil column only reaches {bottom:g} m (< {threshold:g} m): a column thawed "
               "to the bottom may still have ALT <= threshold; such cells count as non-permafrost")
        warnings.warn(msg)
        notes.append(msg)
    ok = np.isfinite(a) & (a <= threshold)
    if cap is not None:
        ok &= ~np.isclose(a, cap, rtol=0, atol=1e-3)
    pf = consecutive(ok, alt.year.values, min_years)
    info.update(
        {
            "method": "alt",
            "definition": f"annual max ALT <= {threshold} m"
            + (f" in >= {min_years} consecutive years" if min_years > 1 else ""),
            "alt_cap_sentinel_m": cap if cap is not None else "none",
            "zero_alt_share": float(np.mean(a[np.isfinite(a)] == 0)) if np.isfinite(a).any() else 0.0,
            "model": run.model, "forcing": run.forcing, "simulation": run.simulation,
        }
    )
    info["notes"] = list(info.get("notes", [])) + notes
    say(f"  {run.tag}: ALT source: {info['alt_source']}")
    return PermafrostResult(_mask_da(pf, alt.year.values, alt, "permafrost"), info)


# --------------------------------------------------------------------------
# Extent
# --------------------------------------------------------------------------

# Ice sheets and ice caps (Greenland, Arctic ice caps) are RECCAP2 region 113.
# Some models simulate frozen ground under them (JULES, ORCHIDEE), others mask
# glaciers out (CLM, CLM_FATES, CoLM). Excluding the region for every model
# keeps the totals comparable.
EXCLUDE_ICE_CAPS = True
ICE_CAP_REGIONS = [113]


def ice_cap_mask(grid: xr.DataArray) -> np.ndarray:
    """True where more than half the cell is RECCAP2 ice cap (region 113)."""
    import masks

    frac = masks.build_permafrost_mask(grid, regions=ICE_CAP_REGIONS, cache=False)
    return np.asarray(frac.values) > 0.5


def domain_mask_with_note(grid: xr.DataArray, domain: str, exclude_ice_caps: bool | None = None):
    """(region mask, note on ice caps). domain: 'nh' (lat > 0), 'global' or 'reccap2'."""
    lat2d = np.broadcast_to(grid.lat.values[:, None], (grid.lat.size, grid.lon.size))
    if domain == "global":
        m = np.ones_like(lat2d, dtype=bool)
    elif domain == "nh":
        m = lat2d > 0.0
    elif domain == "reccap2":
        import masks

        frac = masks.build_permafrost_mask(grid, include_icecap=False, cache=False)
        m = np.asarray(frac.values) > 0.0
    else:
        raise ValueError(f"unknown domain {domain!r}")
    exclude = EXCLUDE_ICE_CAPS if exclude_ice_caps is None else exclude_ice_caps
    if not exclude:
        return m, "no (not requested)"
    try:
        ice = ice_cap_mask(grid)
    except FileNotFoundError as e:
        msg = f"no: RECCAP2 file missing, ice caps NOT excluded ({e})"
        warnings.warn(msg)
        return m, msg
    return m & ~ice, f"yes: RECCAP2 region 113, {int((m & ice).sum())} cells removed"


def domain_mask(grid: xr.DataArray, domain: str, exclude_ice_caps: bool | None = None) -> np.ndarray:
    """Region mask; ice caps removed unless EXCLUDE_ICE_CAPS / exclude_ice_caps is False."""
    return domain_mask_with_note(grid, domain, exclude_ice_caps)[0]


def extent_series(
    res: PermafrostResult,
    weights: wiemip_io.LandWeights | None = None,
    domain: str = "nh",
) -> np.ndarray:
    """Permafrost land area (m2) per year; records the weighting source in res.info."""
    m = res.mask
    if weights is None:
        weights = wiemip_io.land_weights(res.info["model"], res.info["forcing"], res.info["simulation"], m)
    region, ice_note = domain_mask_with_note(m, domain)
    w = weights.land_area_m2.values * region
    res.info.update(
        {
            "landfrac_source": weights.source,
            "landfrac_notes": list(weights.notes),
            "domain": domain,
            "ice_caps_excluded": ice_note,
            "extent_units": U.AREA_UNIT,
        }
    )
    return (m.values * w[None]).sum(axis=(1, 2))
