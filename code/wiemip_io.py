"""I/O helpers for WIEMIP climate-overshoot model output.

Data is retrieved through the `wiemip_registry` package rather than by globbing
and parsing raw filenames. The registry knows, for each model, how to build the
path to a variable on the WIEMIP bucket, so nothing here depends on filename
conventions any more.

Identifying a run
-----------------
A run is addressed by four things:

    model       registered model name, e.g. "CLASSIC", "CLM" (see `wr.models`)
    forcing     PRIME GCM pattern: "ukesm", "ipsl" or "gfdl"
    simulation  overshoot simulation: "l", "m", "hl", "hl_cf", "hist", "ctrl", ...
    variable    WIEMIP variable name, e.g. "cVeg", "tas"

Historical and control runs ("hist", "ctrl") use observed CRUJRA forcing rather
than a PRIME pattern, but the registry still takes a `forcing` argument for them,
so pass whichever pattern you are pairing them with.

Counterfactual runs are no longer a separate flag: HL-CF is simulation "hl_cf".
`simulation_name()` converts the old (scenario, counterfactual) pair if needed.
"""

# THIS SCRIPT HAS BEEN MIGRATED TO THE WIEMIP REGISTRY METHOD

from __future__ import annotations

from pathlib import Path

import numpy as np
import units as U
import wiemip_registry as wr
import xarray as xr
from wiemip_registry.core import WIEFile

from dataclasses import dataclass
from datetime import date

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "figures"

EARTH_RADIUS_M = 6.371e6

# The protocol specifies a noleap calendar, so February is always 28 days.
NOLEAP_MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

@dataclass(frozen=True)
class Run:
    """One model / forcing / simulation combination. Single source of truth."""
    model: str
    forcing: str
    simulation: str

    @property
    def tag(self) -> str:
        return f"{self.model}_{self.forcing}_{self.simulation}".lower()

    @property
    def scenario_label(self) -> str:
        return self.simulation.upper()

    @property
    def processed_dir(self) -> Path:
        d = PROCESSED_DIR / self.tag
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def figure_dir(self) -> Path:
        d = FIGURE_DIR / self.tag
        d.mkdir(parents=True, exist_ok=True)
        return d

    def figure_path(self, stem: str) -> Path:
        return self.figure_dir / f"{stem}_{date.today():%Y-%m-%d}.png"

@dataclass(frozen=True)
class RunSet:
    """Several models under one forcing and simulation, for comparison figures."""
    models: tuple[str, ...]
    forcing: str
    simulation: str

    @property
    def runs(self) -> list[Run]:
        return [Run(m, self.forcing, self.simulation) for m in self.models]

    @property
    def tag(self) -> str:
        return f"compare_{self.forcing}_{self.simulation}".lower()

    @property
    def scenario_label(self) -> str:
        return self.simulation.upper()

    @property
    def figure_dir(self) -> Path:
        d = FIGURE_DIR / self.tag
        d.mkdir(parents=True, exist_ok=True)
        return d

    def figure_path(self, stem: str) -> Path:
        return self.figure_dir / f"{stem}_{date.today():%Y-%m-%d}.png"
# Retrieval

def simulation_name(scenario: str, counterfactual: bool = False) -> str:
    """Map an old-style (scenario, counterfactual) pair to a registry simulation.

    ("hl", True) -> "hl_cf";  ("m", False) -> "m".
    """
    scenario = scenario.lower()
    return f"{scenario}_cf" if counterfactual else scenario


def retrieve(
    variable: str,
    model: str,
    forcing: str,
    simulation: str,
    factorial: str | None = None,
) -> WIEFile:
    """Resolve one overshoot variable to a `WIEFile` and check that it exists.

    Raises FileNotFoundError (with the resolved path) if the registry builds a
    path that is not actually on the bucket.
    """
    file = wr.retrieve_overshoot_variable(
        model=model,
        forcing=forcing,
        simulation=simulation,
        variable=variable,
        factorial=factorial,
    )
    if not file.exists():
        raise FileNotFoundError(
            f"{model}/{forcing}/{simulation}/{variable}: not found at {file.path}"
        )
    return file



# Standardisation

# --------------------------------------------------------------------------
# Grids without coordinates
# --------------------------------------------------------------------------
#
# Some models write y/x dimensions with no latitude/longitude values
# (DVM_DOS_TEM: y=123, x=720). For a regular lat/lon grid, give the centre of
# the first cell and the spacing here; apply_grid_override() then attaches
# lat/lon so everything downstream (area, land fraction, masks) works.
# Find the values with infer_grid.py rather than guessing them; a wrong entry
# puts the model's cells in the wrong place.
#
#   "MODEL": dict(ydim="y", xdim="x", lat0=<lat of y=0>, dlat=<+0.5 north / -0.5 south>,
#                 lon0=<lon of x=0>, dlon=0.5, source="how it was determined")
GRID_OVERRIDES: dict[str, dict] = {}


def apply_grid_override(model: str, obj):
    """Attach lat/lon to a y/x object for models listed in GRID_OVERRIDES."""
    g = GRID_OVERRIDES.get(str(model))
    if not g:
        return obj
    ydim, xdim = g.get("ydim", "y"), g.get("xdim", "x")
    if ydim not in obj.dims or xdim not in obj.dims:
        return obj
    ny, nx = obj.sizes[ydim], obj.sizes[xdim]
    lat = g["lat0"] + g["dlat"] * np.arange(ny)
    lon = g["lon0"] + g["dlon"] * np.arange(nx)
    if np.any(np.abs(lat) > 90):
        raise ValueError(f"{model}: GRID_OVERRIDES gives latitudes beyond +/-90 ({lat.min()}..{lat.max()})")
    obj = obj.rename({ydim: "lat", xdim: "lon"}).assign_coords(
        lat=("lat", lat, {"units": "degrees_north"}), lon=("lon", lon, {"units": "degrees_east"})
    )
    obj.attrs["grid_override"] = g.get("source", "GRID_OVERRIDES")
    return obj


def standardise(obj):
    """Put a WIEMIP Dataset or DataArray on the same conventions.

    lat ascending, lon in 0-360, and `time` as integer calendar years when the
    time axis is numeric. Some models store integer years; others store float
    mid-years (2024.5), which are floored.
    """
    renames = {}
    if "latitude" in obj.dims or "latitude" in obj.coords:
        renames["latitude"] = "lat"
    if "longitude" in obj.dims or "longitude" in obj.coords:
        renames["longitude"] = "lon"
    if renames:
        obj = obj.rename(renames)

    if "lat" in obj.coords and obj.lat.size > 1 and obj.lat[0] > obj.lat[-1]:
        obj = obj.sortby("lat")

    if "lon" in obj.coords:
        obj = obj.assign_coords(lon=(obj.lon % 360)).sortby("lon")

    if "time" in obj.coords and np.issubdtype(obj.time.dtype, np.floating):
        obj = obj.assign_coords(time=np.floor(obj.time.values).astype(int))

    return obj

def load(
    variable: str,
    model: str,
    forcing: str,
    simulation: str,
    factorial: str | None = None,
) -> xr.DataArray:
    """Read a variable (native units) from the registry with standardised coords."""
    file = retrieve(variable, model, forcing, simulation, factorial)
    da = _clean_attrs(standardise(apply_grid_override(model, file.read())))
    da.attrs.update(
        {
            "wiemip_model": str(model),
            "wiemip_forcing": str(forcing),
            "wiemip_simulation": str(simulation),
            "wiemip_variable": str(variable),
            "wiemip_path": str(file.path),
        }
    )

    # Attach auxiliary 2D variables (landfrac, area) as coordinates if present in the file
    if hasattr(file, "path") and Path(file.path).exists():
        try:
            with xr.open_dataset(file.path, decode_timedelta=False) as ds:
                for name in ("landfrac", "sftlf"):
                    if name in ds and "landfrac" not in da.coords:
                        lf = standardise(ds[name].load())     # raw values; see units.fraction
                        da = da.assign_coords(landfrac=(("lat", "lon"), lf.values, dict(lf.attrs)))
                        break
                if "area" in ds and "area" not in da.coords:
                    ar = standardise(ds["area"].load())       # raw values; see units.area_m2
                    da = da.assign_coords(area=(("lat", "lon"), ar.values, dict(ar.attrs)))
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception:
            pass

    return da


def global_total(
    variable: str,
    model: str,
    forcing: str,
    simulation: str,
    factorial: str | None = None,
):
    """Global total via the registry's own weighting (units as the registry returns them).

    This uses `WIEFile.latitudinal_sum()`, which applies the weighting the
    modelling group intended, so prefer it over hand-rolled area weighting.
    """
    return retrieve(variable, model, forcing, simulation, factorial).latitudinal_sum()


# --------------------------------------------------------------------------
# Grid helpers
# --------------------------------------------------------------------------

def get_cell_area(obj) -> xr.DataArray:
    """Grid-cell area in m^2.

    If the object carries its own `area` field it is used, converted to m^2
    (km^2 or m^2 detected by comparison with the spherical area). Otherwise falls back to the exact spherical formula from the lat/lon grid.
    For weighted aggregation of registry data, prefer `WIEFile.latitudinal_sum()`.
    """
    has_area = (
        "area" in obj.coords
        or "area" in getattr(obj, "data_vars", {})
        or "area" in getattr(obj, "variables", {})
    )
    if has_area:
        # Not every model ships km^2: scale by comparison with the spherical area.
        return U.area_m2(obj["area"], _spherical_area(obj))[0].rename("cell_area_m2")

    return _spherical_area(obj)


def _spherical_area(obj) -> xr.DataArray:
    """Exact spherical cell area (m^2) from a regular lat/lon grid."""
    lat = obj["lat"]
    lon = obj["lon"]
    dlat = float(np.abs(np.diff(lat.values)).mean())
    dlon = float(np.abs(np.diff(lon.values)).mean())

    # Exact spherical band area: R^2 * dlon * (sin(lat_north) - sin(lat_south)).
    north = np.deg2rad(np.clip(lat.values + dlat / 2.0, -90.0, 90.0))
    south = np.deg2rad(np.clip(lat.values - dlat / 2.0, -90.0, 90.0))
    band = EARTH_RADIUS_M**2 * np.deg2rad(dlon) * (np.sin(north) - np.sin(south))

    return xr.DataArray(
        np.repeat(band[:, None], lon.size, axis=1),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
        name="cell_area_m2",
    )


def get_landfrac(obj):
    """Land fraction per cell, or None when the object does not provide one."""
    for container in (getattr(obj, "variables", {}), getattr(obj, "coords", {})):
        for name in LANDFRAC_NAMES:
            if name in container:
                return U.fraction(obj[name], name)[0]

    # Fallback: the data file the object came from (e.g. ORCHIDEE's CONTFRAC).
    # Only the 2-D field is read, first time step.
    path = getattr(obj, "attrs", {}).get("wiemip_path")
    if path and Path(path).exists():
        try:
            with xr.open_dataset(path, decode_times=False) as ds:
                for name in LANDFRAC_NAMES:
                    if name in ds:
                        f = ds[name]
                        tdims = [d for d in f.dims if d in ("time", "time_counter", "t")]
                        if tdims:
                            f = f.isel({d: 0 for d in tdims})
                        out = standardise(f.load())
                        out.attrs = dict(ds[name].attrs)
                        out.attrs["found_in"] = f"{name} in {path}"
                        return U.fraction(out, name)[0].assign_attrs(found_in=f"{name} in {path}")
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception:
            pass

    return None


# --------------------------------------------------------------------------
# Land weights: cell area x land fraction, with provenance
# --------------------------------------------------------------------------
#
# Order of preference (first one that works wins):
#   1. adapter.area_weight_path   -- Tom's per-model override (CLM, ORCHIDEE).
#   2. registry variable "sftlf"  -- for several models this resolves to a
#                                    static file holding landfrac/landFrac/
#                                    land/sftlf (+ often `area`).
#   3. fields embedded in the data file itself (what `load()` attaches).
#   4. spherical area, land fraction 1 on cells that hold data.
# The chosen source is recorded in `LandWeights.source` so it can be written
# into output attributes and checked per model.

LANDFRAC_NAMES = ("landfrac", "landFrac", "sftlf", "CONTFRAC", "contfrac", "land")
AREA_NAMES = ("area", "Areas", "areacella", "cell_area")
LAND_AREA_NAMES = ("landArea",)


@dataclass
class LandWeights:
    """Cell area (m2) and land fraction (0-1) on a grid.

    The only unit steps here are the two the weighting needs (see units.py):
    percent land fraction -> 0-1 and km2 cell area -> m2. Each is listed in
    `notes` when it happens.
    """
    area_m2: xr.DataArray      # full cell area, m2
    landfrac: xr.DataArray     # 0..1
    source: str                # where the land fraction came from
    notes: tuple[str, ...] = ()

    @property
    def land_area_m2(self) -> xr.DataArray:
        out = (self.area_m2 * self.landfrac.fillna(0.0)).rename("land_area")
        out.attrs["units"] = U.AREA_UNIT
        return out


def _on_grid(field: xr.DataArray, grid: xr.DataArray) -> xr.DataArray | None:
    """Return `field` on grid's lat/lon (exact or nearest within half a cell)."""
    field = standardise(field)
    if "time" in field.dims:
        field = field.isel(time=0)
    field = field.squeeze(drop=True)
    if set(field.dims) != {"lat", "lon"}:
        return None
    if field.shape == (grid.lat.size, grid.lon.size) and np.allclose(
        field.lat.values, grid.lat.values
    ) and np.allclose(field.lon.values, grid.lon.values):
        return field.assign_coords(lat=grid.lat, lon=grid.lon).transpose("lat", "lon")
    dlat = float(np.abs(np.diff(grid.lat.values)).mean())
    try:
        out = field.reindex(
            lat=grid.lat, lon=grid.lon, method="nearest", tolerance=dlat / 2
        )
    except MemoryError:
        raise                       # never hide running out of memory
    except Exception:
        return None
    return out.transpose("lat", "lon")


def _weights_from_dataset(ds: xr.Dataset, grid: xr.DataArray, sph: xr.DataArray):
    """(area_m2 | None, landfrac | None, notes) from any dataset.

    `ds` can be a lazily opened file of any size (area_weight_path is often a
    full data file): only the 2-D area / land-fraction fields are read, one
    time step each.
    """
    area = landfrac = None
    notes: list[str] = []

    def on_grid(name):
        field = ds[name]
        tdims = [d for d in field.dims if d in ("time", "time_counter", "t")]
        if tdims:
            field = field.isel({d: 0 for d in tdims})   # static field: first step only
        f = _on_grid(field.load(), grid)                # reads this 2-D field only
        if f is not None:
            f.attrs = dict(ds[name].attrs)              # keep units for units.py
        return f

    for name in AREA_NAMES:
        if name in ds.variables:
            a = on_grid(name)
            if a is not None:
                try:
                    area, note = U.area_m2(a, sph, name)
                    notes += [note] if note else []
                except ValueError as e:
                    notes.append(str(e))        # e.g. 0.4x the cell area: use the spherical area instead
                break
    for name in LANDFRAC_NAMES:
        if name in ds.variables:
            lf = on_grid(name)
            if lf is not None:
                long_name = str(ds[name].attrs.get("long_name", "")).lower()
                if "lake" in long_name or "ice" in long_name:
                    notes.append(f"'{name}' long_name is '{long_name}' -- check it really is land fraction")
                landfrac, note = U.fraction(lf, name)
                notes += [note] if note else []
                break
    if landfrac is None:
        for name in LAND_AREA_NAMES:
            if name in ds.variables:
                la = on_grid(name)
                if la is not None:
                    la_m2, note = U.area_m2(la, sph, name)
                    notes += [note] if note else []
                    landfrac = (la_m2 / (area if area is not None else sph)).clip(0, 1)
                    notes.append(f"land fraction derived as {name}/area")
                    break
    return area, landfrac, notes


def _adapter_for(model: str):
    for m in wr.models:
        if str(m) == str(model):
            return m.adapter
    return None


def land_weights(
    model: str,
    forcing: str,
    simulation: str,
    grid: xr.DataArray,
) -> LandWeights:
    """Cell area and land fraction on `grid`'s lat/lon, best source first.

    `grid` is any standardised DataArray from this run with lat/lon coords
    (e.g. the soilT or alt field). Never raises for a missing land fraction:
    it falls back to landfrac = 1 where `grid` has data, and says so.
    """
    sph = _spherical_area(grid)
    notes: list[str] = []
    awp_area = None            # cell area from area_weight_path when it lacks a land fraction

    # 1. Tom's area_weight_path override
    adapter = _adapter_for(model)
    path = None
    if adapter is not None:
        try:
            path = adapter.area_weight_path
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception as e:  # property can fail to build a path
            notes.append(f"area_weight_path failed: {type(e).__name__}: {e}")
    if path is not None and Path(str(path)).exists():
        try:
            with xr.open_dataset(str(path), decode_times=False) as ds:
                area, lf, wnotes = _weights_from_dataset(ds, grid, sph)   # lazy: no full load
            notes += wnotes
            if lf is not None:
                return LandWeights(
                    area if area is not None else sph, lf,
                    f"area_weight_path: {path}", tuple(notes),
                )
            if area is not None:
                awp_area = area
                notes.append(f"area_weight_path {path}: cell area used; it has no land-fraction "
                             "field, so land fraction is taken from the next source")
            else:
                notes.append(f"area_weight_path {path} has no land-fraction field")
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception as e:
            notes.append(f"area_weight_path unreadable: {type(e).__name__}")

    # 2. registry 'sftlf' (static file, often also has `area`)
    try:
        f = retrieve("sftlf", model, forcing, simulation)
        try:
            with xr.open_dataset(str(f.path), decode_times=False) as ds:
                area, lf, wnotes = _weights_from_dataset(ds, grid, sph)   # lazy: no full load
        except MemoryError:
            raise                       # never hide running out of memory
        except Exception:
            obj = f.read()
            ds = obj.to_dataset(name="sftlf") if isinstance(obj, xr.DataArray) else obj
            area, lf, wnotes = _weights_from_dataset(ds, grid, sph)
        notes += wnotes
        if lf is not None:
            area = area if area is not None else (awp_area if awp_area is not None else sph)
            return LandWeights(area, lf, f"registry sftlf file: {f.path}"
                               + (" (area from area_weight_path)" if awp_area is not None else ""),
                               tuple(notes))
    except FileNotFoundError:
        pass
    except MemoryError:
        raise                       # never hide running out of memory
    except Exception as e:
        notes.append(f"sftlf lookup failed: {type(e).__name__}: {e}")

    # 3. fields embedded in the data file
    lf = get_landfrac(grid)
    if lf is not None:
        lf = _on_grid(lf, grid)
    if lf is not None:
        found = lf.attrs.get("found_in", "data file")
        if "area" in grid.coords:
            area, note = U.area_m2(grid["area"], sph, "embedded area")
            notes += [note] if note else []
        else:
            area = awp_area if awp_area is not None else sph
        return LandWeights(area, lf, f"embedded: {found}"
                           + (" (area from area_weight_path)" if awp_area is not None else ""),
                           tuple(notes))

    # 4. fallback
    first = grid.isel(time=0) if "time" in grid.dims else grid
    while first.ndim > 2:
        first = first.isel({d: 0 for d in first.dims if d not in ("lat", "lon")})
    lf = xr.where(first.notnull(), 1.0, 0.0).transpose("lat", "lon")
    notes.append("no land fraction found: assumed 1 on every cell with data")
    if awp_area is not None:
        return LandWeights(awp_area, lf, "fallback: area_weight_path area, landfrac=1", tuple(notes))
    return LandWeights(sph, lf, "fallback: spherical area, landfrac=1", tuple(notes))


# --------------------------------------------------------------------------
# Time handling
# --------------------------------------------------------------------------

def _time_years(da) -> np.ndarray:
    """Integer calendar year for each timestep, whatever the time encoding."""
    time = da["time"]
    if np.issubdtype(time.dtype, np.datetime64) or time.dtype == object:
        return time.dt.year.values.astype(int)
    return np.floor(np.asarray(time.values, dtype="f8")).astype(int)


def _time_months(da) -> np.ndarray:
    """Month number (1-12) for each timestep."""
    time = da["time"]
    if np.issubdtype(time.dtype, np.datetime64) or time.dtype == object:
        return time.dt.month.values.astype(int)
    # Numeric time with several steps per year: assume they run in month order.
    return (np.arange(time.size) % 12 + 1).astype(int)


def to_annual(da: xr.DataArray) -> xr.DataArray:
    """Reduce to one value per calendar year, weighting by noleap month length.

    Annual input is returned unchanged apart from an integer-year time axis.
    """
    years = _time_years(da)
    if len(np.unique(years)) == len(years):
        return da.assign_coords(time=years)

    months = _time_months(da)
    weights = xr.DataArray(
        NOLEAP_MONTH_DAYS[months - 1].astype("f8"),
        dims="time",
        coords={"time": da["time"]},
    )
    year_coord = xr.DataArray(
        years, dims="time", coords={"time": da["time"]}, name="year"
    )
    numerator = (da * weights).groupby(year_coord).sum("time")
    denominator = weights.groupby(year_coord).sum("time")
    annual = numerator / denominator
    return annual.rename({"year": "time"})

def reduce_in_blocks(da: xr.DataArray, func, block_size: int = 120) -> xr.Dataset:
    """Apply a reduction function block-by-block along the time dimension to conserve memory."""
    parts = []
    n_time = da.sizes.get("time", 0)
    for i in range(0, n_time, block_size):
        block = da.isel(time=slice(i, i + block_size))
        res = func(block)
        if hasattr(res, "compute"):
            res = res.compute()
        parts.append(res)
    return xr.concat(parts, dim="time")


# --------------------------------------------------------------------------
# Series loading
# --------------------------------------------------------------------------

def load_series(
    variable: str,
    model: str,
    forcing: str,
    simulation: str,
    factorial: str | None = None,
    reducer=None,
) -> xr.DataArray:
    """Return an annual series for one variable of one run.

    The registry resolves the run to its data, so there is no chunk stitching
    here. `reducer(da) -> DataArray` is applied before annual averaging; pass
    one for gridded monthly fields such as `tas` to collapse space first.
    (Previously the reducer received `(da, ds)`; the dataset is no longer
    available, and `get_cell_area(da)` works on the DataArray directly.)

    The result is still checked for duplicated and missing years, since a
    silent gap or overlap would corrupt any downstream trend.
    """
    da = load(variable, model, forcing, simulation, factorial)
    # Sanitise metadata before any subsequent xarray operations.
    da = _clean_attrs(da)
    
    if reducer is not None:
        da = _clean_attrs(reducer(da))
    
    annual = to_annual(da)
    annual = _clean_attrs(annual)
    
    # Sort only after cleaning metadata.
    series = annual.sortby("time")
    series = _clean_attrs(series)
    if hasattr(series.data, "compute"):
        series = series.compute()

    years = series["time"].values
    duplicates = len(years) - len(np.unique(years))
    if duplicates:
        raise ValueError(f"{variable}: {duplicates} duplicated years")
    gaps = np.setdiff1d(np.arange(years.min(), years.max() + 1), years)
    if gaps.size:
        raise ValueError(f"{variable}: missing years {gaps[:10]}")

    return series

# HELPER FUNCTIONS TO POINT ERRORS

def first_step(da: xr.DataArray) -> xr.DataArray:
    """Return the first time slice (or the array itself if no time axis)."""
    return da.isel(time=0) if "time" in da.dims else da

def land_fraction(obj, *args, **kwargs):
    """Alias for get_landfrac."""
    return get_landfrac(obj)

def _plain(v):
    """Convert metadata into safely copyable Python values."""

    if v is None or isinstance(v, (str, int, float, bool)):
        return v

    if isinstance(v, np.generic):
        return v.item()

    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return [_plain(x) for x in v.tolist()]
        return v.copy()

    if isinstance(v, dict):
        return {str(k): _plain(val) for k, val in v.items()}

    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]

    return str(v)


def _clean_attrs(obj):
    """Make every attribute on a DataArray and its coordinates deep-copyable."""
    obj = obj.copy(deep=False)
    obj.attrs = {k: _plain(v) for k, v in obj.attrs.items()}
    for name in list(obj.coords):
        var = obj.coords[name].variable
        var.attrs = {k: _plain(v) for k, v in var.attrs.items()}
    return obj