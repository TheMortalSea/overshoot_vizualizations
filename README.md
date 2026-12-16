# WIEMIP permafrost and carbon analysis

Tools for mapping permafrost year by year in WIEMIP climate-overshoot model
runs, and for totalling the soil and vegetation carbon inside it. Everything
reads model output through the `wiemip_registry` package, runs from one
notebook on the JupyterHub, and writes CSV files whose column headers carry
their units.

## What it can do

- **Map permafrost every year** for each model run, using either of two definitions:
  - **Soil temperature:** soil at about 3 m stays at or below 0 °C all year, for at least two years in a row.
  - **Active layer thickness (ALT):** the deepest summer thaw is 3 m or less.
- **Report permafrost area** per year for each run.
- **Total the carbon inside the permafrost area:** soil carbon above and below 1 m, total soil, vegetation, and soil plus vegetation.
- **Break down vegetation carbon** into leaf, wood, root and other pools, with an optional per-plant-type (PFT) breakdown.
- **Weight by land fraction** using Tom's `area_weight_path` files where a model has one, with fallbacks for the others.
- **Summarise what each model provides:** which variables, soil depths and runs exist, and which definitions each model supports.
- **Check the land weighting** model by model, flagging anything that needs a manual look.

## Getting started

### On the JupyterHub

[Launch on the jupyterhub](https://wiemip-hub.org/hub/user-redirect/git-pull?repo=https%3A%2F%2Fgithub.com%2FTheMortalSea%2Fovershoot_vizualizations&branch=main&urlpath=lab%2Ftree%2Fovershoot_vizualizations%2Fnotebooks%2Frun_pipeline.ipynb)

After cloning:

1. Open `notebooks/permafrost_extent.ipynb`.
2. Run the setup cell. It should print the repo's `code/` folder, its `data/processed/` folder and the list of registered models.
3. Edit the **Config** cell (models, forcings, simulations, thresholds).
4. Run the cells in order.

### Requirements

The hub environment provides `wiemip_registry`, which is not part of this
repo. The code also uses `numpy`, `pandas`, `xarray`, `netCDF4`, `cftime`,
`matplotlib` and `openpyxl`.

## Repository layout

```
├── README.md
├── .gitignore
├── code/                         all Python modules (flat)
│   ├── units.py                  every unit decision in the code (see "Units")
│   ├── wiemip_io.py              registry access, grid helpers, land weights
│   ├── permafrost_defs.py        the two permafrost definitions, depth handling
│   ├── calc_permafrost_extent.py yearly permafrost maps and area per run
│   ├── calc_carbon_series.py     soil and vegetation carbon inside the permafrost area
│   ├── calc_veg_carbon.py        vegetation carbon by pool and by PFT
│   ├── check_land_weights.py     per-model check of land-fraction sources
│   ├── summarise_availability.py variable and depth overview workbook
│   ├── audit_area_weights.py     Tom's audit of area_weight_path per model
│   └── masks.py                  RECCAP2 permafrost outline
├── notebooks/
│   └── permafrost_extent.ipynb   runs everything, one cell per step
├── data/
│   ├── reference/                the model variable list used for the overview
│   └── processed/                outputs (not committed)
└── figures/                      plots (not committed)
```

The code finds the repo root as the folder above `code/`, so outputs always
land in this repo's `data/processed/`, wherever it is cloned.

## How a run is identified

Every calculation works on one **run**: a model, a forcing pattern and a simulation.

```python
from wiemip_io import Run
run = Run("CLM", "ukesm", "hl")     # model, forcing ("ukesm", "ipsl", "gfdl"), simulation
```

Outputs for that run go to `data/processed/clm_ukesm_hl/`.

## The notebook, cell by cell

| Cell | What it does |
|---|---|
| 0. Setup | Finds `code/`, imports the modules, reloads them when edited |
| 1. Config | Models, forcings, simulations, depth and ALT settings, region |
| 2. Availability overview | Rebuilds `WIEMIP_availability.xlsx` from the variable list |
| 3. Land-fraction check | Which land-fraction source each model uses, and its total land area |
| 4. Definition 1, one run | Soil-temperature permafrost for `TEST_RUN`, with a map and area series |
| 4b. Depth sensitivity | Compares the depth options on one run |
| 5. Definition 2, one run | ALT permafrost for `TEST_RUN`, compared with cell 4 |
| 6. Batch | Both definitions for every configured run, cached to `data/processed/` |
| 6b. Carbon | Soil and vegetation carbon inside the permafrost area, for every run |
| 6c. Vegetation carbon | Vegetation pools and per-PFT carbon, for every run |
| 7. Compare | Permafrost area over time per model, one panel per definition |
| 8. Provenance | What each run actually used: depth, ALT source, land fraction, warnings |

Cells 4, 4b and 5 are quick checks on one run; run them before the batch.
Re-running the batch skips runs that are already cached unless
`RECOMPUTE = True`.

## Permafrost definitions

### Definition 1: soil temperature (`soilt3m`)

A cell is permafrost in a year if soil temperature at about 3 m is at or below
0 °C in every month, and that year is part of a run of at least two frozen
years. A single frozen year on its own doesn't count.

Few models have a soil layer at exactly 3 m, so the depth is chosen with `mode`:

| `mode` | Uses |
|---|---|
| `interp` (recommended) | Linear interpolation between the layers above and below 3 m, so every model is compared at the same depth |
| `nearest` | The closest layer between 2 and 4 m |
| `shallower` / `deeper` | The closest layer above / below 3 m |
| `bracket` | Both layers around 3 m must be frozen; the strictest option |

`max_gap` (default 2 m) limits how far apart the two layers can be for
`interp` and `bracket`. `fallback` decides what happens where that isn't
possible: use another mode, or `None` to leave the cell out. Per-model
exceptions go in `permafrost_defs.DEPTH_OVERRIDES`. Cell 4b runs every mode on
one run, so the spread can be reported as the uncertainty from the depth
choice.

### Definition 2: active layer thickness (`alt`)

A cell is permafrost in a year if the year's maximum ALT is 3 m or less.

- Models that provide ALT use the hub's `alt` variable directly.
- Models without it get ALT calculated from the soil-temperature profile:
  the depth where the warmest month crosses 0 °C.
- Models mark "no permafrost" in different ways, such as CLM writing 42 m.
  The code detects these placeholder values and counts those cells as
  non-permafrost. If the placeholder is 3 m or less, so that it can't be told
  apart from real permafrost, the code warns.

### Older methods

`reccap2` (the fixed RECCAP2 outline) and `soilt` (soil at 9.8 m below 0 °C
all year) still work. They produce a 2024 map only, so carbon calculations on
them always use a fixed area.

## Carbon inside the permafrost area

Both carbon scripts use the yearly permafrost maps, so run the extent step
first with the same method. The `mask_mode` setting decides which area each
year is summed over:

- **`dynamic`:** each year's own permafrost area. The total falls as permafrost thaws.
- **`fixed`:** the area of `base_year` (default 2024), every year. This shows
  carbon change within the original permafrost region, so carbon in thawed
  cells stays in the total.

**Soil and total carbon** (`calc_carbon_series.py`):
- Columns: `cSoilAbove1m`, `cSoilBelow1m`, `cSoilTotal`, `cVeg` and `cSoilVeg`.
- `cSoilTotal` comes from `cSoil`, falling back to above plus below 1 m.
- Columns a model doesn't provide are left out.

**Vegetation carbon** (`calc_veg_carbon.py`):
- Columns: `cVeg`, the pools (`cLeaf`, `cWood`, `cRoot`, `cOther`),
  `pools_sum` and `cVeg_minus_pools`.
- `cVeg_minus_pools` is about 0 when the pools add up to `cVeg`.
- With `pft=True` it also writes carbon per PFT. Models store per-PFT carbon
  in one of two ways (per m² of the PFT's own area, or per m² of grid cell).
  The script checks both against `cVeg` and uses the one that matches.
- Variables stored in flux units (for example kg C m⁻² s⁻¹) are skipped,
  because they aren't stocks.

## Land fraction

Area is always land area: cell area × the fraction of the cell that is land.
`wiemip_io.land_weights()` takes the land fraction from the first source that works:

1. The model's `area_weight_path` file (Tom's per-model override), if it
   exists and contains a land-fraction field.
2. The model's `sftlf` file on the hub.
3. Land fraction stored inside the data file.
4. If none of those exist, the full cell area wherever there is data, with a warning.

Each run records which source it used. `check_land_weights.py` lists, per
model, Tom's path, the `sftlf` file, the fields found in each and the source
actually used, and flags anything worth a manual look:

```python
import check_land_weights as clw
clw.main(forcing="ukesm", simulation="hl")
```

## Units

**Outputs stay in the units of the model files.** Nothing is rescaled to
Pg C, million km² or Kelvin. Every CSV column header carries its unit, so any
conversion can be done on the CSV afterwards:

```
year,permafrost_extent [m2],cSoilTotal [kg C],cVeg [kg C],cSoilVeg [kg C]
```

- **Area** is in m².
- **Carbon** is the file's density summed over land area in m², so
  "kg C m-2" becomes "kg C", and "g C m-2" stays "g C".
- **Different units are never summed.** Values in different units are never
  added together, and a column whose parts have different units is skipped,
  with the reason recorded.

Every unit decision is in **`code/units.py`**. Only two steps change a value,
both because the area weighting needs them, and each is recorded in the run's
notes when it happens:

1. A fraction in percent (land fraction, PFT cover) is divided by 100.
2. A cell area in km² is multiplied by 10⁶, because carbon densities are per m².

Thresholds are put into the data's units instead of converting the data: for
example, 0 °C is 273.15 for soil temperature in K and 0 for soil temperature
in °C.

## Outputs

All outputs are written to `data/processed/<model>_<forcing>_<simulation>/`.

| File | Contents |
|---|---|
| `permafrost_mask_<method>.nc` | Yearly permafrost map (0/1) and the land area used [m²] |
| `permafrost_extent_<method>.csv` | `year`, `extent [m2]` |
| `permafrost_<method>_info.json` | Depth or ALT source, land-fraction source, region, warnings |
| `carbon_series_<method>_<mode>.csv` | `year`, permafrost extent, soil and vegetation carbon |
| `veg_carbon_<method>_<mode>.csv` | `year`, permafrost extent, `cVeg`, pools and checks |
| `veg_carbon_pft_<method>_<mode>.csv` | `year`, `pft`, vegetation carbon per PFT |
| `*_info.json` (alongside each CSV) | Variables used, units, how composite columns were built, notes |

`<method>` is `soilt3m` or `alt`, and `<mode>` is `dynamic` or `fixed2024`.

The notebook also writes combined files to `data/processed/`:
- `permafrost_extent_all.csv`
- `carbon_series_all.csv`
- `veg_carbon_all.csv`

If models store a variable in different units, it appears in these files as
separate columns, for example `cVeg [kg C]` and `cVeg [kg]`.

Cached results can be read back in Python:

```python
import calc_permafrost_extent as cpe, calc_carbon_series as ccs
years, extent_m2 = cpe.require_cached(run, "soilt3m")
data, units = ccs.require_cached(run, "soilt3m", "dynamic", with_units=True)
```

## Running from a terminal

Run these from the repo root:

```bash
python -u code/calc_permafrost_extent.py --model CLM --forcing ukesm --simulation hl --method soilt3m
python -u code/calc_carbon_series.py     --model CLM --forcing ukesm --simulation hl --method soilt3m --mask-mode dynamic
python -u code/calc_veg_carbon.py        --model CLM --forcing ukesm --simulation hl --method soilt3m --pft
python code/check_land_weights.py        --forcing ukesm --simulation hl
python code/summarise_availability.py    data/reference/wiemip_variable_dump.txt
```

Add `--recompute` to rebuild cached outputs.

## Model coverage

Status from the variable list of December 2026; see `WIEMIP_availability.xlsx` for full detail.

| Status | Soil temperature (~3 m) | ALT ≤ 3 m |
|---|---|---|
| Ready | CLM, CLM_FATES, CoLM, JULES, ORCHIDEE_MICT_CALIPSO, BEPS | CLM, CLM_FATES, BEPS (hub ALT); CoLM, JULES, ORCHIDEE (calculated) |
| Ready with a caveat | | LPJ_EOSIM (ALT appears capped at 2 m) |
| Needs layer depths | JSBACH, CARDAMOM_JPL, LPJ_EOSIM | JSBACH |
| Needs grid coordinates | DVM_DOS_TEM | DVM_DOS_TEM |
| Soil column too shallow | LPX_Bern (1.75 m), TEM (2.0 m) | |
| No suitable data | BiomeE, DLEM, EDv3, CLASSIC, ELM, LPJmL6 | |

## Adding or fixing a model

- **Layer depths missing:** once the modelling group confirms them, add the
  layer depths in metres to `permafrost_defs.KNOWN_LAYER_DEPTHS`.
- **Depth settings for one model:** add an entry to
  `permafrost_defs.DEPTH_OVERRIDES`, for example `{"TEM": dict(mode="nearest")}`.
- **Land fraction looks wrong:** run `check_land_weights.py` and read the
  `flags` and `notes` columns.

## Known limitations

- **Tested on synthetic data only so far.** The code has been tested on
  synthetic data with a stand-in for the registry. Check results on the hub
  before relying on them.
- **Land fraction is not computed through Tom's weighting function.** It reads
  the `area_weight_path` file directly rather than calling Tom's
  `_compute_weights` or `latitudinal_sum`. Totals have not yet been compared
  with Tom's.
- **Northern Hemisphere by default.** Permafrost area is summed over the
  Northern Hemisphere by default (`DOMAIN = "nh"`). Some models may give soil
  temperatures under the Greenland ice sheet. `DOMAIN = "reccap2"` excludes
  ice caps.
- **Taliks are ignored in calculated ALT.** ALT calculated from soil
  temperature uses the first frozen layer, so thawed zones below it are not
  counted.