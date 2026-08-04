# Bird Species Distribution Model — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible pipeline that predicts American Robin presence across the
continental US from seasonal climate + land-cover features, quantifies citizen-science
sampling bias via a naive-vs-target-group-background comparison, and serves the result
through a Streamlit app with a working season toggle — plus the four written deliverables
the capstone brief requires.

**Architecture:** A linear data pipeline (GBIF → environmental rasters → feature table →
models → prediction grid → app) implemented as one script per stage, each runnable
independently and consuming the previous stage's saved output (CSV/GeoTIFF/joblib) rather
than being called as a library — so a stage can be re-run without repeating earlier,
slower stages.

**Tech Stack:** Python 3.11+, pandas, numpy, scikit-learn, rasterio, geopandas, shapely,
pygbif, pystac-client + planetary-computer + rioxarray (NLCD), streamlit, plotly, joblib,
pytest.

## Global Constraints

- 3-day timeline — every task should produce a runnable, verifiable artifact; no step
  should block on unbounded tuning or exploration.
- Single species (American Robin, *Turdus migratorius*) for this pass. Species must be a
  config parameter everywhere (never hardcoded as "robin" in logic) — see `config.py`.
- 4 fixed meteorological seasons only (winter/spring/summer/fall) — no month-level
  granularity.
- No hyperparameter tuning, no spatial cross-validation, no SHAP.
- Automated tests are limited to pure-logic modules (`season_utils.py`,
  `landcover_utils.py`, `generate_background.py`, the seasonal-composite arithmetic in
  `build_features.py`) — the GBIF/raster/model/app stages are verified by running them and
  checking the output, not by a mocked test suite.
- Spec: `docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md` — read it
  first; this plan implements it exactly, with two minor implementation-level refinements
  noted inline where they arose from things the spec left unspecified (prediction grid
  resolution; target-group background no longer explicitly excludes the focal species —
  both explained in Task 7 and Task 4 respectively).

---

## Before Task 1: prerequisite the agent cannot complete on your behalf

**You (not the implementer) must create a free GBIF.org account before Task 4 can run.**
Account creation with a password is something the agent must never do on a user's behalf.
Steps:
1. Go to https://www.gbif.org/user/profile and register (free, instant — no approval
   wait, unlike eBird).
2. Set three environment variables in your shell profile (`~/.zshrc` or equivalent):
   ```bash
   export GBIF_USER="your_username"
   export GBIF_PWD="your_password"
   export GBIF_EMAIL="your_email@example.com"
   ```
3. Restart your shell or `source ~/.zshrc` so Task 4 can read them.

This can happen in parallel with Task 1-3 (neither needs GBIF access), but must be done
before Task 4.

---

### Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `config.py`
- Create: `data/.gitkeep`, `models/.gitkeep`, `outputs/.gitkeep`

**Interfaces:**
- Produces: `config.py` constants used by every later task — `SPECIES`,
  `DEFAULT_SPECIES`, `COUNTRY`, `START_YEAR`, `END_YEAR`, `MAX_COORD_UNCERTAINTY_M`,
  `MAX_PRESENCE_POINTS`, `BACKGROUND_CAP`, `SEASON_MONTHS`, `SEASONS`,
  `WORLDCLIM_RESOLUTION`, `NLCD_YEAR`, `LANDCOVER_BUFFER_M`, `FEATURE_COLS`,
  `CONUS_BOUNDS`, `PREDICTION_GRID_RESOLUTION_DEG`, `RAW_DIR`, `PROCESSED_DIR`,
  `MODELS_DIR`, `OUTPUTS_DIR`.

- [ ] **Step 1: Create the virtual environment and requirements file**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

```
# requirements.txt
pandas
numpy
scikit-learn
geopandas
rasterio
shapely
pygbif
requests
pystac-client
planetary-computer
rioxarray
streamlit
plotly
joblib
tabulate
pytest
```

Run: `pip install -r requirements.txt`
Expected: installs cleanly (rasterio/geopandas occasionally need GDAL present — on macOS,
`brew install gdal` first if `pip install rasterio` fails to build).

- [ ] **Step 2: Write `.gitignore`**

```
.venv/
__pycache__/
*.pyc
data/raw/
data/processed/
models/*.joblib
*.zip
.DS_Store
```

- [ ] **Step 3: Write `config.py`**

```python
"""Shared configuration for the bird species distribution pipeline."""

SPECIES = {
    "american_robin": {
        "scientific_name": "Turdus migratorius",
        "common_name": "American Robin",
    },
}
DEFAULT_SPECIES = "american_robin"

COUNTRY = "US"
START_YEAR = 2015
END_YEAR = 2025
MAX_COORD_UNCERTAINTY_M = 1000
MAX_PRESENCE_POINTS = 30000
BACKGROUND_CAP = 20000

SEASON_MONTHS = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "fall": [9, 10, 11],
}
SEASONS = list(SEASON_MONTHS.keys())

WORLDCLIM_RESOLUTION = "2.5m"
NLCD_YEAR = 2023
LANDCOVER_BUFFER_M = 1000

FEATURE_COLS = [
    "seasonal_tmin", "seasonal_tmax", "seasonal_precip",
    "bio4_temp_seasonality", "bio15_precip_seasonality",
    "pct_forest", "pct_wetland", "pct_urban",
    "pct_agriculture", "pct_grassland_shrub", "pct_water",
]

CONUS_BOUNDS = {"lon_min": -125.0, "lon_max": -66.0, "lat_min": 24.0, "lat_max": 50.0}
PREDICTION_GRID_RESOLUTION_DEG = 0.25

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
```

- [ ] **Step 4: Create data/model/output directories and commit scaffolding**

```bash
mkdir -p data/raw data/processed models outputs tests
touch data/.gitkeep models/.gitkeep outputs/.gitkeep
git add requirements.txt .gitignore config.py data/.gitkeep models/.gitkeep outputs/.gitkeep
git commit -m "chore: project scaffolding and shared config"
```

---

### Task 2: Season utility (TDD)

**Files:**
- Create: `season_utils.py`
- Test: `tests/test_season_utils.py`

**Interfaces:**
- Consumes: `config.SEASON_MONTHS`
- Produces: `month_to_season(month: int) -> str`, `date_to_season(date) -> str` — used by
  `build_features.py` (Task 7) and `train_model.py` indirectly via feature tables.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_season_utils.py
import datetime
import pytest

from season_utils import month_to_season, date_to_season


def test_month_to_season_winter():
    assert month_to_season(12) == "winter"
    assert month_to_season(1) == "winter"
    assert month_to_season(2) == "winter"


def test_month_to_season_spring():
    assert month_to_season(3) == "spring"
    assert month_to_season(4) == "spring"
    assert month_to_season(5) == "spring"


def test_month_to_season_summer():
    assert month_to_season(6) == "summer"
    assert month_to_season(7) == "summer"
    assert month_to_season(8) == "summer"


def test_month_to_season_fall():
    assert month_to_season(9) == "fall"
    assert month_to_season(10) == "fall"
    assert month_to_season(11) == "fall"


def test_month_to_season_invalid_raises():
    with pytest.raises(ValueError):
        month_to_season(13)
    with pytest.raises(ValueError):
        month_to_season(0)


def test_date_to_season_from_iso_string():
    assert date_to_season("2023-01-15") == "winter"
    assert date_to_season("2023-07-04") == "summer"


def test_date_to_season_from_date_object():
    assert date_to_season(datetime.date(2023, 4, 10)) == "spring"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_season_utils.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'season_utils'`

- [ ] **Step 3: Write the implementation**

```python
# season_utils.py
"""Pure date/month -> season logic."""
import datetime

from config import SEASON_MONTHS

MONTH_TO_SEASON = {
    month: season
    for season, months in SEASON_MONTHS.items()
    for month in months
}


def month_to_season(month: int) -> str:
    if month not in MONTH_TO_SEASON:
        raise ValueError(f"Invalid month: {month}")
    return MONTH_TO_SEASON[month]


def date_to_season(date) -> str:
    if isinstance(date, str):
        date = datetime.date.fromisoformat(date[:10])
    return month_to_season(date.month)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_season_utils.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add season_utils.py tests/test_season_utils.py
git commit -m "feat: date-to-season mapping utility"
```

---

### Task 3: Land-cover classification utility (TDD)

**Files:**
- Create: `landcover_utils.py`
- Test: `tests/test_landcover_utils.py`

**Interfaces:**
- Produces: `collapse_landcover_class(nlcd_code: int) -> str`,
  `compute_group_percentages(codes) -> dict` (keys `pct_forest`, `pct_wetland`,
  `pct_urban`, `pct_agriculture`, `pct_grassland_shrub`, `pct_water`) — used by
  `build_features.py` (Task 7).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_landcover_utils.py
import math

from landcover_utils import collapse_landcover_class, compute_group_percentages


def test_collapse_forest_classes():
    assert collapse_landcover_class(41) == "forest"
    assert collapse_landcover_class(42) == "forest"
    assert collapse_landcover_class(43) == "forest"


def test_collapse_urban_classes():
    assert collapse_landcover_class(21) == "urban"
    assert collapse_landcover_class(24) == "urban"


def test_collapse_wetland_and_water():
    assert collapse_landcover_class(90) == "wetland"
    assert collapse_landcover_class(95) == "wetland"
    assert collapse_landcover_class(11) == "water"


def test_collapse_unknown_class_is_other():
    assert collapse_landcover_class(999) == "other"
    assert collapse_landcover_class(31) == "other"


def test_compute_group_percentages_all_forest():
    result = compute_group_percentages([41, 41, 42, 43])
    assert result["pct_forest"] == 1.0
    assert result["pct_water"] == 0.0


def test_compute_group_percentages_mixed():
    result = compute_group_percentages([41, 41, 11, 11])
    assert result["pct_forest"] == 0.5
    assert result["pct_water"] == 0.5
    assert result["pct_urban"] == 0.0


def test_compute_group_percentages_empty():
    result = compute_group_percentages([])
    assert math.isnan(result["pct_forest"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_landcover_utils.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'landcover_utils'`

- [ ] **Step 3: Write the implementation**

```python
# landcover_utils.py
"""Pure NLCD class-code -> collapsed group logic.

NLCD codes per the Anderson Level II legend (CONUS subset):
11/12 water, 21-24 developed/urban, 31 barren, 41-43 forest, 52 shrub/scrub,
71 grassland, 81-82 agriculture, 90/95 wetlands.
"""

_GROUP_KEYS = ["forest", "wetland", "urban", "agriculture", "grassland_shrub", "water"]

NLCD_CLASS_GROUPS = {
    11: "water", 12: "water",
    21: "urban", 22: "urban", 23: "urban", 24: "urban",
    41: "forest", 42: "forest", 43: "forest",
    52: "grassland_shrub",
    71: "grassland_shrub",
    81: "agriculture", 82: "agriculture",
    90: "wetland", 95: "wetland",
}


def collapse_landcover_class(nlcd_code: int) -> str:
    return NLCD_CLASS_GROUPS.get(int(nlcd_code), "other")


def compute_group_percentages(codes) -> dict:
    groups = [collapse_landcover_class(c) for c in codes]
    n = len(groups)
    if n == 0:
        return {f"pct_{g}": float("nan") for g in _GROUP_KEYS}
    return {f"pct_{g}": groups.count(g) / n for g in _GROUP_KEYS}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_landcover_utils.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add landcover_utils.py tests/test_landcover_utils.py
git commit -m "feat: NLCD land-cover class collapsing utility"
```

---

### Task 4: GBIF occurrence + target-group background download

**Files:**
- Create: `fetch_gbif.py`

**Interfaces:**
- Consumes: `config.SPECIES`, `config.DEFAULT_SPECIES`, `config.COUNTRY`,
  `config.START_YEAR`, `config.END_YEAR`, `config.MAX_COORD_UNCERTAINTY_M`,
  `config.RAW_DIR`; env vars `GBIF_USER`, `GBIF_PWD`, `GBIF_EMAIL`.
- Produces: `data/raw/gbif_presence.csv` and `data/raw/gbif_background_targetgroup.csv`,
  each with columns `lat, lon, date` — this three-column schema is the contract every
  later task relies on for occurrence-shaped data.

**Note on a spec refinement:** the spec says the target-group background excludes the
focal species. In practice, GBIF's `occ.download()` predicate list doesn't cleanly express
a NOT-equals filter, and the target-group-background literature (Phillips et al. 2009)
doesn't require excluding the focal species anyway — a single species is a small fraction
of all Aves records, so it doesn't meaningfully bias the effort surface. This plan
downloads all Aves observations without excluding Robin. Worth one sentence in the failure
analysis (Task 13).

- [ ] **Step 1: Write `fetch_gbif.py`**

```python
# fetch_gbif.py
"""GBIF occurrence + target-group background download."""
import os
import time
import zipfile

import pandas as pd
from pygbif import species as gbif_species
from pygbif import occurrences as occ

from config import COUNTRY, START_YEAR, END_YEAR, MAX_COORD_UNCERTAINTY_M


def resolve_taxon_key(scientific_name: str) -> int:
    result = gbif_species.name_backbone(name=scientific_name, rank="species")
    if result.get("matchType") == "NONE":
        raise ValueError(f"Could not resolve taxon: {scientific_name}")
    return result["usageKey"]


def submit_download(predicates: list, user: str, pwd: str, email: str) -> str:
    download_key = occ.download(predicates, user=user, pwd=pwd, email=email)
    if isinstance(download_key, (list, tuple)):
        download_key = download_key[0]
    return download_key


def wait_for_download(download_key: str, poll_seconds: int = 30, timeout_seconds: int = 3600) -> None:
    waited = 0
    while waited < timeout_seconds:
        meta = occ.download_meta(download_key)
        status = meta["status"]
        if status == "SUCCEEDED":
            return
        if status in ("KILLED", "FAILED", "CANCELLED"):
            raise RuntimeError(f"GBIF download {download_key} ended with status {status}")
        time.sleep(poll_seconds)
        waited += poll_seconds
    raise TimeoutError(f"GBIF download {download_key} did not finish within {timeout_seconds}s")


def fetch_and_extract(download_key: str, out_csv_path: str) -> str:
    zip_dir = os.path.dirname(out_csv_path) or "."
    os.makedirs(zip_dir, exist_ok=True)
    result = occ.download_get(download_key, path=zip_dir)
    with zipfile.ZipFile(result["path"]) as zf:
        with zf.open("occurrence.txt") as src:
            df = pd.read_csv(
                src, sep="\t", low_memory=False,
                usecols=["decimalLatitude", "decimalLongitude", "eventDate", "coordinateUncertaintyInMeters"],
            )
    df = df.rename(columns={"decimalLatitude": "lat", "decimalLongitude": "lon", "eventDate": "date"})
    df = df.dropna(subset=["lat", "lon", "date"])
    df = df[
        df["coordinateUncertaintyInMeters"].isna()
        | (df["coordinateUncertaintyInMeters"] <= MAX_COORD_UNCERTAINTY_M)
    ]
    df = df[["lat", "lon", "date"]].reset_index(drop=True)
    df.to_csv(out_csv_path, index=False)
    return out_csv_path


def _base_predicates(taxon_key: int) -> list:
    return [
        f"taxonKey = {taxon_key}",
        f"country = {COUNTRY}",
        "hasCoordinate = TRUE",
        "occurrenceStatus = PRESENT",
        f"year >= {START_YEAR}",
        f"year <= {END_YEAR}",
        "basisOfRecord = HUMAN_OBSERVATION",
    ]


def fetch_presence(scientific_name: str, user: str, pwd: str, email: str, out_csv_path: str) -> str:
    taxon_key = resolve_taxon_key(scientific_name)
    key = submit_download(_base_predicates(taxon_key), user, pwd, email)
    print(f"GBIF presence download submitted: {key}")
    wait_for_download(key)
    return fetch_and_extract(key, out_csv_path)


def fetch_target_group_background(user: str, pwd: str, email: str, out_csv_path: str) -> str:
    aves_key = resolve_taxon_key("Aves")
    key = submit_download(_base_predicates(aves_key), user, pwd, email)
    print(f"GBIF target-group background download submitted: {key}")
    wait_for_download(key)
    return fetch_and_extract(key, out_csv_path)


if __name__ == "__main__":
    from config import SPECIES, DEFAULT_SPECIES, RAW_DIR

    gbif_user = os.environ["GBIF_USER"]
    gbif_pwd = os.environ["GBIF_PWD"]
    gbif_email = os.environ["GBIF_EMAIL"]
    sci_name = SPECIES[DEFAULT_SPECIES]["scientific_name"]

    presence_path = fetch_presence(sci_name, gbif_user, gbif_pwd, gbif_email, f"{RAW_DIR}/gbif_presence.csv")
    print(f"Presence saved to {presence_path}")

    bg_path = fetch_target_group_background(gbif_user, gbif_pwd, gbif_email, f"{RAW_DIR}/gbif_background_targetgroup.csv")
    print(f"Target-group background saved to {bg_path}")
```

- [ ] **Step 2: Smoke-test taxon resolution before running the full download**

Run:
```bash
python -c "from fetch_gbif import resolve_taxon_key; print(resolve_taxon_key('Turdus migratorius'))"
```
Expected: prints an integer taxon key (no exception). This confirms GBIF credentials and
network access work before committing to the much slower full download below.

- [ ] **Step 3: Run the full download**

Run: `python fetch_gbif.py`
Expected: two "download submitted" lines with GBIF download keys, then (this step is
I/O-bound and can take anywhere from a few minutes to significantly longer depending on
GBIF's queue — this is the one step in the whole plan that doesn't fit the "fast
iteration" mold, so kick it off and work on Task 5/6 in the meantime rather than waiting
idle) two "saved to" lines. Verify:
```bash
python -c "import pandas as pd; df = pd.read_csv('data/raw/gbif_presence.csv'); print(df.shape); print(df.head())"
```
Expected: a few thousand to a few hundred thousand rows, columns `lat, lon, date`, no
nulls.

- [ ] **Step 4: Commit**

```bash
git add fetch_gbif.py
git commit -m "feat: GBIF presence and target-group background download"
```

---

### Task 5: WorldClim + NLCD environmental data download

**Files:**
- Create: `fetch_environmental.py`

**Interfaces:**
- Consumes: `config.WORLDCLIM_RESOLUTION`, `config.RAW_DIR`, `config.NLCD_YEAR`,
  `config.CONUS_BOUNDS`
- Produces: 12 monthly GeoTIFFs per variable (tmin/tmax/prec) under
  `data/raw/worldclim/monthly/`, `data/raw/worldclim/bio/wc2.1_2.5m_bio_4.tif` and
  `..._bio_15.tif`, and `data/raw/nlcd/nlcd_conus_<year>.tif` — these exact paths are what
  `build_features.py` (Task 7) reads.

- [ ] **Step 1: Write the WorldClim download functions**

```python
# fetch_environmental.py
"""WorldClim monthly/bioclim + NLCD (via Microsoft Planetary Computer) download."""
import os
import zipfile

import requests

from config import WORLDCLIM_RESOLUTION, CONUS_BOUNDS

WORLDCLIM_BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"


def _download_zip(url: str, zip_path: str) -> None:
    if os.path.exists(zip_path):
        return
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(zip_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)


def download_worldclim_variable(variable: str, out_dir: str) -> list:
    url = f"{WORLDCLIM_BASE_URL}/wc2.1_{WORLDCLIM_RESOLUTION}_{variable}.zip"
    zip_path = os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_{variable}.zip")
    _download_zip(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    paths = [
        os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_{variable}_{m:02d}.tif")
        for m in range(1, 13)
    ]
    for p in paths:
        assert os.path.exists(p), f"Expected monthly file missing: {p}"
    return paths


def download_worldclim_bioclim(out_dir: str) -> dict:
    url = f"{WORLDCLIM_BASE_URL}/wc2.1_{WORLDCLIM_RESOLUTION}_bio.zip"
    zip_path = os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_bio.zip")
    _download_zip(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return {
        "bio4": os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_bio_4.tif"),
        "bio15": os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_bio_15.tif"),
    }
```

- [ ] **Step 2: Run and verify the WorldClim download**

Run:
```bash
python -c "
from fetch_environmental import download_worldclim_variable, download_worldclim_bioclim
from config import RAW_DIR
for var in ['tmin', 'tmax', 'prec']:
    paths = download_worldclim_variable(var, f'{RAW_DIR}/worldclim/monthly')
    print(var, len(paths), 'files')
bio = download_worldclim_bioclim(f'{RAW_DIR}/worldclim/bio')
print(bio)
"
```
Expected: `tmin 12 files`, `tmax 12 files`, `prec 12 files`, then a dict with `bio4`/`bio15`
paths that exist on disk. Each variable's zip is ~10-50MB at 2.5 arc-minute resolution —
this step is bandwidth-bound, expect a few minutes total.

- [ ] **Step 3: Verify the exact Planetary Computer collection ID for NLCD before writing the download function**

Planetary Computer's exact STAC collection id for NLCD needs a live check rather than
trusting it from memory, since a wrong id fails loudly and wastes a debugging cycle. Run:

```bash
python -c "
import pystac_client
catalog = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1')
matches = [c.id for c in catalog.get_collections() if 'nlcd' in c.id.lower() or 'land-cover' in c.id.lower()]
print(matches)
"
```
Expected: a list containing the NLCD collection id (expected to be `nlcd`; if the list is
empty, broaden the filter to `'land' in c.id.lower()` and inspect titles via
`catalog.get_collection(id).title` to find the right one). Use whatever id this prints in
Step 4 below.

- [ ] **Step 4: Write the NLCD download function**

```python
def download_nlcd_conus(year: int, out_path: str, collection_id: str = "nlcd") -> str:
    """Fetch the NLCD CONUS land-cover raster for `year` via the Microsoft Planetary
    Computer STAC API, clipped to the CONUS bounding box, saved as a local GeoTIFF.
    """
    import pystac_client
    import planetary_computer
    import rioxarray

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(collections=[collection_id], datetime=str(year))
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No {collection_id} items found for year {year}. Re-run the collection-id "
            "check in Task 5 Step 3 and confirm the id and that `year` matches an "
            "available NLCD epoch."
        )
    item = items[0]
    asset_key = "data" if "data" in item.assets else list(item.assets.keys())[0]
    da = rioxarray.open_rasterio(item.assets[asset_key].href)
    clipped = da.rio.clip_box(
        minx=CONUS_BOUNDS["lon_min"], miny=CONUS_BOUNDS["lat_min"],
        maxx=CONUS_BOUNDS["lon_max"], maxy=CONUS_BOUNDS["lat_max"],
        crs="EPSG:4326",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    clipped.rio.to_raster(out_path)
    return out_path


if __name__ == "__main__":
    from config import RAW_DIR, NLCD_YEAR

    for var in ["tmin", "tmax", "prec"]:
        paths = download_worldclim_variable(var, f"{RAW_DIR}/worldclim/monthly")
        print(f"{var}: {len(paths)} monthly files")
    bio_paths = download_worldclim_bioclim(f"{RAW_DIR}/worldclim/bio")
    print(f"BIO4: {bio_paths['bio4']}, BIO15: {bio_paths['bio15']}")
    nlcd_path = download_nlcd_conus(NLCD_YEAR, f"{RAW_DIR}/nlcd/nlcd_conus_{NLCD_YEAR}.tif")
    print(f"NLCD saved to {nlcd_path}")
```

- [ ] **Step 5: Run the full script and verify the NLCD raster**

Run: `python fetch_environmental.py`
Expected: prints for all three WorldClim variables, then `NLCD saved to
data/raw/nlcd/nlcd_conus_2023.tif`. Verify:
```bash
python -c "
import rasterio
with rasterio.open('data/raw/nlcd/nlcd_conus_2023.tif') as src:
    print(src.crs, src.width, src.height, src.read(1).max())
"
```
Expected: a valid CRS, nonzero width/height, and a max pixel value in the range of NLCD
class codes (roughly 11-95).

- [ ] **Step 6: Commit**

```bash
git add fetch_environmental.py
git commit -m "feat: WorldClim monthly/bioclim and NLCD download"
```

---

### Task 6: Naive random background generation (TDD for the pure logic)

**Files:**
- Create: `generate_background.py`
- Test: `tests/test_background.py`

**Interfaces:**
- Consumes: `config.CONUS_BOUNDS`, `config.SEASONS`, `config.BACKGROUND_CAP`,
  `config.RAW_DIR`
- Produces: `generate_random_points(n_points, bounds, random_seed=42) -> pd.DataFrame`
  (columns `lon, lat`), `replicate_across_seasons(points_df, seasons=None) -> pd.DataFrame`
  (adds a `season` column, replicating each row once per season) — and, when run as a
  script, `data/raw/background_naive.csv` with columns `lon, lat, season`, which
  `build_features.py` (Task 7) reads directly (no `date` column, since these are synthetic
  points, not real observations).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_background.py
import pandas as pd

from generate_background import generate_random_points, replicate_across_seasons


def test_generate_random_points_within_bounds():
    bounds = {"lon_min": -10, "lon_max": 10, "lat_min": -5, "lat_max": 5}
    df = generate_random_points(100, bounds, random_seed=1)
    assert len(df) == 100
    assert df["lon"].between(-10, 10).all()
    assert df["lat"].between(-5, 5).all()


def test_generate_random_points_reproducible():
    bounds = {"lon_min": -10, "lon_max": 10, "lat_min": -5, "lat_max": 5}
    df1 = generate_random_points(50, bounds, random_seed=7)
    df2 = generate_random_points(50, bounds, random_seed=7)
    assert (df1["lon"].values == df2["lon"].values).all()


def test_replicate_across_seasons():
    points = pd.DataFrame({"lon": [1.0, 2.0], "lat": [3.0, 4.0]})
    result = replicate_across_seasons(points, seasons=["winter", "summer"])
    assert len(result) == 4
    assert set(result["season"].unique()) == {"winter", "summer"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_background.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'generate_background'`

- [ ] **Step 3: Write the implementation**

```python
# generate_background.py
"""Naive random background point generation."""
import numpy as np
import pandas as pd

from config import SEASONS


def generate_random_points(n_points: int, bounds: dict, random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    lons = rng.uniform(bounds["lon_min"], bounds["lon_max"], n_points)
    lats = rng.uniform(bounds["lat_min"], bounds["lat_max"], n_points)
    return pd.DataFrame({"lon": lons, "lat": lats})


def replicate_across_seasons(points_df: pd.DataFrame, seasons: list = None) -> pd.DataFrame:
    seasons = seasons or SEASONS
    return pd.concat(
        [points_df.assign(season=season) for season in seasons],
        ignore_index=True,
    )


if __name__ == "__main__":
    from config import BACKGROUND_CAP, CONUS_BOUNDS, RAW_DIR

    points = generate_random_points(BACKGROUND_CAP, CONUS_BOUNDS)
    replicated = replicate_across_seasons(points)
    replicated.to_csv(f"{RAW_DIR}/background_naive.csv", index=False)
    print(f"Generated {len(points)} points x {len(SEASONS)} seasons = {len(replicated)} rows")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_background.py -v`
Expected: 3 passed

- [ ] **Step 5: Run the script and commit**

Run: `python generate_background.py`
Expected: `Generated 20000 points x 4 seasons = 80000 rows`, and
`data/raw/background_naive.csv` exists.

```bash
git add generate_background.py tests/test_background.py
git commit -m "feat: naive random background point generation"
```

---

### Task 7: Feature engineering pipeline

**Files:**
- Create: `build_features.py`
- Test: `tests/test_build_features.py`

**Interfaces:**
- Consumes: `season_utils.date_to_season`, `landcover_utils.collapse_landcover_class`,
  `config.SEASON_MONTHS`, `config.SEASONS`, `config.LANDCOVER_BUFFER_M`,
  `config.FEATURE_COLS`, `config.MAX_PRESENCE_POINTS`, the raw files from Tasks 4-6.
- Produces: `build_seasonal_composites(monthly_paths, out_dir) -> dict[(var, season), path]`,
  `sample_points(raster_path, lons, lats) -> np.ndarray`,
  `compute_landcover_pct(nlcd_path, lons, lats, buffer_m) -> pd.DataFrame`,
  `attach_features(df, seasonal_raster_paths, bio_raster_paths, nlcd_path) -> pd.DataFrame`
  (the DRY core reused by Task 9/10's prediction grid), and
  `build_training_feature_table(occurrence_csv, ...) -> pd.DataFrame`. Also produces, on
  disk: `data/processed/seasonal_composites/{tmin,tmax,prec}_{season}.tif` (12 files),
  `data/processed/feature_table_presence.csv`,
  `data/processed/feature_table_background_naive.csv`,
  `data/processed/feature_table_background_targetgroup.csv` — each with all of
  `FEATURE_COLS` plus `label` (1=presence, 0=background), consumed by `train_model.py`
  (Task 8).

**Note on a spec refinement:** the spec says the prediction grid uses "the same 2.5
arc-minute resolution as the climate rasters." At that resolution, a CONUS grid is ~870K
points, and land-cover buffer computation is a per-point windowed raster read — too slow
for a 3-day laptop build. This plan uses a coarser 0.25° grid (~25K points, set in
`config.PREDICTION_GRID_RESOLUTION_DEG`) for the *rendered* prediction grid only; the
underlying climate/bioclim rasters themselves stay at native 2.5 arc-minute resolution for
feature extraction accuracy. Worth a sentence in the failure analysis.

- [ ] **Step 1: Write the seasonal composite and sampling functions**

```python
# build_features.py
"""Feature engineering: seasonal climate composites, land-cover buffers, feature joins."""
import os

import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from shapely.geometry import Point
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask

from config import SEASON_MONTHS, SEASONS, LANDCOVER_BUFFER_M, FEATURE_COLS
from season_utils import date_to_season
from landcover_utils import collapse_landcover_class

_LANDCOVER_KEYS = ["forest", "wetland", "urban", "agriculture", "grassland_shrub", "water"]


def build_seasonal_composites(monthly_paths: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    out_paths = {}
    for var, paths in monthly_paths.items():
        with rasterio.open(paths[0]) as ref:
            profile = ref.profile.copy()
        profile.update(dtype="float32", count=1)
        for season, months in SEASON_MONTHS.items():
            arrays = []
            for m in months:
                with rasterio.open(paths[m - 1]) as src:
                    arrays.append(src.read(1).astype("float32"))
            composite = np.mean(arrays, axis=0)
            out_path = os.path.join(out_dir, f"{var}_{season}.tif")
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(composite, 1)
            out_paths[(var, season)] = out_path
    return out_paths


def sample_points(raster_path: str, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        values = np.array([v[0] for v in src.sample(zip(lons, lats))], dtype="float64")
    if nodata is not None:
        values[values == nodata] = np.nan
    return values
```

- [ ] **Step 2: Write a synthetic-raster test for the composite arithmetic**

```python
# tests/test_build_features.py
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from build_features import build_seasonal_composites


def _write_tiny_raster(path, value):
    transform = from_origin(-100.0, 40.0, 1.0, 1.0)
    data = np.full((2, 2), value, dtype="float32")
    with rasterio.open(
        path, "w", driver="GTiff", height=2, width=2, count=1,
        dtype="float32", crs="EPSG:4326", transform=transform, nodata=-9999,
    ) as dst:
        dst.write(data, 1)


def test_seasonal_composite_averages_correct_months(tmp_path):
    monthly_dir = tmp_path / "monthly"
    monthly_dir.mkdir()
    paths = []
    for month in range(1, 13):
        p = monthly_dir / f"tmin_{month:02d}.tif"
        _write_tiny_raster(str(p), value=float(month))
        paths.append(str(p))

    out_dir = tmp_path / "composites"
    out_paths = build_seasonal_composites({"tmin": paths}, str(out_dir))

    with rasterio.open(out_paths[("tmin", "winter")]) as src:
        assert src.read(1)[0, 0] == pytest.approx((12 + 1 + 2) / 3)

    with rasterio.open(out_paths[("tmin", "summer")]) as src:
        assert src.read(1)[0, 0] == pytest.approx((6 + 7 + 8) / 3)
```

- [ ] **Step 3: Run the test to verify it passes**

Run: `pytest tests/test_build_features.py -v`
Expected: 1 passed. (This is the one function worth a dedicated arithmetic test — the rest
of this task is verified by running it end-to-end in Step 6, per the spec's scope cut on
automated tests for I/O-heavy code.)

- [ ] **Step 4: Write the land-cover buffer and feature-attachment functions**

```python
def compute_landcover_pct(nlcd_path: str, lons: np.ndarray, lats: np.ndarray, buffer_m: float = LANDCOVER_BUFFER_M) -> pd.DataFrame:
    results = []
    with rasterio.open(nlcd_path) as src:
        nodata = src.nodata
        points_wgs84 = gpd.GeoSeries([Point(lon, lat) for lon, lat in zip(lons, lats)], crs="EPSG:4326")
        points_proj = points_wgs84.to_crs(src.crs)
        for pt in points_proj:
            buffer_geom = pt.buffer(buffer_m)
            window = from_bounds(*buffer_geom.bounds, transform=src.transform).round_offsets().round_lengths()
            if window.width <= 0 or window.height <= 0:
                results.append({f"pct_{g}": np.nan for g in _LANDCOVER_KEYS})
                continue
            data = src.read(1, window=window)
            win_transform = src.window_transform(window)
            mask = geometry_mask([buffer_geom], out_shape=data.shape, transform=win_transform, invert=True)
            values = data[mask]
            if nodata is not None:
                values = values[values != nodata]
            if len(values) == 0:
                results.append({f"pct_{g}": np.nan for g in _LANDCOVER_KEYS})
                continue
            groups = np.array([collapse_landcover_class(v) for v in values])
            results.append({f"pct_{g}": float(np.mean(groups == g)) for g in _LANDCOVER_KEYS})
    return pd.DataFrame(results)


def attach_features(df: pd.DataFrame, seasonal_raster_paths: dict, bio_raster_paths: dict, nlcd_path: str) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    var_map = {"tmin": "tmin", "tmax": "tmax", "precip": "prec"}
    for out_var in var_map:
        df[f"seasonal_{out_var}"] = np.nan
    for season in SEASONS:
        mask = (df["season"] == season).values
        if not mask.any():
            continue
        for out_var, raster_var in var_map.items():
            path = seasonal_raster_paths[(raster_var, season)]
            df.loc[mask, f"seasonal_{out_var}"] = sample_points(
                path, df.loc[mask, "lon"].values, df.loc[mask, "lat"].values
            )
    df["bio4_temp_seasonality"] = sample_points(bio_raster_paths["bio4"], df["lon"].values, df["lat"].values)
    df["bio15_precip_seasonality"] = sample_points(bio_raster_paths["bio15"], df["lon"].values, df["lat"].values)
    landcover_df = compute_landcover_pct(nlcd_path, df["lon"].values, df["lat"].values)
    return pd.concat([df, landcover_df], axis=1)


def build_training_feature_table(occurrence_csv: str, seasonal_raster_paths: dict, bio_raster_paths: dict, nlcd_path: str) -> pd.DataFrame:
    df = pd.read_csv(occurrence_csv)
    if "season" not in df.columns:
        df["season"] = df["date"].apply(date_to_season)
    df = attach_features(df, seasonal_raster_paths, bio_raster_paths, nlcd_path)
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    print(f"Dropped {before - len(df)} of {before} rows with missing features (ocean/no-data)")
    return df
```

- [ ] **Step 5: Write the pipeline entry point**

```python
if __name__ == "__main__":
    from config import RAW_DIR, PROCESSED_DIR, MAX_PRESENCE_POINTS, BACKGROUND_CAP, WORLDCLIM_RESOLUTION

    monthly_paths = {
        var: sorted(f"{RAW_DIR}/worldclim/monthly/wc2.1_{WORLDCLIM_RESOLUTION}_{var}_{m:02d}.tif" for m in range(1, 13))
        for var in ["tmin", "tmax", "prec"]
    }
    seasonal_paths = build_seasonal_composites(monthly_paths, f"{PROCESSED_DIR}/seasonal_composites")
    bio_paths = {
        "bio4": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_4.tif",
        "bio15": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_15.tif",
    }
    nlcd_path = f"{RAW_DIR}/nlcd/nlcd_conus_2023.tif"

    presence_df = pd.read_csv(f"{RAW_DIR}/gbif_presence.csv")
    if len(presence_df) > MAX_PRESENCE_POINTS:
        presence_df = presence_df.sample(n=MAX_PRESENCE_POINTS, random_state=42).reset_index(drop=True)
        presence_df.to_csv(f"{RAW_DIR}/gbif_presence.csv", index=False)
        print(f"Subsampled presence to {MAX_PRESENCE_POINTS} rows for laptop-scale feature engineering")

    presence_features = build_training_feature_table(f"{RAW_DIR}/gbif_presence.csv", seasonal_paths, bio_paths, nlcd_path)
    presence_features["label"] = 1
    presence_features.to_csv(f"{PROCESSED_DIR}/feature_table_presence.csv", index=False)

    naive_bg = pd.read_csv(f"{RAW_DIR}/background_naive.csv")
    naive_bg_features = attach_features(naive_bg, seasonal_paths, bio_paths, nlcd_path)
    naive_bg_features = naive_bg_features.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    naive_bg_features["label"] = 0
    naive_bg_features.to_csv(f"{PROCESSED_DIR}/feature_table_background_naive.csv", index=False)

    targetgroup_bg = pd.read_csv(f"{RAW_DIR}/gbif_background_targetgroup.csv")
    if len(targetgroup_bg) > BACKGROUND_CAP:
        targetgroup_bg = targetgroup_bg.sample(n=BACKGROUND_CAP, random_state=42).reset_index(drop=True)
        targetgroup_bg.to_csv(f"{RAW_DIR}/gbif_background_targetgroup.csv", index=False)
        print(f"Subsampled target-group background to {BACKGROUND_CAP} rows")

    targetgroup_bg_features = build_training_feature_table(f"{RAW_DIR}/gbif_background_targetgroup.csv", seasonal_paths, bio_paths, nlcd_path)
    targetgroup_bg_features["label"] = 0
    targetgroup_bg_features.to_csv(f"{PROCESSED_DIR}/feature_table_background_targetgroup.csv", index=False)

    print("Feature tables written to", PROCESSED_DIR)
```

- [ ] **Step 6: Run the full pipeline and verify output**

Run: `python build_features.py`
Expected: three "Dropped N of M rows" lines (some drop is expected — points falling in
ocean/outside raster coverage — but it should be a small fraction, not most of the data;
investigate if drop rate exceeds ~10%), then `Feature tables written to data/processed`.
Verify:
```bash
python -c "
import pandas as pd
from config import FEATURE_COLS
for name in ['presence', 'background_naive', 'background_targetgroup']:
    df = pd.read_csv(f'data/processed/feature_table_{name}.csv')
    assert df[FEATURE_COLS].isna().sum().sum() == 0, f'{name} has NaN features'
    assert set(df['season'].unique()) <= {'winter','spring','summer','fall'}
    print(name, df.shape)
"
```
Expected: three `(rows, cols)` shapes printed, no assertion errors.

- [ ] **Step 7: Commit**

```bash
git add build_features.py tests/test_build_features.py
git commit -m "feat: seasonal composite, land-cover buffer, and feature-table pipeline"
```

---

### Task 8: Model training — Random Forest (A/B) + LogReg/MLP comparison

**Files:**
- Create: `train_model.py`

**Interfaces:**
- Consumes: `config.FEATURE_COLS`, `config.PROCESSED_DIR`, `config.MODELS_DIR`, the three
  feature tables from Task 7.
- Produces: `prepare_xy(presence_df, background_df) -> (X, y)`,
  `train_and_evaluate(X, y, model, scale=False, random_state=42) -> dict` (keys `model`,
  `scaler`, `roc_auc`, `pr_auc`), and on disk: `models/model_a_rf_naive.joblib`,
  `models/model_b_rf_targetgroup.joblib`, `models/logreg_targetgroup.joblib`,
  `models/mlp_targetgroup.joblib` (each a dict with keys `model`, `scaler`,
  `feature_cols`), and `models/model_comparison.csv` — consumed by `build_prediction_grid.py`
  (Task 9) and `bias_analysis.py` (Task 10).

- [ ] **Step 1: Write `train_model.py`**

```python
# train_model.py
"""Train Random Forest (Models A & B), Logistic Regression, and MLP; evaluate and save."""
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from config import FEATURE_COLS


def prepare_xy(presence_df: pd.DataFrame, background_df: pd.DataFrame):
    combined = pd.concat([presence_df, background_df], ignore_index=True)
    return combined[FEATURE_COLS], combined["label"]


def train_and_evaluate(X, y, model, scale: bool = False, random_state: int = 42) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": model,
        "scaler": scaler,
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }


def save_bundle(result: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"model": result["model"], "scaler": result["scaler"], "feature_cols": FEATURE_COLS}, path)


if __name__ == "__main__":
    from config import PROCESSED_DIR, MODELS_DIR

    presence = pd.read_csv(f"{PROCESSED_DIR}/feature_table_presence.csv")
    naive_bg = pd.read_csv(f"{PROCESSED_DIR}/feature_table_background_naive.csv")
    targetgroup_bg = pd.read_csv(f"{PROCESSED_DIR}/feature_table_background_targetgroup.csv")

    summary = {}

    X, y = prepare_xy(presence, naive_bg)
    result_a = train_and_evaluate(X, y, RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
    save_bundle(result_a, f"{MODELS_DIR}/model_a_rf_naive.joblib")
    summary["Model A (RF, naive background)"] = (result_a["roc_auc"], result_a["pr_auc"])

    X, y = prepare_xy(presence, targetgroup_bg)

    result_b = train_and_evaluate(X, y, RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
    save_bundle(result_b, f"{MODELS_DIR}/model_b_rf_targetgroup.joblib")
    summary["Model B (RF, target-group background)"] = (result_b["roc_auc"], result_b["pr_auc"])

    result_lr = train_and_evaluate(X, y, LogisticRegression(max_iter=1000, random_state=42), scale=True)
    save_bundle(result_lr, f"{MODELS_DIR}/logreg_targetgroup.joblib")
    summary["Logistic Regression (target-group background)"] = (result_lr["roc_auc"], result_lr["pr_auc"])

    result_mlp = train_and_evaluate(
        X, y, MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42, early_stopping=True),
        scale=True,
    )
    save_bundle(result_mlp, f"{MODELS_DIR}/mlp_targetgroup.joblib")
    summary["MLP (target-group background)"] = (result_mlp["roc_auc"], result_mlp["pr_auc"])

    print(f"{'Model':<45}{'ROC-AUC':>10}{'PR-AUC':>10}")
    for name, (roc, pr) in summary.items():
        print(f"{name:<45}{roc:>10.3f}{pr:>10.3f}")

    pd.DataFrame(
        [(name, roc, pr) for name, (roc, pr) in summary.items()],
        columns=["model", "roc_auc", "pr_auc"],
    ).to_csv(f"{MODELS_DIR}/model_comparison.csv", index=False)
```

- [ ] **Step 2: Run and verify**

Run: `python train_model.py`
Expected: a 4-row comparison table printed with ROC-AUC and PR-AUC in `[0, 1]` for each
model, and `models/model_comparison.csv` written. If Random Forest's ROC-AUC isn't
noticeably higher than Logistic Regression's, that's fine and worth keeping in the
write-up — but if RF's AUC is *below* Logistic Regression's, double check
`train_and_evaluate` is using the correct `X`/`y` for each call before moving on.

- [ ] **Step 3: Commit**

```bash
git add train_model.py
git commit -m "feat: train Random Forest models A/B plus LogReg/MLP comparison"
```

---

### Task 9: Prediction grid

**Files:**
- Create: `build_prediction_grid.py`

**Interfaces:**
- Consumes: `config.CONUS_BOUNDS`, `config.PREDICTION_GRID_RESOLUTION_DEG`,
  `config.SEASONS`, `config.FEATURE_COLS`, `build_features.attach_features`, model bundles
  from Task 8.
- Produces: `build_conus_grid(resolution_deg=...) -> pd.DataFrame` (`lon, lat`),
  `predict_for_season(model_bundle, grid_df, season, seasonal_raster_paths,
  bio_raster_paths, nlcd_path) -> pd.DataFrame`,
  `predict_all_seasons(model_bundle, grid_df, ...) -> pd.DataFrame` (these three are
  reused by `bias_analysis.py` in Task 10), and on disk:
  `data/processed/prediction_grid.csv` (columns `lon, lat, season,
  predicted_suitability`) — read directly by `app.py` (Task 11).

- [ ] **Step 1: Write `build_prediction_grid.py`**

```python
# build_prediction_grid.py
"""Regular CONUS grid + per-season predictions from a trained model bundle."""
import numpy as np
import pandas as pd
import joblib

from config import CONUS_BOUNDS, PREDICTION_GRID_RESOLUTION_DEG, SEASONS, FEATURE_COLS
from build_features import attach_features


def build_conus_grid(resolution_deg: float = PREDICTION_GRID_RESOLUTION_DEG) -> pd.DataFrame:
    lons = np.arange(CONUS_BOUNDS["lon_min"], CONUS_BOUNDS["lon_max"], resolution_deg)
    lats = np.arange(CONUS_BOUNDS["lat_min"], CONUS_BOUNDS["lat_max"], resolution_deg)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    return pd.DataFrame({"lon": lon_grid.ravel(), "lat": lat_grid.ravel()})


def predict_for_season(model_bundle: dict, grid_df: pd.DataFrame, season: str, seasonal_raster_paths: dict, bio_raster_paths: dict, nlcd_path: str) -> pd.DataFrame:
    df = grid_df.copy()
    df["season"] = season
    df = attach_features(df, seasonal_raster_paths, bio_raster_paths, nlcd_path)
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    X = df[model_bundle["feature_cols"]]
    if model_bundle["scaler"] is not None:
        X = model_bundle["scaler"].transform(X)
    df["predicted_suitability"] = model_bundle["model"].predict_proba(X)[:, 1]
    return df[["lon", "lat", "season", "predicted_suitability"]]


def predict_all_seasons(model_bundle: dict, grid_df: pd.DataFrame, seasonal_raster_paths: dict, bio_raster_paths: dict, nlcd_path: str) -> pd.DataFrame:
    return pd.concat(
        [predict_for_season(model_bundle, grid_df, season, seasonal_raster_paths, bio_raster_paths, nlcd_path) for season in SEASONS],
        ignore_index=True,
    )


def _default_raster_paths():
    from config import RAW_DIR, PROCESSED_DIR, WORLDCLIM_RESOLUTION
    seasonal_paths = {
        (var, season): f"{PROCESSED_DIR}/seasonal_composites/{var}_{season}.tif"
        for var in ["tmin", "tmax", "prec"]
        for season in SEASONS
    }
    bio_paths = {
        "bio4": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_4.tif",
        "bio15": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_15.tif",
    }
    nlcd_path = f"{RAW_DIR}/nlcd/nlcd_conus_2023.tif"
    return seasonal_paths, bio_paths, nlcd_path


if __name__ == "__main__":
    from config import PROCESSED_DIR, MODELS_DIR

    seasonal_paths, bio_paths, nlcd_path = _default_raster_paths()
    model_bundle = joblib.load(f"{MODELS_DIR}/model_b_rf_targetgroup.joblib")
    grid = build_conus_grid()
    predictions = predict_all_seasons(model_bundle, grid, seasonal_paths, bio_paths, nlcd_path)
    predictions.to_csv(f"{PROCESSED_DIR}/prediction_grid.csv", index=False)
    print(f"Prediction grid: {len(predictions)} rows across {len(SEASONS)} seasons")
```

- [ ] **Step 2: Run and verify**

Run: `python build_prediction_grid.py`
Expected: `Prediction grid: N rows across 4 seasons`, roughly 60-100K rows total (grid
points × 4 seasons, minus ocean drops). Verify:
```bash
python -c "
import pandas as pd
df = pd.read_csv('data/processed/prediction_grid.csv')
assert df['predicted_suitability'].between(0, 1).all()
assert set(df['season'].unique()) == {'winter','spring','summer','fall'}
print(df.groupby('season')['predicted_suitability'].mean())
"
```
Expected: no assertion errors, four season means printed (they don't need to look any
particular way, just be present and in `[0, 1]`).

- [ ] **Step 3: Commit**

```bash
git add build_prediction_grid.py
git commit -m "feat: CONUS prediction grid with per-season suitability"
```

---

### Task 10: Bias analysis (Model A vs. Model B)

**Files:**
- Create: `bias_analysis.py`

**Interfaces:**
- Consumes: `build_prediction_grid.build_conus_grid`,
  `build_prediction_grid.predict_all_seasons`, `build_prediction_grid._default_raster_paths`,
  model bundles from Task 8.
- Produces: `compare_feature_importance(bundle_a, bundle_b, feature_cols) -> pd.DataFrame`,
  `compare_prediction_surfaces(pred_a, pred_b) -> dict` (keys `correlation`,
  `mean_abs_diff`, `n_points`), and on disk: `outputs/feature_importance_comparison.csv`
  (read by `app.py` in Task 11) and `outputs/bias_comparison_summary.md` — this is the
  centerpiece evidence for the failure analysis deliverable (Task 13).

- [ ] **Step 1: Write `bias_analysis.py`**

```python
# bias_analysis.py
"""Compare Model A (naive background) vs Model B (target-group background)."""
import os

import joblib
import pandas as pd

from config import FEATURE_COLS, MODELS_DIR, OUTPUTS_DIR
from build_prediction_grid import build_conus_grid, predict_all_seasons, _default_raster_paths


def compare_feature_importance(bundle_a: dict, bundle_b: dict, feature_cols: list) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": feature_cols,
        "importance_model_a_naive": bundle_a["model"].feature_importances_,
        "importance_model_b_targetgroup": bundle_b["model"].feature_importances_,
    }).sort_values("importance_model_b_targetgroup", ascending=False)


def compare_prediction_surfaces(pred_a: pd.DataFrame, pred_b: pd.DataFrame) -> dict:
    merged = pred_a.merge(pred_b, on=["lon", "lat", "season"], suffixes=("_a", "_b"))
    correlation = merged["predicted_suitability_a"].corr(merged["predicted_suitability_b"])
    mean_abs_diff = (merged["predicted_suitability_a"] - merged["predicted_suitability_b"]).abs().mean()
    return {"correlation": correlation, "mean_abs_diff": mean_abs_diff, "n_points": len(merged)}


if __name__ == "__main__":
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    bundle_a = joblib.load(f"{MODELS_DIR}/model_a_rf_naive.joblib")
    bundle_b = joblib.load(f"{MODELS_DIR}/model_b_rf_targetgroup.joblib")

    importance_df = compare_feature_importance(bundle_a, bundle_b, FEATURE_COLS)
    importance_df.to_csv(f"{OUTPUTS_DIR}/feature_importance_comparison.csv", index=False)
    print(importance_df.to_string(index=False))

    seasonal_paths, bio_paths, nlcd_path = _default_raster_paths()
    grid = build_conus_grid()
    pred_a = predict_all_seasons(bundle_a, grid, seasonal_paths, bio_paths, nlcd_path)
    pred_b = predict_all_seasons(bundle_b, grid, seasonal_paths, bio_paths, nlcd_path)

    comparison = compare_prediction_surfaces(pred_a, pred_b)
    print(f"Prediction surface correlation (A vs B): {comparison['correlation']:.3f}")
    print(f"Mean absolute difference: {comparison['mean_abs_diff']:.3f}")

    with open(f"{OUTPUTS_DIR}/bias_comparison_summary.md", "w") as f:
        f.write("# Bias Comparison: Naive Random Background vs. Target-Group Background\n\n")
        f.write(f"- Predicted-surface correlation (A vs. B): {comparison['correlation']:.3f}\n")
        f.write(f"- Mean absolute difference in predicted suitability: {comparison['mean_abs_diff']:.3f}\n")
        f.write(f"- Grid points compared: {comparison['n_points']}\n\n")
        f.write("## Feature importance comparison\n\n")
        f.write(importance_df.to_markdown(index=False))
        f.write("\n")
```

- [ ] **Step 2: Run and verify**

Run: `python bias_analysis.py`
Expected: a feature-importance table printed with two columns of importances that don't
need to match, a correlation value in `[-1, 1]` (in practice should be positive, likely
`0.3`-`0.9` — if it's above `0.98` the two backgrounds probably aren't actually different
enough to demonstrate bias, worth a second look at Task 4/6 outputs), and both output
files written. This is the evidence the failure analysis deliverable is built on — read
`outputs/bias_comparison_summary.md` once it's written and confirm the numbers make
narrative sense (e.g., does an urban/accessible feature rank higher under naive background
than under target-group background, as the spec's hypothesis predicted?).

- [ ] **Step 3: Commit**

```bash
git add bias_analysis.py
git commit -m "feat: quantify sampling bias via naive vs target-group background comparison"
```

---

### Task 11: Streamlit app

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes: `config.SPECIES`, `config.PROCESSED_DIR`, `config.SEASONS`,
  `config.OUTPUTS_DIR`, `data/processed/prediction_grid.csv` (Task 9),
  `outputs/feature_importance_comparison.csv` (Task 10).

- [ ] **Step 1: Write `app.py`**

```python
# app.py
"""Streamlit app: species + season toggle showing predicted suitability map."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import SPECIES, PROCESSED_DIR, SEASONS, OUTPUTS_DIR

st.set_page_config(page_title="Where Do the Birds Go?", layout="wide")
st.title("Where Do the Birds Go?")

species_options = {v["common_name"]: k for k, v in SPECIES.items()}
selected_species_label = st.sidebar.selectbox("Species", list(species_options.keys()))
selected_season = st.sidebar.selectbox("Season", [s.capitalize() for s in SEASONS])

grid = pd.read_csv(f"{PROCESSED_DIR}/prediction_grid.csv")
subset = grid[grid["season"] == selected_season.lower()]

fig = px.density_mapbox(
    subset, lat="lat", lon="lon", z="predicted_suitability",
    radius=8, center=dict(lat=39, lon=-98), zoom=2.8,
    mapbox_style="carto-positron", color_continuous_scale="Viridis",
    range_color=(0, 1),
    title=f"{selected_species_label} — predicted suitability ({selected_season})",
)
st.plotly_chart(fig, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Top environmental drivers")
importance_df = pd.read_csv(f"{OUTPUTS_DIR}/feature_importance_comparison.csv")
st.sidebar.dataframe(
    importance_df[["feature", "importance_model_b_targetgroup"]]
    .sort_values("importance_model_b_targetgroup", ascending=False)
    .head(5),
    hide_index=True,
)
```

- [ ] **Step 2: Run and verify manually**

Run: `streamlit run app.py`
Expected: browser opens to the app. Manually verify: the species dropdown shows "American
Robin" (only entry, confirming the config-driven extension point works), the season
dropdown has all 4 seasons, selecting a different season visibly changes the map, and the
top-5 feature importances panel populates. This is UI — verify by looking at it, not by an
automated test, per the spec's scope.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: Streamlit app with species/season toggle"
```

---

### Task 12: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write `README.md`**

```markdown
# Where Do the Birds Go? — American Robin Species Distribution Model

Predicts American Robin (*Turdus migratorius*) presence across the continental US from
seasonal climate and land-cover variables, and quantifies how citizen-science sampling
bias affects the result. Full design: `docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md`.

## Setup

1. Python 3.11+. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Create a free GBIF account at https://www.gbif.org/user/profile and set:
   ```bash
   export GBIF_USER="your_username"
   export GBIF_PWD="your_password"
   export GBIF_EMAIL="your_email@example.com"
   ```
   (WorldClim and NLCD/Planetary Computer need no account.)

## Reproducing the headline figure

Run in order (each script reads the previous stage's output from `data/`):

```bash
python fetch_gbif.py            # GBIF presence + target-group background (slowest step — async download)
python fetch_environmental.py   # WorldClim monthly/bioclim + NLCD
python generate_background.py   # naive random background points
python build_features.py        # seasonal composites, land-cover buffers, feature tables
python train_model.py           # Random Forest (A/B) + LogReg/MLP comparison
python build_prediction_grid.py # CONUS prediction grid for the app
python bias_analysis.py         # naive vs. target-group background comparison
streamlit run app.py            # interactive map — the headline figure
```

`pytest` runs the pure-logic test suite (season/land-cover mapping, seasonal composite
arithmetic, background point generation).

## Repository structure

See `docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md` for the full
design; `docs/model_method.md` and `docs/failure_analysis.md` are the model+method and
failure-analysis deliverables.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README with setup and reproduction instructions"
```

---

### Task 13: Model+method doc, failure analysis, write-up, talk outline

**Files:**
- Create: `docs/model_method.md`
- Create: `docs/failure_analysis.md`
- Create: `writeup.md`
- Create: `talk_outline.md`

This task pulls real numbers from files already produced by Tasks 8-10
(`models/model_comparison.csv`, `outputs/feature_importance_comparison.csv`,
`outputs/bias_comparison_summary.md`) — read those three files first and use their actual
values everywhere a number is needed below, rather than the illustrative structure alone.

- [ ] **Step 1: Write `docs/model_method.md`**

Structure to fill in with real numbers from the files above:

```markdown
# Model + Method

## Data
- Occurrence: GBIF (pygbif `occ_download`), American Robin, continental US, [N] records
  [start_year]-[end_year] after coordinate-uncertainty filtering. [cite the GBIF download DOI]
- Background: target-group (all Aves, GBIF, same filters, [N] points) and naive random
  (uniform within the CONUS bounding box, [N] points), each replicated across 4 seasons.
- Environmental: WorldClim 2.1 monthly tmin/tmax/precipitation collapsed into 4 seasonal
  composites, plus BIO4/BIO15 (temperature/precipitation seasonality); NLCD [year]
  land-cover, collapsed to 6 groups, computed as % within a 1km buffer per point.

## Features
[list FEATURE_COLS with one line each on what it captures]

## Models
Two Random Forest classifiers (scikit-learn, 300 trees), identical features, differing
only in background sampling — Model A (naive random) and Model B (target-group,
primary/headline model). Logistic Regression and a small MLP (32-16 hidden units) trained
on Model B's data as comparison baselines.

**Why Random Forest, not a neural network:** [copy the justification paragraph from the
design spec's Modeling section verbatim — it doesn't depend on results, it's already
fully written]

## Results
[paste models/model_comparison.csv as a markdown table]

Feature importance (Model B, primary): [paste the top rows of
outputs/feature_importance_comparison.csv]
```

- [ ] **Step 2: Write `docs/failure_analysis.md`**

Structure to fill in with real numbers from `outputs/bias_comparison_summary.md`:

```markdown
# Failure Analysis

## Sampling bias (primary finding)
Citizen-science observations reflect where birders go, not necessarily where robins are.
Quantified by training identical Random Forest models differing only in background
sampling strategy:
- Model A: naive random background
- Model B: target-group background (all bird observations — approximates observer effort)

[paste the correlation and mean-absolute-difference numbers from
outputs/bias_comparison_summary.md, and the feature-importance comparison table]

Interpretation: [does the naive-background model over-weight an urban/accessible feature
relative to the target-group model, as hypothesized in the design? State what the actual
numbers show, even if it doesn't match the hypothesis — an honest negative result is
still a valid failure-analysis finding.]

## Secondary limitations
- Presence-only data (GBIF), not presence-absence: chose target-group background over
  eBird's effort-covariate approach because eBird's data-request approval (~7 days)
  didn't fit the 3-day timeline. [Link to the spec's Data Acquisition section.]
- Climate features are 1970-2000 normals, not the actual weather on any given
  observation's date.
- No spatial cross-validation — the 80/20 split is random, so accuracy may be optimistic
  for predicting into geographically novel areas.
- Target-group background wasn't filtered to exclude Robin's own records (a documented
  simplification — see Task 4 of the implementation plan for why).
```

- [ ] **Step 3: Write `writeup.md`** (3-5 pages, non-specialist-readable)

Sections: Question & motivation (from the brief) → Data & method (condensed from
model_method.md) → Headline figure (the app screenshot / a static seasonal map) →
Sampling bias finding (condensed from failure_analysis.md, this is the centerpiece) →
Limitations → What we'd do with more time (eBird EBD, Mallard/Junco, spatial CV).

- [ ] **Step 4: Write `talk_outline.md`** (8-10 minute script/slide outline)

Slide-by-slide: (1) the question, (2) why sampling bias matters — one compelling example
map, (3) data & approach, 60 seconds, (4) why Random Forest not a neural net — one slide,
(5) the bias comparison — the two prediction maps side by side, this is the moment to
slow down, (6) live or recorded app demo — toggle the season and narrate what changes,
(7) limitations, (8) what's next. Note: recording the talk itself is on you — this is a
script/slide outline only.

- [ ] **Step 5: Commit**

```bash
git add docs/model_method.md docs/failure_analysis.md writeup.md talk_outline.md
git commit -m "docs: model+method, failure analysis, write-up, and talk outline"
```

---

## Self-Review Notes

- **Spec coverage:** every spec section maps to a task — GBIF/target-group background
  (Task 4), WorldClim seasonal composites + BIO4/BIO15 + NLCD (Task 5, 7), season/land-cover
  pure logic (Task 2, 3), Models A/B + LogReg/MLP (Task 8), bias analysis (Task 10), app
  (Task 11), all 4 required deliverables (Task 12, 13).
- **Two documented refinements** where the spec under-specified an implementation detail:
  prediction grid resolution (Task 7 note) and target-group background not excluding the
  focal species (Task 4 note) — both flagged inline rather than silently diverging.
  Neither changes scope or methodology intent.
- **Type/interface consistency checked:** `FEATURE_COLS` order is defined once in
  `config.py` and referenced (never redefined) by `build_features.py`, `train_model.py`,
  `build_prediction_grid.py`, and `bias_analysis.py`. The occurrence-schema contract
  (`lat, lon, date`) from Task 4 and `lon, lat, season` from Task 6 both feed
  `attach_features()` correctly since it only requires `lon`, `lat`, and `season` to be
  present — Task 7's `build_training_feature_table()` is what adds `season` from `date`
  for GBIF-sourced data before calling it.
