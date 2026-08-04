# Model + Method

## Data

- **Occurrence**: GBIF (`pygbif`, synchronous search API, year-stratified pagination),
  American Robin (*Turdus migratorius*), continental US, 2015-2025. 28,360 records fetched
  (evenly spread across each year to avoid the ordering bias of taking GBIF's
  default-sorted results from a much larger matching set — 20.2M records actually match
  the filters; only a bounded sample was needed), 28,104 retained after joining
  environmental features (256 dropped — points falling outside raster coverage, e.g. a
  small number of Alaska records against the continental land-cover raster).
- **Background**: two pools, both replicated across all 4 seasons so background isn't
  confounded with a single season's climate —
  - *Target-group* (primary): 17,951 records from all bird (Aves) observations in GBIF
    under the same filters, 16,500 retained after feature joining. Approximates
    "everywhere a birder looked," directly addressing the presence-only data's sampling
    bias (see Failure Analysis).
  - *Naive random*: 80,000 points (20,000 locations × 4 seasons) drawn uniformly within
    the continental US bounding box, 43,396 retained — the ~46% drop rate is expected,
    not a bug: the bounding rectangle includes substantial ocean/Canada/Mexico area with
    no land-cover data.
- **Environmental**: WorldClim 2.1 monthly tmin/tmax/precipitation, collapsed into 4
  seasonal composites (not the 19 standard BIOCLIM variables, which are annual and can't
  differentiate a season toggle) plus BIO4/BIO15 (temperature/precipitation seasonality —
  static site-level "how variable is this location's climate," complementary to the
  season-specific composites). Land cover from USGS LCMAP (an NLCD-derived 8-class
  scheme, substituted for NLCD itself — see `docs/project_log.md`, Task 5), collapsed to
  6 groups, computed as percentage within a 1km buffer per point.

## Features

| Feature | What it captures |
|---|---|
| `seasonal_tmin`, `seasonal_tmax` | Season-specific temperature extremes at the location |
| `seasonal_precip` | Season-specific precipitation |
| `bio4_temp_seasonality` | How much temperature swings across the whole year at this site (static) |
| `bio15_precip_seasonality` | How much precipitation swings across the whole year at this site (static) |
| `pct_forest`, `pct_wetland`, `pct_urban`, `pct_agriculture`, `pct_grassland_shrub`, `pct_water` | % of each land-cover type within 1km (static) |

## Models

Two Random Forest classifiers (scikit-learn, 300 trees), identical features, differing
**only** in background sampling:
- **Model A** — naive random background
- **Model B** — target-group background (primary/headline model)

Logistic Regression and a small MLP (32-16 hidden units), both trained on Model B's data,
as comparison baselines.

**Why Random Forest, not a neural network**: this is small-to-moderate tabular data (11
features, tens of thousands of rows) — the regime where tree ensembles consistently match
or beat neural networks ([Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815)). It
also matches ecological SDM convention: Random Forest, boosted trees, and MaxEnt are the
field's standard tools; neural nets appear mainly in large-scale multi-species
joint-embedding work, a different scale of problem than a single-species build. RF also
needs near-zero tuning versus a neural net's sensitivity to architecture/learning
rate/epochs — a real consideration on a 3-day timeline. The results below back this with
evidence rather than citation alone.

## Results

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Model A — RF, naive background | 0.993 | 0.988 |
| **Model B — RF, target-group background (primary)** | **0.913** | **0.940** |
| Logistic Regression, target-group background | 0.731 | 0.773 |
| MLP, target-group background | 0.798 | 0.842 |

Random Forest clearly outperforms both Logistic Regression and the MLP on this feature
set. Model A's near-perfect separability, and why it is *not* simply "the better model,"
is discussed in `docs/failure_analysis.md`.

**Feature importance, Model B (primary)**, highest to lowest:

| feature | importance |
|---|---|
| seasonal_tmax | 0.142 |
| seasonal_tmin | 0.111 |
| pct_urban | 0.099 |
| bio15_precip_seasonality | 0.099 |
| bio4_temp_seasonality | 0.088 |
| pct_forest | 0.086 |
| seasonal_precip | 0.079 |
| pct_grassland_shrub | 0.079 |
| pct_wetland | 0.076 |
| pct_agriculture | 0.073 |
| pct_water | 0.068 |

Importance is fairly evenly distributed across climate variables and all six land-cover
types — no single feature dominates, which is itself evidence the model is picking up
genuine multi-factor habitat signal rather than one shortcut. Contrast with Model A below.
