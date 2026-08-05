# Model + Method

## Data

- **Occurrence**: GBIF (`pygbif`, synchronous search API, (year, month)-stratified
  pagination), American Robin (*Turdus migratorius*), continental US, 2015-2025. 26,858
  records fetched (evenly spread across each of the 132 year-month strata to avoid the
  ordering bias of taking GBIF's default-sorted results from a much larger matching set —
  20.2M records actually match the filters, and GBIF's search API returns results in
  roughly chronological order within a year, so year-only stratification was tried first
  and found to still collapse almost entirely to January; see `docs/project_log.md`), and
  26,638 retained after joining environmental features (220 dropped — points falling
  outside raster coverage, e.g. a small number of Alaska records against the continental
  land-cover raster). Verified genuinely balanced across all 4 seasons: 6,558-6,755 per
  season.
- **Background**: two pools, both replicated across all 4 seasons so background isn't
  confounded with a single season's climate —
  - *Target-group* (primary): 17,869 records from all bird (Aves) observations in GBIF
    under the same filters, 16,865 retained after feature joining (4,152-4,246 per
    season). Approximates "everywhere a birder looked," directly addressing the
    presence-only data's sampling bias (see Failure Analysis).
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
| Model A — RF, naive background | 0.987 | 0.984 |
| **Model B — RF, target-group background (primary)** | **0.821** | **0.849** |
| Logistic Regression, target-group background | 0.668 | 0.723 |
| MLP, target-group background | 0.722 | 0.764 |

Random Forest clearly outperforms both Logistic Regression and the MLP on this feature
set. Model A's near-perfect separability, and why it is *not* simply "the better model,"
is discussed in `docs/failure_analysis.md`.

**Feature importance, Model B (primary)**, highest to lowest:

| feature | importance |
|---|---|
| bio4_temp_seasonality | 0.122 |
| pct_urban | 0.110 |
| seasonal_tmin | 0.101 |
| bio15_precip_seasonality | 0.099 |
| seasonal_tmax | 0.092 |
| pct_forest | 0.091 |
| pct_grassland_shrub | 0.081 |
| seasonal_precip | 0.080 |
| pct_wetland | 0.078 |
| pct_agriculture | 0.076 |
| pct_water | 0.070 |

Importance is fairly evenly distributed across climate variables and all six land-cover
types — no single feature dominates, which is itself evidence the model is picking up
genuine multi-factor habitat signal rather than one shortcut. Contrast with Model A below.

**Feature importance, Model A (naive background)**, highest to lowest:

| feature | importance |
|---|---|
| pct_urban | 0.437 |
| bio15_precip_seasonality | 0.086 |
| pct_grassland_shrub | 0.083 |
| bio4_temp_seasonality | 0.073 |
| pct_agriculture | 0.070 |
| pct_forest | 0.056 |
| pct_wetland | 0.047 |
| seasonal_precip | 0.047 |
| seasonal_tmin | 0.036 |
| seasonal_tmax | 0.033 |
| pct_water | 0.031 |

A single feature — `pct_urban` — accounts for 43.7% of everything this model learned,
nearly 4x any other feature. That imbalance, and why it appears here but not in Model B
above, is the subject of `docs/failure_analysis.md`.

## Second species: Dark-eyed Junco

Added after the American Robin build as validation that the pipeline and the bias-
comparison methodology generalize, not just work for one species. Same data sources, same
feature set, same two-model (naive vs. target-group background) design, same
identically-configured Random Forest — the only input that changes is which species'
presence records are used. 26,845 presence records fetched (same year/month-stratified
GBIF search, 2015-2025), 26,412 retained after feature joining, balanced across seasons
(6,438-6,697 per season). Background (both naive and target-group) is shared with Robin
unchanged — it's a birder-effort surface independent of which species is being modeled.

**Results:**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Model A — RF, naive background | 0.986 | 0.981 |
| **Model B — RF, target-group background (primary)** | **0.897** | **0.918** |
| Logistic Regression, target-group background | 0.779 | 0.824 |
| MLP, target-group background | 0.833 | 0.870 |

**Feature importance, Model B (primary)**, highest to lowest:

| feature | importance |
|---|---|
| seasonal_tmin | 0.130 |
| seasonal_tmax | 0.117 |
| pct_forest | 0.110 |
| bio15_precip_seasonality | 0.094 |
| bio4_temp_seasonality | 0.094 |
| pct_urban | 0.088 |
| seasonal_precip | 0.082 |
| pct_wetland | 0.082 |
| pct_agriculture | 0.068 |
| pct_grassland_shrub | 0.067 |
| pct_water | 0.067 |

**Feature importance, Model A (naive background)**, highest to lowest:

| feature | importance |
|---|---|
| pct_urban | 0.290 |
| bio4_temp_seasonality | 0.152 |
| bio15_precip_seasonality | 0.123 |
| pct_agriculture | 0.072 |
| pct_forest | 0.063 |
| pct_grassland_shrub | 0.066 |
| seasonal_tmin | 0.060 |
| seasonal_tmax | 0.059 |
| seasonal_precip | 0.054 |
| pct_wetland | 0.031 |
| pct_water | 0.029 |

**Comparison to Robin**: the same naive-background urban shortcut appears —
`pct_urban` is still Model A's single largest feature — but at a smaller magnitude
(29.0% vs. Robin's 43.7%), and Model B's temperature-driven features (`seasonal_tmin`,
`seasonal_tmax`) lead instead of being roughly tied with land cover, consistent with
Junco's biology as a winter "snowbird" whose range is primarily temperature-driven.
Naive/target-group predicted-surface correlation is 0.333 (vs. Robin's 0.244) — still
substantial disagreement, but less than Robin's. This is the expected direction of effect
for a less urban-associated species and is independent evidence the bias-comparison
methodology tracks something ecologically real rather than a fixed pipeline artifact: if
the "bias" measured were purely an artifact of the code, it would not differ by species.
