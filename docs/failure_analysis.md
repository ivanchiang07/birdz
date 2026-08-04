# Failure Analysis

## Sampling bias (primary finding)

Citizen-science observations reflect where birders go, not necessarily where robins are.
This is the failure mode the assignment brief specifically calls "the most important
lesson in ecological ML," and it is quantified here three independent ways — a metrics
gap, a feature-importance collapse, and a predicted-map divergence — rather than asserted.

Two identical Random Forest classifiers, differing **only** in background sampling
strategy:
- **Model A**: naive random background (uniform points across the continental US)
- **Model B**: target-group background (drawn from all bird observations in GBIF —
  approximates general birder effort/reporting location, independent of species)

### 1. The metrics gap

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Model A (naive background) | 0.987 | 0.984 |
| Model B (target-group background) | 0.821 | 0.849 |

Model A's near-perfect separability is not a better model — it is a *trivially easier
task*. Naive random background rarely lands in a city, so Model A can separate real
observations from background almost entirely by learning "is this near a city," which
reflects observer accessibility, not robin ecology. Model B's background shares the same
accessibility bias as the presence data, so the surviving signal is more likely genuine
habitat preference. The drop from 0.987 to 0.821 AUC — a 0.166 gap — is a direct, numeric
measure of how much of Model A's apparent skill is an artifact of where birders carry a
phone, not where robins actually are.

### 2. The feature-importance collapse

| feature | Model A (naive) | Model B (target-group) |
|---|---|---|
| **pct_urban** | **0.437** | **0.110** |
| bio4_temp_seasonality | 0.073 | 0.122 |
| bio15_precip_seasonality | 0.086 | 0.099 |
| seasonal_tmin | 0.036 | 0.101 |
| seasonal_tmax | 0.033 | 0.092 |
| pct_grassland_shrub | 0.083 | 0.081 |
| pct_forest | 0.056 | 0.091 |
| pct_agriculture | 0.070 | 0.076 |
| seasonal_precip | 0.047 | 0.080 |
| pct_wetland | 0.047 | 0.078 |
| pct_water | 0.031 | 0.070 |

`pct_urban` accounts for 43.7% of Model A's total feature importance — nearly 4x any
other single feature. It collapses to 11.0% in Model B (second place), and importance
redistributes across climate variables and every land-cover type, in most cases more than
doubling. This is the sampling-bias mechanism made concrete: a naive model learns
"proximity to human accessibility," a bias-corrected model learns "climate and habitat,"
using the same data and the same algorithm.

### 3. The predicted-map divergence

Comparing predicted suitability across the full 53,540-point CONUS grid: **correlation
between Model A and Model B is only 0.244**, with a **mean absolute difference of 0.460**
on a 0-1 scale. The two models substantively disagree about *where* robins are likely to
be found, not just at the margins — sampling-bias correction changes the map, not just
the score. Model A's mean predicted suitability across the whole grid is only ~0.13 (most
of the country isn't near a city, so most of the country reads as "unsuitable" to a model
that's largely keying on urban proximity), against Model B's ~0.57 — a starkly different
picture of how much of the continental US looks like plausible robin habitat.

### Interpretation

All three lines of evidence agree: naive background systematically overstates
human-accessibility signal at the expense of genuine habitat signal, and correcting for it
(target-group background) produces a lower-scoring but more trustworthy model. This
matches the ecological literature's expectation for target-group background methods
(Phillips et al. 2009) and is exactly the caution the assignment brief names as central to
ecological ML with citizen-science data. Notably, this effect *strengthened*, not
weakened, once a data-collection bug (below) was fixed and the training data properly
represented all four seasons rather than being accidentally collapsed to one — a sign the
finding is a property of the sampling-bias mechanism itself, not an artifact of any
particular data quirk.

## Secondary limitations

- **Presence-only data, not presence-absence**: the original plan used eBird's raw
  dataset specifically for its complete-checklist structure, which allows inferring true
  absence and using effort covariates (search duration, distance, party size) — a more
  rigorous bias-correction method than target-group background. Reversed once eBird's
  data-request approval (up to 7 days) proved incompatible with a 3-day deadline. GBIF
  requires only an instant account, but is presence-only, so this analysis uses
  target-group background as the presence-only-compatible substitute. A genuine
  methodological trade-off, not an oversight.
- **Climate features are 1970-2000 normals**, not the actual weather on any observation's
  date — standard SDM practice, but a real simplifying assumption. The same applies to
  LCMAP's 2021 land-cover snapshot used across the full 2015-2025 observation window.
- **No spatial cross-validation** — the 80/20 train/test split is random, not
  spatially blocked, so reported accuracy may be optimistic for predicting into
  geographically novel areas the model hasn't seen nearby examples from.
- **Target-group background was not filtered to exclude Robin's own records.** GBIF's
  download-predicate syntax doesn't cleanly express a NOT-equals filter, and the
  target-group-background literature doesn't require excluding the focal species anyway —
  Robin is a small fraction of all Aves records, so this doesn't meaningfully bias the
  effort surface being approximated.
- **Land-cover source substitution**: NLCD, the dataset named in the original
  assignment framing, was not reachable through Microsoft Planetary Computer's live
  catalog. USGS LCMAP (an NLCD-derived, methodologically comparable 8-class product) was
  substituted, requiring mosaicking ~422 CONUS tiles. See `docs/project_log.md` (Task 5)
  for the full investigation.
- **Prediction grid resolution** (0.25°, ~25-28km) is coarser than the underlying climate
  rasters' native resolution (2.5 arc-minutes, ~4.6km) — a deliberate laptop-tractability
  trade-off for the rendered map only; feature extraction for the actual training data
  uses full-resolution rasters.
- **Three real bugs were caught and fixed during development, not released** — the most
  consequential one caught only after the core pipeline was believed complete:
  1. A raster-read crash for points near a data boundary (fixed with a boundless read).
  2. A silent nodata-overflow corruption in the seasonal climate composite step that
     would have treated missing climate data as an extreme valid value (fixed by masking
     nodata before averaging, with a regression test added).
  3. **The GBIF fetch initially collapsed to ~99% January.** Year-only stratification
     (chosen to keep the fetch to a bounded sample of the 20M+ matching records) turned
     out to be insufficient — GBIF's search API returns results in roughly chronological
     order within a year, so paginating from offset 0 with a per-year cap captured almost
     exclusively the first few weeks of each year. This was caught only when implementing
     an occurrence-point map overlay and noticing the count looked wrong, not by any
     metric or automated check — the model still trained, still produced plausible-looking
     AUC scores, and would have shipped with training data that barely varied by season,
     silently undermining the season toggle's central premise. Fixed by stratifying by
     (year, month) instead of year alone; the entire downstream pipeline was regenerated
     and re-verified against the corrected data. Full account in `docs/project_log.md`.
