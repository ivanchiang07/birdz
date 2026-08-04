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
| Model A (naive background) | 0.993 | 0.988 |
| Model B (target-group background) | 0.913 | 0.940 |

Model A's near-perfect separability is not a better model — it is a *trivially easier
task*. Naive random background rarely lands in a city, so Model A can separate real
observations from background almost entirely by learning "is this near a city," which
reflects observer accessibility, not robin ecology. Model B's background shares the same
accessibility bias as the presence data, so the surviving signal is more likely genuine
habitat preference. The drop from 0.993 to 0.913 AUC is a direct, numeric measure of how
much of Model A's apparent skill was an artifact of where birders carry a phone.

### 2. The feature-importance collapse

| feature | Model A (naive) | Model B (target-group) |
|---|---|---|
| **pct_urban** | **0.375** | **0.099** |
| seasonal_tmax | 0.139 | 0.142 |
| bio4_temp_seasonality | 0.106 | 0.088 |
| seasonal_tmin | 0.089 | 0.111 |
| bio15_precip_seasonality | 0.051 | 0.099 |
| seasonal_precip | 0.051 | 0.079 |
| pct_grassland_shrub | 0.053 | 0.079 |
| pct_forest | 0.038 | 0.086 |
| pct_wetland | 0.040 | 0.076 |
| pct_agriculture | 0.036 | 0.073 |
| pct_water | 0.022 | 0.068 |

`pct_urban` accounts for 37.5% of Model A's total feature importance — nearly 4x any
other single feature. It collapses to 9.9% in Model B (roughly tied for third), and
importance redistributes across climate variables and every land-cover type, roughly
doubling most of them. This is the sampling-bias mechanism made concrete: a naive model
learns "proximity to human accessibility," a bias-corrected model learns "climate and
habitat," using the same data and the same algorithm.

### 3. The predicted-map divergence

Comparing predicted suitability across the full 53,540-point CONUS grid: **correlation
between Model A and Model B is only 0.434**, with a **mean absolute difference of 0.493**
on a 0-1 scale. The two models substantively disagree about *where* robins are likely to
be found, not just at the margins — sampling-bias correction changes the map, not just
the score.

### Interpretation

All three lines of evidence agree: naive background systematically overstates
human-accessibility signal at the expense of genuine habitat signal, and correcting for it
(target-group background) produces a lower-scoring but more trustworthy model. This
matches the ecological literature's expectation for target-group background methods
(Phillips et al. 2009) and is exactly the caution the assignment brief names as central to
ecological ML with citizen-science data.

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
- **Two real implementation bugs were caught and fixed during development, not
  released**: a raster-read crash for points near a data boundary (fixed with a boundless
  read), and a silent nodata-overflow corruption in the seasonal climate composite step
  that would have treated missing climate data as an extreme valid value (fixed by masking
  nodata before averaging, with a regression test added). Documented in full in
  `docs/project_log.md` (Task 7) as an example of verifying results rather than trusting a
  script that ran without crashing.
