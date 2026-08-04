# Where Do the Birds Go? — Species Distribution Model Design

## Source assignment

From `Capstone project requirements.pdf`: predict where a species is observed from
environmental variables, and characterize what the model reveals about its ecological
niche, using citizen-science observations joined to climate/land-cover layers. The brief
names sampling bias — citizen-science data reflects where birders go (roads, parks,
cities), not where birds are — as the central failure mode to quantify.

Required deliverables (unchanged by this design):
1. Reproducible GitHub repo, runs end-to-end from the public data source, README covers
   data acquisition + reproducing the headline figure.
2. Model+method doc, numbers reported alongside the final model.
3. Failure analysis: explicit account of where the method breaks and why.
4. A 3-5 page write-up and an 8-10 minute conference-style recorded talk, both
   non-specialist-readable.

## Timeline constraint

**3 days total**, builder is new to pandas/scikit-learn/geospatial tooling. This design is
scoped tightly to that constraint; see "Explicitly out of scope" below.

## Scope for this pass

**In scope:**
- American Robin (*Turdus migratorius*), continental United States
- All 4 meteorological seasons (winter/spring/summer/fall), fully working
- One Streamlit app with a working season toggle
- GBIF presence-only data, bias-corrected via target-group background sampling
- Random Forest as the primary model, with Logistic Regression and a small neural net
  (MLPClassifier) as comparison baselines

**Architected for, not built:** species is a config parameter threaded through every
pipeline stage (never hardcoded as "robin" in logic, only in a config value) so that
Mallard (aquatic habitat) and Dark-eyed Junco (forest habitat, strong seasonal migrant)
can be added later by pulling their data and adding a config entry — not a rewrite. The
app's species dropdown exists now with a single entry, ready to extend.

**Explicitly out of scope for this pass:**
- Month-level or continuous season granularity (4 fixed seasons only)
- Live model inference on toggle change (prediction grid is precomputed)
- Hyperparameter tuning, spatial cross-validation, SHAP-based explanation
- An automated test suite beyond a handful of sanity checks on pure-logic functions
  (date→season mapping, feature engineering)
- Recording the talk itself (script/slides can be drafted, recording is on the builder)

## Data acquisition

### Occurrence data: GBIF

Chosen over eBird's raw Basic Dataset because eBird's direct data-request approval
typically takes up to 7 days, which the 3-day timeline doesn't allow. GBIF requires only a
free, instant account. The trade-off: GBIF's eBird mirror is presence-only (no complete
checklists to infer true absence, no effort covariates). This is compensated for via
target-group background sampling (below), not effort covariates — a deliberate,
documented methodological choice, not an oversight.

- Access via `pygbif`, using `occ_download` (not `occ_search`) — Robin will have far more
  US records than search pagination handles well, and `occ_download` produces a citable
  DOI snapshot, which strengthens the reproducibility deliverable.
- Query: species resolved to a GBIF taxon key at runtime via
  `species.name_backbone("Turdus migratorius")` (never hardcode the numeric key),
  country = US, `basisOfRecord = HUMAN_OBSERVATION`, `coordinateUncertaintyInMeters`
  capped (~1000m, so points join meaningfully to raster cells), last ~10 years.
- **Target-group background**: a second `occ_download` for class Aves in the same
  country/date range/basis-of-record filters, excluding *Turdus migratorius*, subsampled
  to match the presence count 1:1 (capped at 20,000 points for laptop training speed).
  This is the pool background points are drawn from — it approximates "everywhere a
  birder looked," which is exactly the bias the brief asks to quantify.
- **Naive random background** (for the bias comparison only): coordinates drawn uniformly
  at random within the continental US land area, same count as the target-group pool.

### Environmental data

**Climate — WorldClim monthly composites (primary), plus two static seasonality indices.**
Most BIOCLIM variables are annual summaries (e.g. "mean temp of the coldest month") —
constant year-round at a given location, so they can't differentiate a season toggle.
Instead: pull WorldClim's monthly tmin/tmax/precipitation rasters (2.5 arc-minute
resolution — laptop-scale, ~21km²/cell) and collapse into 4 seasonal composites by
averaging the 3 months in each season (Dec/Jan/Feb → winter, etc.). Each observation joins
to *its own* season's composite based on its record date, yielding 3 climate features
(seasonal tmin, tmax, precip) whose values genuinely differ by season at the same
location.

**Plus two variables from the standard 19 BIOCLIM set: BIO4 and BIO15.** Justification
(required explicitly, since the rest of this design deliberately moves away from the
19-variable BIOCLIM set in favor of seasonal composites): most of the 19 would be
redundant with the seasonal composites above — BIO1/BIO12 (annual mean temp/precip) are
close to the average/sum of our 4 seasonal values, BIO5/BIO6 (max temp of warmest month /
min temp of coldest month) are closely tracked by summer_tmax/winter_tmin, and BIO8-11 /
BIO16-19 (temp/precip of the wettest/driest/warmest/coldest *quarter*) express the same
idea as our seasonal composites but on a floating 3-month window rather than fixed
calendar seasons — including both would mean two overlapping, inconsistent definitions of
"season" in one feature set. What's genuinely missing is a measure of how *variable* a
location's climate is across the year, independent of season: two places can share the
same winter temperature but differ sharply in volatility (coastal vs. continental
climate). That's exactly what BIO4 (Temperature Seasonality — standard deviation of
monthly temps ×100) and BIO15 (Precipitation Seasonality — coefficient of variation of
monthly precip) measure — and they're two of the most widely used variables in published
SDM work, so including them specifically (not an arbitrary subset) lines up with
established practice. Both are static across seasons, correctly — "how seasonal is this
place" is a year-round property of the location, not something the season toggle should
change. Added as `bio4_temp_seasonality` and `bio15_precip_seasonality`.

Caveat for the failure analysis: all of this — monthly composites and BIOCLIM alike — are
1970-2000 climate *normals*, not the actual weather on the date of any given observation —
standard SDM practice, but a real assumption worth naming explicitly.

**Land cover — NLCD, most recent available year.** Direct download from MRLC, no account
needed, 30m CONUS raster, Cloud-Optimized GeoTIFF. For each point, compute the percentage
of major land-cover groups (forest, wetland, urban/developed, agriculture,
grassland/shrub, water — collapsed from NLCD's 21 classes) within a 1km buffer, rather
than reading the single pixel at the point — robust to GPS imprecision in citizen-science
coordinates. Static across seasons; land cover doesn't meaningfully shift season to
season the way climate does.

### Feature set (final)

Per observation/background row: `seasonal_tmin`, `seasonal_tmax`, `seasonal_precip`,
`bio4_temp_seasonality`, `bio15_precip_seasonality`, `pct_forest`, `pct_wetland`,
`pct_urban`, `pct_agriculture`, `pct_grassland_shrub`, `pct_water`, `season` — 11
continuous features + season label. Still small and explainable in an 8-10 minute talk.

Background points (both naive-random and target-group) are replicated across all 4
seasons with season-matched features, so background isn't confounded with a single
season's climate — the model sees background examples spread across all season-climate
combinations, while presence points keep only their actually-observed season.

## Modeling

Two Random Forest classifiers (scikit-learn), identical features, differing **only** in
background sampling strategy:
- **Model A** — naive random background
- **Model B** — target-group background (this is the primary/headline model)

Comparing A vs. B — feature importance shifts, predicted-map divergence — **is** the
quantified bias analysis the brief calls "the most important lesson."

**Why Random Forest, not a neural network** (justification required in the model+method
doc, per builder's coursework emphasizing neural nets): this is small-to-moderate tabular
data (9 features, tens of thousands of rows at most) — the regime where tree ensembles
consistently match or beat neural nets ([Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815)
is citable evidence, not just assertion). It also matches ecological SDM convention —
Random Forest, boosted trees, and MaxEnt are the field's standard tools; neural nets
appear mainly in large-scale multi-species joint-embedding work, a different scale of
problem. Practically, RF needs near-zero tuning versus a neural net's sensitivity to
architecture/learning rate/epochs, which matters on a 3-day clock.

To back the justification with evidence rather than prose alone: train `MLPClassifier`
(scikit-learn, same library, no new dependency) and `LogisticRegression` on the same
features/split as Model B, and report ROC-AUC/PR-AUC for all three side by side in the
model+method doc.

**Evaluation:** random 80/20 train/test split, stratified by presence/background.
ROC-AUC and PR-AUC (PR-AUC more informative given likely class imbalance). No spatial
cross-validation — named explicitly as a limitation in the failure analysis rather than
solved.

## Bias / failure analysis

Centerpiece: Model A vs. Model B comparison —
- Feature importance ranking differences (expectation: naive background overstates
  urban/accessible land-cover importance; target-group background should reveal a
  cleaner climate/habitat signal)
- Predicted suitability map divergence, both visual and quantified (e.g. correlation
  between the two predicted probability surfaces across the shared prediction grid)

Secondary, briefly noted: presence-only vs. presence-absence trade-off (why GBIF over
eBird, and what's lost), climate-normals-vs-actual-weather assumption, no spatial CV.

## Application

Streamlit, backed by a **precomputed** prediction grid (not live inference per toggle
change, for speed and simplicity):
- Sidebar: species dropdown (Robin only, structured to extend), season dropdown (4
  working options)
- Main panel: map rendering predicted suitability for the selected species+season,
  color-scaled, plus a small panel of top feature importances for context
- Prediction grid generated once during the pipeline run (CSV/Parquet): a regular grid at
  the same 2.5 arc-minute resolution as the climate rasters, clipped to the continental US
  land area, with one set of predicted values per season, loaded at app startup

## Repository structure

```
fetch_gbif.py          # occurrence + target-group background download
fetch_environmental.py # WorldClim + NLCD acquisition
build_features.py      # seasonal composites, land-cover buffers, feature joins
train_model.py          # Models A/B (Random Forest) + LogReg/MLP comparison
bias_analysis.py        # A vs B comparison, figures/numbers for failure analysis
build_prediction_grid.py # precomputed grid for the app
app.py                  # Streamlit app
README.md
docs/model_method.md    # deliverable 2
docs/failure_analysis.md # deliverable 3
writeup.md               # deliverable 4 (3-5 page write-up)
```

Raw downloaded data (GBIF, WorldClim, NLCD) is not committed — too large — only fetch
scripts and, if small enough, processed feature tables. README documents how to
reproduce the headline figure from the public sources.

## Day-by-day plan

- **Day 1**: GBIF account + downloads (Robin + target-group background), WorldClim +
  NLCD acquisition, feature engineering pipeline (seasonal composites, land-cover
  buffers), background point generation (naive + target-group, season-replicated)
- **Day 2**: train Models A/B (Random Forest) + LogReg/MLP comparison, bias analysis
  (A vs. B comparison), build precomputed prediction grid, start Streamlit app
- **Day 3**: finish app, write README + model+method doc + failure analysis + write-up,
  prepare talk script/slide outline, buffer for issues

## Future work (not this pass)

- Add Mallard (aquatic) and Dark-eyed Junco (forest, strong seasonal migrant) via the
  existing species config parameter
- Month-level or continuous seasonal granularity
- If eBird EBD access becomes available later, add effort-covariate-based bias
  correction as a stronger alternative/complement to target-group background
