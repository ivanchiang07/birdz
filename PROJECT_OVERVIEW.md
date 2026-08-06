# Where Do the Birds Go? — Complete Project Reference

This document is written so that any reader — human or AI — with zero prior context can
understand this project end to end: what it is, why every major decision was made, what
actually happened during implementation (including what went wrong and how it was found),
what the results mean, and exactly where to look for more detail. It is the single
entry point; other documents in this repo are either source material this document
synthesizes, or downstream deliverables produced from the same results.

---

## 1. What this project is, in one paragraph

This is a species distribution model for the American Robin (*Turdus migratorius*) across
the continental United States, built from citizen-science observations (GBIF) joined with
climate (WorldClim) and land-cover (USGS LCMAP) data. It predicts where the species is
likely to be found, broken down by season. But the actual point of the project isn't the
prediction — it's a rigorous, quantified demonstration that **citizen-science data reflects
where birders go, not where birds are**, and that failing to correct for this bias produces
a model that looks excellent by every metric while having learned mostly the wrong thing.
Two identical models were trained, differing only in how their background/contrast points
were chosen; comparing them is the whole deliverable.

## 2. The assignment

This project answers a capstone brief titled "Where do the birds go? Species distribution
from citizen science" (the assignment brief is course material and is not redistributed
here). The
brief's own framing, verbatim in spirit:

> Can you predict where a species is observed from environmental variables, and what does
> the model reveal about its ecological niche? ... The essential caution is sampling bias:
> citizen-science data reflects where birders go (roads, parks, cities), not where birds
> are. A student who quantifies this bias and its effect on the model has learned the most
> important lesson in ecological ML.

Required deliverables, all present in this repo:
1. A reproducible GitHub repository with a README explaining how to get the data and
   reproduce the headline figure.
2. A model+method document with numbers reported alongside the final model
   (`docs/model_method.md`).
3. A failure analysis — an explicit account of where the method breaks and why
   (`docs/failure_analysis.md`).
4. A 3-5 page write-up, delivered as `report/report.pdf`, and an 8-10 minute
   conference-style talk. (The write-up's markdown source and the talk's slide outline are
   kept outside version control; the rendered report is committed.)

**Constraint that shaped everything downstream**: this was built on a **3-day timeline**,
by someone new to the Python data-science/geospatial toolchain, with an AI agent (Claude)
driving implementation while the user reviewed, redirected, and caught issues.

## 3. Headline result (read this if you read nothing else)

Two Random Forest classifiers, identical features, identical algorithm, differing in
exactly one thing — how background/contrast points were sampled:

| Model | Background sampling | ROC-AUC | PR-AUC |
|---|---|---|---|
| **Model A** | Naive random points across the US | **0.987** | 0.984 |
| **Model B** (primary) | Target-group: drawn from all bird observations in GBIF | **0.821** | 0.849 |

Model A's higher score is not a better model — it's an easier, spurious task. Naive random
points rarely land in a city; real bird observations cluster near cities because that's
where people are. So Model A can hit 0.987 AUC largely by learning "is this near a city,"
which is a fact about human accessibility, not robin ecology. The evidence for this,
three independent ways:

1. **Feature importance**: in Model A, `pct_urban` (% urban land cover within 1km) is
   **43.7%** of total feature importance — nearly 4x any other feature. In Model B it
   drops to **11.0%**, and importance redistributes across climate and every land-cover
   type roughly evenly.
2. **Predicted-map correlation**: Model A's and Model B's predicted suitability maps
   across the full 53,540-point CONUS grid correlate at only **0.244**. They substantively
   disagree about where robins actually are.
3. **Mean predicted suitability**: Model A predicts ~0.13 suitability across the whole US
   on average (most of the country isn't near a city, so most of it reads as "bad
   habitat" to a model keying on accessibility); Model B predicts ~0.57.

See `outputs/headline_figure_bias_comparison.png` for the visual version: Model A's map is
overwhelmingly dark with sharp bright spikes exactly at cities; Model B's is a smooth,
geographically coherent gradient. Full derivation and interpretation in
`docs/failure_analysis.md`.

**The same bias, on a second species, at a different magnitude.** Dark-eyed Junco (a
forest-associated winter "snowbird," a deliberate ecological contrast to Robin's
urban-adjacent habits) was added as a second species after the initial build, run through
the identical pipeline. The same naive-background shortcut appears — `pct_urban` is still
Model A's single largest feature — but noticeably weaker: **29.0%** importance (vs.
Robin's 43.7%) and a higher naive/target-group map correlation (**0.333** vs. 0.244). This
is exactly what the ecology would predict (a species less tied to human-accessible
habitat should show less of an accessibility shortcut), and it's independent evidence the
bias-comparison methodology is measuring something real rather than a pipeline artifact —
if it were an artifact of the code, it should look the same regardless of species. Full
numbers in `docs/model_method.md`'s Junco section.

## 4. How to reproduce it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python fetch_gbif.py            # GBIF presence + target-group background
python fetch_environmental.py   # WorldClim + LCMAP land cover + state boundaries
python generate_background.py   # naive random background points
python build_features.py        # seasonal composites, land-cover buffers, feature tables
python train_model.py           # Random Forest (A/B) + LogReg/MLP comparison
python build_prediction_grid.py # CONUS prediction grid, both models
python bias_analysis.py         # naive vs. target-group comparison -- the headline result
streamlit run app.py            # interactive map
```

No credentials are required (see §6 for why this changed from the original plan). Every
script above loops over every entry in `config.py`'s `SPECIES` dict automatically and
skips work it detects is already done (e.g. a species' presence CSV already fetched), so
re-running the pipeline after adding a new species only does the incremental work for
that species. `pytest` runs the automated test suite (19 tests, pure-logic modules only —
see §8 for why the rest of the pipeline is verified by running it, not by mocked tests).

## 5. Design decisions and their justifications

Every non-obvious choice, with the reasoning. These were mostly settled during
brainstorming (`docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md`)
before any code was written; a few were revised during implementation when reality
disagreed with the plan (flagged below, full account in §7).

**Species: American Robin first, Dark-eyed Junco added second, continental US.**
Two more species (Mallard for aquatic habitat, Dark-eyed Junco for a strong seasonal
migrant) were part of the original ambition but explicitly scoped out of the initial
3-day build. The code architecture kept species as a config parameter everywhere from the
start (`config.py`'s `SPECIES` dict) rather than hardcoding "robin" in logic, specifically
so adding a species later would be a data-pull and a config entry, not a rewrite. That bet
paid off: Dark-eyed Junco was added post-completion by adding one `SPECIES` entry and
generalizing every pipeline stage's `__main__` block to loop over `SPECIES` instead of
assuming one hardcoded species (§6, §7) — no changes to any pipeline *logic*, only to what
it iterates over. Mallard remains deferred (§10).

**Toggle mechanism: interactive Streamlit app with a map, not a static output.**
Explicitly what the user wanted from the start, confirmed before committing to any stack.

**Data source: GBIF, not eBird — reversed once, then reversed again on volume grounds.**
The original plan used raw eBird data specifically because its complete checklists allow
inferring *true absence* (not just presence) and provide effort covariates (search
duration, distance traveled, party size) — the methodologically strongest way to correct
for sampling bias. This was reversed once eBird's data-access approval process (up to 7
days) proved incompatible with the 3-day deadline. GBIF needs only an instant free
account. Trade-off: GBIF is presence-only, so the project uses target-group background
sampling (below) instead of effort covariates — a real methodological downgrade, stated
plainly rather than glossed over.

Separately, and revised again during implementation: the original plan intended to use
GBIF's asynchronous bulk-download API. Querying the actual match counts revealed 20.2
million matching Robin records and 889 million matching Aves records — far more than
assumed, and far more than the ~30,000/20,000 the pipeline actually needed. Downloading
everything and subsampling locally would have wasted most of the time budget pulling
millions of rows to keep tens of thousands, independent of an auth error also hit while
testing the download API. Switched to GBIF's synchronous search API instead, which needs
no credentials and can be paginated directly to the needed sample size. (This choice had
its own bug, caught later — see §7.)

**Bias-quantification method: target-group background sampling.**
Since GBIF is presence-only, the project needs a second point set to contrast presence
against ("background"). *How* those points are chosen turns out to be the entire
deliverable. Two strategies are compared head-to-head:
- **Naive random background** — points scattered uniformly across the continental US.
  The "obviously wrong but commonly-defaulted-to" baseline.
- **Target-group background** — points drawn from *all* bird observations in GBIF
  (any species), not just Robin. This approximates "everywhere a birder looked,"
  regardless of what they saw, which is exactly the accessibility bias the brief warns
  about. This is a well-established technique in the SDM literature (Phillips et al.
  2009) for presence-only data specifically.

**Season definition: 4 fixed meteorological seasons, not month-level or species-specific.**
Simple enough to stay within the brief's "non-specialist co-instructor can follow" bar,
while still being fine-grained enough to tell a real migration/habitat-shift story.

**Climate features: WorldClim monthly composites, not the standard 19 BIOCLIM variables.**
This is a subtle but important point. The 19 standard BIOCLIM variables (annual mean
temperature, precipitation of the wettest month, etc.) are *annual summaries* — constant
year-round at a given location. Feeding a model only BIOCLIM would mean a "winter"
observation and a "summer" observation at the same spot get identical climate features,
and the season toggle would have nothing to differentiate on. Fix: pull WorldClim's raw
*monthly* tmin/tmax/precipitation layers (12 GeoTIFFs each) and build 4 season-specific
composites by averaging the 3 relevant months, so the same location genuinely has
different feature values depending on which season is selected. Two of the standard
BIOCLIM variables were added back deliberately: **BIO4** (temperature seasonality) and
**BIO15** (precipitation seasonality) — these specifically measure how *variable* a
site's climate is across the whole year, a static, complementary signal to the
season-specific composites, not a duplicate of them (added at the user's explicit
request during design, after the season-composite issue above was already understood).

**Land cover: USGS LCMAP, not NLCD** (the dataset the assignment brief itself names).
NLCD turned out not to be reachable through the access path planned — see §7. LCMAP is
a USGS product trained *from* NLCD's own classes, so methodologically close, but it is
a substitution worth stating plainly rather than presenting as if NLCD were used
unmodified.

**Model: Random Forest, not a neural network — the one choice that needed explicit
defense.** The user's coursework had emphasized neural networks, so this needed real
justification, not just a default pick. Three grounds: (a) this is small-to-moderate
tabular data (~11 features, tens of thousands of rows) — the exact regime where tree
ensembles are empirically shown to match or beat neural networks (Grinsztajn et al.
2022, a citable NeurIPS paper on precisely this question); (b) Random Forest, boosted
trees, and MaxEnt are the standard tools in the ecological SDM literature specifically —
neural nets appear mainly in large-scale multi-species joint-embedding work, a different
scale of problem; (c) Random Forest needs near-zero hyperparameter tuning versus a
neural net's sensitivity to architecture and learning rate, which matters on a 3-day
clock. This was backed with real evidence, not just citation: `LogisticRegression` and a
small `MLPClassifier` were trained on the identical data as comparison baselines. Result:
Random Forest (0.82-0.99 AUC across both background variants) clearly outperforms both
Logistic Regression (0.67) and the neural net (0.72) on this feature set.

**Scope cuts, all explicit, all because of the 3-day deadline**: no hyperparameter
tuning, no spatial cross-validation, no SHAP-based explanation (built-in
`feature_importances_` is enough for the brief's ask), a precomputed prediction grid
rather than live model inference in the app, and an automated test suite limited to
pure-logic modules rather than the full pipeline (see §8).

**Collaboration mode**: the user explicitly asked for "you drive, I follow along" —
Claude writes the implementation and explains key decisions concisely; the user reviews,
runs things, and redirects. This shaped everything from here on: Claude made autonomous
implementation-level calls (documented, with reasoning) rather than pausing for approval
on every small decision, while stopping to ask when a choice had genuine trade-offs the
user should weigh (e.g., which land-cover substitute to use after NLCD proved
unreachable).

## 6. Architecture

A linear pipeline, one script per stage, each stage reading the previous stage's saved
output from disk rather than being called as a library — so any stage can be re-run
without repeating the slower upstream stages (this mattered in practice: several stages
were re-run multiple times as bugs were found and fixed).

```
config.py                    Shared constants: species registry, date range, feature
                              list, file paths, season/grid definitions. Every other
                              file imports from here rather than repeating constants.

season_utils.py               Pure function: date/month -> season. TDD, tested.
landcover_utils.py            Pure function: LCMAP class code -> collapsed group. TDD, tested.
generate_background.py        Naive random background point generation. TDD, tested.

fetch_gbif.py                 GBIF presence + target-group background, via the search
                               API, stratified by (year, month) -- see the bug in §7.
fetch_environmental.py        WorldClim monthly/bioclim + LCMAP land cover (via
                               Microsoft Planetary Computer) + US state boundary GeoJSON.

build_features.py             The core feature-engineering module: builds seasonal
                               climate composites from monthly rasters, computes
                               land-cover percentages within a 1km buffer per point,
                               and joins everything into per-observation feature tables.
                               Shared by both the training pipeline and the prediction
                               grid (attach_features() is the DRY core both call).

train_model.py                Trains Random Forest (naive background = "Model A",
                               target-group background = "Model B"), plus Logistic
                               Regression and MLP baselines on Model B's data. Saves
                               model bundles (model + scaler + feature list) via joblib.

build_prediction_grid.py      Builds a regular 0.25-degree grid across the continental
                               US, runs both trained models across all 4 seasons, saves
                               a combined prediction table (lon, lat, season, model,
                               predicted_suitability).

bias_analysis.py              The centerpiece comparison: Model A vs. Model B feature
                               importance and predicted-map correlation. Produces the
                               numbers in §3.

app.py                        Streamlit app. Sidebar: species (American Robin / Dark-eyed
                               Junco), season (4 options), background model (naive vs.
                               target-group), checkboxes to overlay actual GBIF occurrence
                               points and the selected background model's own points, a
                               top-drivers table, and a point-count-by-season table. Main
                               panel: the suitability map with state outlines, colored by
                               a direct per-point value mapping (not a density estimate --
                               see §7 for why this distinction mattered).
```

Raw and processed data (`data/raw/`, `data/processed/`) are gitignored — too large to
commit, and fully reproducible by re-running the fetch/build scripts. Trained model
binaries (`models/*.joblib`) are likewise gitignored; small results artifacts
(`models/model_comparison.csv`, `outputs/*.csv`, `outputs/*.md`,
`outputs/headline_figure_bias_comparison.png`) are committed since they're the actual
evidence behind every number in this document.

## 7. The journey: what changed, what broke, and how it was found

This project did not go as planned, in ways worth understanding explicitly — several of
the deviations are as instructive as the headline result itself, and one of them
materially affected the numbers reported. Full blow-by-blow account in
`docs/project_log.md`; this section is the condensed narrative.

**Data sources shifted twice before implementation even started** (§5 above): eBird →
GBIF (approval timeline), then GBIF's download API → GBIF's search API (data volume, an
order of magnitude larger than assumed).

**NLCD, the land-cover dataset the assignment brief itself names, was not actually
reachable.** The plan assumed a plain `nlcd` collection on Microsoft Planetary Computer's
STAC catalog, based on a web search during brainstorming rather than querying the live
API. Querying it during implementation found no such collection among all 135 available.
Three alternatives were surfaced and the user chose USGS LCMAP (an NLCD-derived product)
over a "requester pays" AWS S3 route (real money, new credentials) or a switch to a
different global product (ESA WorldCover). LCMAP itself came with its own technical
wrinkles: CONUS is covered by 422 separate tiles rather than one mosaic (required adding
`odc-stac` as a dependency), and its classification scheme (8 classes, Anderson Level 1)
is coarser than NLCD's (16-21 classes, Level 2) — `landcover_utils.py`, already built and
tested against NLCD's scheme, had to be revised.

**Two silent-corruption bugs were caught by verifying results, not by anything crashing:**
1. `compute_landcover_pct` initially crashed outright (`ValueError: width and height
   must be > 0`) for points whose 1km buffer fell partly outside the land-cover raster
   (a small number of Alaska records against a CONUS-only raster). Fixed with a
   boundless raster read. Not itself a silent bug, but the *investigation* that led to it
   (checking why a handful of points had this issue) is what later led to discovering the
   Alaska-vs-CONUS coordinate mismatch that mattered for a different reason (below).
2. **More seriously**: `build_seasonal_composites` silently corrupted its own nodata
   handling. WorldClim's nodata sentinel is an extreme value (-3.4e38); averaging 2-3
   such values during the seasonal-composite step overflowed float32's range, producing
   `-inf` — a value that no longer equals the declared nodata sentinel, so every
   downstream nodata check would have silently treated missing climate data as an
   extremely-out-of-range *valid* value. Caught by investigating a `RuntimeWarning`
   rather than ignoring it, then confirming the actual pixel count affected (24.79
   million, matching WorldClim's real nodata count exactly). Fixed by masking nodata
   out before averaging; a regression test was added, since the existing test only
   covered the all-valid case and would not have caught this.

**The most consequential bug was found only after the "complete" pipeline was already
producing plausible-looking results.** After the initial 13-task build was done, the user
requested two more app features: a naive-vs-target-group model toggle, and an overlay of
actual GBIF occurrence points on the map. Implementing the toggle was mechanical.
Implementing the occurrence overlay led to noticing the displayed point count looked odd,
which led to checking the raw data directly: **`feature_table_presence.csv`'s `season`
column was 100% "winter" across all 28,104 rows.** Tracing this back: 28,166 of 28,360
fetched presence records (and *all* 17,951 target-group background records) had event
dates in January. The year-only stratification chosen earlier (to keep the fetch to a
bounded sample of 20M+ matching records) was insufficient on its own — GBIF's search API
appears to return results in roughly chronological order *within* a year, so paginating
from offset 0 with a per-year cap captured almost exclusively the first few weeks of each
year, not a spread across it.

This is not a cosmetic bug. The model had trained on data that barely varied by season,
undermining the season toggle's entire premise, and **nothing about the training process
would have surfaced this** — the model trained without error, scored plausibly, and
produced a sensible-looking map regardless. It was found only by visualizing the raw
data on the map for an unrelated feature request. Fixed by stratifying the fetch by
(year, month) instead of year alone — 132 strata instead of 11 — and the entire
downstream pipeline (features, models, prediction grid, bias analysis, headline figure,
all four written deliverables) was regenerated and re-verified against the corrected
data. The bias-comparison *methodology* wasn't affected by this bug — it doesn't depend
on seasonal spread — but every specific number was, and **the corrected numbers show a
stronger bias effect than the buggy ones did**, not a weaker one (AUC gap widened from
0.080 to 0.166; `pct_urban`'s dominance in the naive model grew from 37.5% to 43.7%),
which is reassuring: it suggests the finding reflects the sampling-bias mechanism itself
rather than an artifact of the data-quality issue. One previously-written claim in the
write-up ("winter is more polarized than other seasons") was checked against the fresh
numbers rather than assumed to still hold, and turned out to be backwards with corrected
data — a reminder that a plausible-sounding narrative claim needs the same
re-verification as a number does when underlying data changes.

**A deprecated Plotly API silently produced a blank map**, caught by actually looking at
the running app rather than trusting that "no errors" meant "working." `px.density_mapbox`
(Plotly's older Mapbox-GL-based map trace) has been superseded by `px.density_map`
(MapLibre-based); with the installed Plotly version, the old trace produced no console
errors and no failed network requests — it just rendered nothing. Separately, once fixed,
the map colors turned out to be unstable across zoom levels: `density_map` (like its
predecessor) renders a *kernel-density estimate* with a screen-pixel radius, not a direct
per-point value mapping, so the same data visibly changes color balance depending on how
far zoomed in the viewer is — wrong chart type for data that's already a fixed grid with
one stable value per cell, not a point cloud needing density smoothing. Fixed by
switching to `scatter_map`, which maps each point's color directly and stably to its own
value.

**Adding the second species surfaced one real inefficiency, caught before it cost real
time.** The first draft of the multi-species prediction-grid build simply looped
`species x background-model` and called the existing per-bundle prediction function for
each combination — correct, but it silently recomputed the land-cover buffer sampling
(the pipeline's slowest step) once per combination, even though the grid's environmental
features don't depend on species or background model at all, only the trained model
applied to them does. Caught during code review before running it, not after a slow run —
`build_prediction_grid.py` was restructured to compute the feature-augmented grid once per
season and apply all four model bundles to that single feature set, cutting the redundant
work by 4x. `bias_analysis.py` similarly used to recompute both models' full prediction
surfaces from raw rasters; it now reads them from `prediction_grid.csv`, which
`build_prediction_grid.py` has already built.

## 8. Testing philosophy

19 automated tests (`pytest`), all in pure-logic modules: date-to-season mapping,
land-cover class collapsing, seasonal-composite averaging arithmetic (including the
nodata-overflow regression test from §7), and background-point generation bounds
checking. Deliberately **not** extended to the GBIF-fetching, raster-processing,
model-training, or Streamlit-app code — per the original design's own scope decision,
those are verified by actually running them and checking the output (row counts, value
ranges, visual inspection of the running app), which is what actually caught every bug
described in §7. Mocking an external API like GBIF or Planetary Computer for a 3-day
laptop-scale project would have added complexity without adding real confidence; running
the real pipeline against real data and checking the real numbers is what did.

## 9. Known limitations (honest account, not hidden)

- **Presence-only data, not presence-absence.** The stronger version of this analysis
  (eBird's checklists, inferring true absence and using effort covariates) was the
  original plan, reversed for timeline reasons (§5). Target-group background is the
  standard substitute, but it is a substitute.
- **Climate features are 1970-2000 normals**, not actual weather on any observation's
  date; land cover is a single year (2021) applied across a 2015-2025 observation window.
- **No spatial cross-validation** — the train/test split is random, not spatially
  blocked, so reported accuracy may be optimistic for geographically novel areas.
- **Target-group background isn't filtered to exclude Robin's own records** (GBIF's
  predicate syntax doesn't cleanly express this, and the literature doesn't require it
  given Robin is a small fraction of all Aves records).
- **Prediction grid resolution** (0.25°, ~25-28km) is coarser than the underlying climate
  rasters (2.5 arc-minutes, ~4.6km) — a deliberate laptop-tractability trade-off for the
  *rendered map* only; the actual training data uses full-resolution rasters.
- **The land-cover source is a substitute** (LCMAP, not NLCD) for reasons of live data
  availability, not choice (§7).

## 10. Current state and what's deferred

**Done**: all 13 originally-planned tasks, plus the app polish round (model toggle,
occurrence overlay, stable map colors, state outlines, point-count table, background-point
overlay), the full corrected-data re-run triggered by the January-bias bug, and a second
species (Dark-eyed Junco) added end-to-end -- data fetch, feature tables, four trained
models, prediction grid, bias analysis, and app wiring, all verified. All four required
deliverables are written from real, verified pipeline output. All 19 tests pass. Working
tree is clean; full history in git.

**Explicitly deferred, not forgotten**:
- Clickable map points linking to Google Earth / street-level imagery — the user asked
  for this "eventually," not now. Streamlit's `st.plotly_chart(..., on_select=...)`
  click-event API is the natural mechanism when this gets picked up.
- Mallard as a third species — the same config-driven architecture that made adding
  Dark-eyed Junco a data-pull-plus-config-entry (§5) applies unchanged.
- eBird effort-covariate bias correction, if data-access approval comes through outside
  the original timeline.
- Spatial cross-validation, hyperparameter tuning, SHAP explanations — all explicitly
  cut for the 3-day scope, not attempted and abandoned.

## 11. Where to look for more detail

| Document | What it's for |
|---|---|
| `docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md` | The frozen pre-implementation design, with the original rationale for each choice before implementation revised any of it |
| `docs/superpowers/plans/2026-08-04-bird-species-distribution.md` | The frozen implementation plan — task-by-task breakdown with real code |
| `docs/project_log.md` | The full, unabridged chronological log this document's §7 is condensed from — every bug, every number, every commit's reasoning, in the order it happened |
| `docs/model_method.md` | Deliverable 2: data, features, models, results |
| `docs/failure_analysis.md` | Deliverable 3: the three-pronged bias evidence and honest limitations, in full |
| `report/report.pdf` | Deliverable 4: the 5-page write-up, with schematic, results figures, methods and failure analysis |
| `README.md` | Quick setup and reproduction steps |
| This document | Everything above, synthesized into one place |
