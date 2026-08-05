# Project Log

Running record of decisions, justifications, deviations from plan, and results as the
project is built — updated continuously during implementation. The frozen design lives in
`docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md`; the frozen
implementation plan in `docs/superpowers/plans/2026-08-04-bird-species-distribution.md`.
This log exists because that's an entry point for the failure-analysis and model+method
deliverables — a decision made under time pressure is easy to forget the reasoning for by
the time the write-up gets drafted.

## Design decisions (brainstorming, pre-implementation)

- **Species & scope**: American Robin, continental US, for this pass. Mallard (aquatic)
  and Dark-eyed Junco (forest, strong seasonal migrant) planned as future species-toggle
  additions — species is a config parameter everywhere in the code so this is a data-pull
  + config-entry away, not a rewrite.
- **Toggle mechanism**: interactive web app with a map (Streamlit), not a config-only
  pipeline — explicitly what was wanted, confirmed before committing to the stack.
- **Data source, eBird → GBIF**: started on raw eBird (true presence/absence via complete
  checklists + effort covariates — the methodologically stronger option). Reversed after
  learning eBird's data-request approval takes up to 7 days, incompatible with a 3-day
  deadline. GBIF requires only an instant free account. Trade-off: presence-only data,
  compensated for via target-group background sampling rather than effort covariates.
- **Bias quantification method**: target-group background sampling (background/pseudo-
  absence points drawn from all bird observations in GBIF, not random points) — the
  presence-only-compatible substitute for eBird's effort-covariate approach. Centerpiece
  of the failure analysis: compare a model trained on naive random background against one
  trained on target-group background.
- **Season definition**: 4 fixed meteorological seasons (not species-specific
  breeding/non-breeding, not month-level) — simple enough for the brief's "non-specialist
  co-instructor" bar while still telling the migration story.
- **WorldClim monthly composites, not the 19 BIOCLIM variables**: BIOCLIM variables are
  annual summaries, constant year-round at a given location — they can't differentiate a
  season toggle. Fix: pull WorldClim's monthly tmin/tmax/precip layers and average the 3
  months per season into season-specific composites, so the same location gets genuinely
  different climate features depending on which season is selected.
- **BIO4 + BIO15 added** (user-requested addition to the design): these two BIOCLIM
  variables specifically measure temperature/precipitation *seasonality* (how much a
  site's climate swings across the year) — a static, complementary signal to the
  season-specific composites above, not a duplicate of them.
- **Model choice — Random Forest, not a neural network**: user's coursework emphasized
  neural nets, so this needed explicit justification, not just a default choice. Grounded
  in: (a) small tabular feature count (~11 features) where tree ensembles are known to
  match or beat neural nets (Grinsztajn et al. 2022), (b) ecological SDM convention (RF/
  boosted trees/MaxEnt are the field standard), (c) near-zero tuning burden vs. a 3-day
  clock. Backed with actual evidence, not just citation: `MLPClassifier` and
  `LogisticRegression` trained on the same data as empirical comparison baselines.
- **3-day timeline discovered late in brainstorming** — substantially rescoped the
  project: single species only this pass (was drifting toward building all 3 up front),
  precomputed prediction grid instead of live model inference in the app, no
  hyperparameter tuning / spatial CV / SHAP. User confirmed "you drive, I follow along"
  as the collaboration mode given the time pressure and being new to the tooling.
- **Branch strategy**: simple feature branch (`implement-species-distribution-model`),
  not master-direct or a full worktree — safety net for a solo sprint without the
  directory-switching overhead of a worktree, which would matter for large data downloads.

## Task-by-task execution log

### Task 1: Project scaffolding — done
Python 3.11 venv, dependencies installed cleanly (no GDAL build issues on this machine).
Added `pytest.ini` with `pythonpath = .` — not in the original plan, but pytest couldn't
find project-root modules from `tests/` without it (no `__init__.py` in `tests/`, so
pytest's default import-mode only adds `tests/` itself to `sys.path`). Standard, minimal
fix.

### Task 2: Season utility — done
Built as planned, TDD, 7/7 tests pass.

### Task 3: Land-cover utility — done, then revised (see Task 5)
Originally built against NLCD's Anderson Level II codes (16 classes) as planned. Revised
once Task 5 discovered NLCD wasn't actually accessible — see below.

### Task 4: GBIF download — in progress
GBIF credentials confirmed set.

**Bug caught before it could corrupt results**: `pygbif`'s actual `name_backbone()`
signature uses `scientificName`/`taxonRank`, not the `name`/`rank` the plan's code
assumed — first symptom was a `TypeError` from `requests`, easy to spot. Less obvious:
even after fixing the parameter names, hardcoding `taxonRank="species"` (copied from the
focal-species use case) silently broke the *target-group background* resolution — GBIF's
fuzzy matcher, forced to find a "species" named "Aves" (a class, not a species), returned
a garbage placeholder taxon ("Aved sp. -18", key 12213773, matchType `HIGHERRANK`) instead
of failing loudly. Caught only by manually inspecting the full response and comparing
forced-rank vs. auto-detected-rank output side by side. Had this shipped, the entire
target-group background download — the mechanism this whole project uses to quantify
sampling bias — would have queried the wrong taxon, likely returning near-zero or
irrelevant records. Fixed by dropping the hardcoded rank (auto-detection resolves both the
species and the class correctly) and added a defensive check that also rejects
`matchType == "HIGHERRANK"`, not just `"NONE"`, so a similar mismatch fails loudly instead
of silently in the future.
Response shape was also nested differently than assumed (`result["usage"]["key"]` /
`result["diagnostics"]["matchType"]`, not flat `usageKey`/`matchType`).

**Second deviation — abandoned the async download API entirely**: querying GBIF's
synchronous count endpoint (`occ.search(..., limit=0)`) with the actual filter set
revealed **20,196,079** matching Robin presence records and **889,007,476** matching Aves
records in the US, 2015-2025 — far beyond the "hundreds of thousands" assumed when the
spec chose `occ_download` over `occ_search` for volume reasons. Since the pipeline only
ever needed `MAX_PRESENCE_POINTS` (30,000) and `BACKGROUND_CAP` (20,000) of these, the
planned approach (download everything via `occ_download`, subsample locally) would have
meant pulling millions of rows to keep tens of thousands — a poor use of a 3-day budget,
independent of the `occ_download` 401 error hit in testing (root cause not pursued once
this was clear). Switched to `occ.search()` with **year-stratified pagination**: loop over
each year 2015-2025, pull an even share of the target count per year, rather than taking
GBIF's default-sorted first N results from the full set (which could otherwise cluster on
whatever GBIF's internal sort order happens to correlate with — e.g. a single bulk import
— rather than being temporally representative). Bonus: `occ.search()` needs no GBIF
credentials at all (only the export/download endpoint does), so the account setup, while
still worth having, is no longer actually load-bearing for this step.

**GBIF API flakiness encountered during testing**: intermittent 503 "Backend fetch
failed" errors, inconsistent across otherwise-identical requests (including on the plain
count query with no filters at all) — genuine transient server-side issues, not a bug in
the request construction. `fetch_gbif.py` wraps every search call in retry-with-
exponential-backoff (up to 6 attempts) to ride this out rather than fail the whole fetch
on one bad request.

**Results**: fetch completed cleanly, every year hit its full per-year quota (no year came
up short, so the retry logic successfully rode out the API flakiness rather than silently
under-filling). 28,360 presence rows (30,000 target; shortfall is the coordinate-
uncertainty filter, not fetch failures) and 17,951 target-group background rows (20,000
target), zero nulls in either, dates spanning 2015-01-01 to 2025-02 (2025 is partial —
real-world GBIF indexing lag, not a bug). Note: `country=US` in the query includes all US
territory, not just the continental US — checked the fetched coordinates and only 27 of
28,360 presence rows (0.1%) fall outside the CONUS bounding box (Alaska, presumably).
Negligible, and LCMAP's land-cover raster has no data outside CONUS anyway, so these rows
will be dropped naturally by the existing NaN-feature filter in Task 7 rather than needing
a dedicated bounding-box filter at fetch time.

### Task 5: WorldClim + land-cover download — significant deviation from plan

**WorldClim**: worked exactly as planned. The direct-download URL pattern
(`https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_{res}_{var}.zip`) verified
during brainstorming turned out to be accurate.

**Land cover — NLCD was not actually accessible**: the plan assumed a plain `nlcd`
collection on Microsoft Planetary Computer (verified only by web search during
brainstorming, not by querying the live API). Querying the live catalog during
implementation found no such collection among all 135 available. Three alternatives were
identified:
1. `usgs-lcmap-conus-v13` on the same Planetary Computer catalog — USGS's newer product,
   literally trained from NLCD's own classes, so methodologically close to the original
   intent.
2. Direct NLCD via AWS S3 (`s3://usgs-landcover/...`) — confirmed to exist, but
   "requester pays": needs the user's own AWS credentials and incurs a real (small)
   charge. Not something to set up without the user's explicit involvement, same
   category as the GBIF account.
3. ESA WorldCover on Planetary Computer — confirmed present in the catalog, different
   (global, non-NLCD-derived) classification scheme.

User chose to retry LCMAP first (with automatic fallback to WorldCover only if it failed
again, to avoid a second round-trip). Initial attempts hit a Planetary Computer rate limit
and then a couple of long hangs (~1-2 minutes) on `search.items()` calls — these turned
out to be transient, not a fundamental block; a background-task retry succeeded cleanly,
and a subsequent bbox-filtered query ran fast. **Decision: stuck with LCMAP**, did not
need to fall back to WorldCover.

**LCMAP technical details that shaped the implementation**:
- CONUS is covered by 422 separate tiles in this collection, not one mosaic — required
  `odc-stac` (added as a new dependency, not in the original requirements.txt) to load and
  mosaic tiles into one array rather than the single-`rioxarray.open_rasterio()` call the
  plan assumed for NLCD.
- All 422 tiles share the same nominal per-year `datetime` (confirmed via a small-scale
  test before committing to the full download) — odc-stac's default time-based grouping
  therefore merges them into a single time slice automatically; no manual multi-tile
  merge logic was needed.
- `lcpri` (Primary Land Cover) band, nodata=0, valid classes 1-8 (uint8) — confirmed
  nodata is numerically lower than every valid class, so mosaicking overlapping tile edges
  via a `max()` reduction is correct (real data always wins over nodata gaps).
- Downsampled from LCMAP's native 30m to 100m during the mosaic load (`resampling=
  "nearest"`, required for categorical data — bilinear or other continuous resampling
  would corrupt class codes). 100m is still far finer than the 1km land-cover buffers it
  feeds into, and keeps the CONUS mosaic laptop-tractable.

**Classification scheme changed** (cascading edit to already-committed Task 3 code):
LCMAP's Primary Land Cover uses an Anderson Level 1-equivalent 8-class scheme, not NLCD's
16-21 Level II classes. `landcover_utils.py` was revised: 1=Developed→urban,
2=Cropland→agriculture, 3=Grass/Shrub→grassland_shrub, 4=Tree Cover→forest,
5=Wetland→wetland, 6=Water→water, 7=Ice/Snow and 8=Barren→"other" (unmapped, same as
NLCD's barren-land handling). The 6 collapsed output groups (`pct_forest`, `pct_wetland`,
etc.) are unchanged — only the *input* code scheme changed, so nothing downstream of
Task 3 needed to change. Tests updated and re-verified (7/7 pass) before re-committing.

**Verification**: mosaic covers the full CONUS bbox at 100m, ~52% nodata — matches the
expected ratio of CONUS's actual landmass to its own lon/lat bounding rectangle (the rest
is ocean/Canada/Mexico/Great Lakes, not a mosaicking bug). Class distribution among valid
pixels (35% grass/shrub, 26% forest, 24% cropland, 5% water, 4% urban) lines up with known
CONUS land-use figures — good sign the mosaic and class mapping are both correct.

**Worth citing in the failure analysis**: this is itself a real, honest example of the
citizen-science-adjacent tooling landscape shifting under a project — the specific dataset
named in the original assignment brief (NLCD) turned out not to be reachable through the
access path that was planned, and the actual substitute (LCMAP) is trained *from* NLCD but
is not NLCD. Worth one sentence rather than presenting the land-cover feature as if NLCD
were used unmodified.

### Task 6: Naive random background generation — done
Built as planned, TDD, 3/3 tests pass. 20,000 points × 4 seasons = 80,000 rows generated.

### Task 7: Feature engineering pipeline — in progress

**Bug on first real run**: `compute_landcover_pct` crashed with `ValueError: width and
height must be > 0` inside `geometry_mask`. Root cause: the pre-read check
(`window.width <= 0 or window.height <= 0`) validates the *nominal* pixel window computed
from coordinate math, but doesn't guarantee that window actually overlaps the raster's
real extent. For a point whose 1km buffer falls partly or fully outside the raster (the 27
Alaska presence records against LCMAP's CONUS-only coverage, found while verifying the
GBIF fetch — see Task 4), a non-boundless `read()` silently truncates to the actual
overlapping region, which can be zero-sized, and `geometry_mask` then fails on that empty
shape. Fixed by reading with `boundless=True, fill_value=nodata` — guarantees the returned
array always matches the nominal window shape, with the out-of-bounds portion correctly
treated as nodata (excluded from the percentage calculation) rather than crashing or
silently truncating. Existing synthetic-raster test still passes unaffected (it exercises
`build_seasonal_composites`, not this function).

**Second bug, more serious — silent nodata corruption in the seasonal composite itself**:
the re-run's warnings included `RuntimeWarning: overflow encountered in reduce` during
`build_seasonal_composites`. Investigated rather than ignored: WorldClim's nodata sentinel
is -3.4e38 (float32's near-minimum). `np.mean(arrays, axis=0)` sums the 3 months first,
then divides — summing 2-3 such sentinels overflows float32's range, producing `-inf`
rather than a value that still equals the declared nodata (-3.4e38). Confirmed by
inspecting the resulting raster directly: 0 pixels exactly matched the declared nodata
value, but 24,792,188 were `-inf` — the same count as WorldClim's actual nodata pixels.
Since `sample_points()` identifies missing data via `value == nodata`, this would have
**silently** treated every nodata pixel as valid data with value `-inf` — no crash, no
warning downstream, just wrong (and wildly out-of-range) climate features for any point
near a nodata region. Fixed by masking out nodata before summing (average over only the
valid months per pixel, and explicitly write back the nodata sentinel where zero months
were valid) rather than including sentinels in the arithmetic. Added a dedicated
regression test (`test_seasonal_composite_handles_nodata_without_overflow`) covering
always-valid, always-nodata, and partially-nodata pixels — the previous test only covered
the all-valid case and would not have caught this. Both tests pass with the fix.

Caught the stale pre-fix composite files (written by a background run that was mid-flight
when this fix landed) by checking the actual raster contents rather than assuming a
completed background task meant correct output — killed that run and re-generated.

**Final run — verified clean**: re-ran with both fixes (redirecting to a log file with an
explicit `EXIT_CODE:` echo this time, after the earlier pipe-through-`grep` run gave a
misleading exit code). `EXIT_CODE: 0`. All three feature tables pass verification: zero
NaN in `FEATURE_COLS`, seasons restricted to the valid set, no `-inf` artifacts anywhere in
the value ranges (confirming the nodata fix held at full scale, not just in the synthetic
test). Row counts: presence 28,104 (256 dropped, 0.9%), target-group background 16,500
(1,451 dropped, 8.1%), naive background 43,396 (36,604 dropped, 45.75%) — the naive
background's much higher drop rate is expected, not a bug: those points are uniform-random
within the CONUS *bounding rectangle*, ~44% of which isn't actual CONUS land (ocean/Canada/
Mexico), matching the same ratio already confirmed when verifying the land-cover raster in
Task 5. Value ranges all physically plausible (temps in a reasonable Celsius range for US
seasons, precip 0-472mm, land-cover percentages bounded in [0,1]).

### Task 8: Model training — done, and the headline result

Ran cleanly on the first real attempt (no bugs) — `train_model.py` was pre-written while
Task 7 ran, per the plan's own note about working ahead during I/O-bound steps.

**Results:**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Model A — RF, naive background | 0.993 | 0.988 |
| Model B — RF, target-group background | 0.913 | 0.940 |
| Logistic Regression, target-group background | 0.731 | 0.773 |
| MLP, target-group background | 0.798 | 0.842 |

**This is the headline finding, not just a metrics table.** Model A's near-perfect
separability (0.993 AUC) is the textbook signature of sampling bias inflating apparent
performance: naive random background is trivially easy to distinguish from real
observations using human-accessibility cues (proximity to roads/cities/parks) rather than
genuine habitat preference, because citizen-science presence points cluster wherever
birders go and random points don't. Target-group background removes that shortcut — both
classes now share similar accessibility bias — so Model B's lower AUC (0.913) reflects a
harder, more honest task: separating robin-specific habitat signal from general birder
effort, rather than separating "populated" from "random." The drop from 0.993 to 0.913 is
itself a *quantified* measure of how much of the naive model's apparent skill was an
artifact of where birders go rather than where robins are — exactly the brief's "most
important lesson," expressed as a number rather than an assertion. Feature-importance and
predicted-map comparison (Task 10) will show *which* variables account for the gap.

Also gives real evidence for the Random-Forest-not-neural-net justification: RF clearly
outperforms both Logistic Regression (0.731) and MLP (0.798) on this feature set, backing
the model+method doc's justification with numbers rather than citation alone.

### Task 9: Prediction grid — done, first real run clean

`build_prediction_grid.py` ran without needing fixes (built on top of the already-debugged
`attach_features`/`build_features` code, so the earlier boundless-read and nodata fixes
carried over for free). 53,540 rows across 4 seasons (13,385 each — consistent point
counts per season, a good sign of no season-specific data gaps). All predicted_suitability
values in [0,1] as expected.

**Worth noting for the write-up**: winter has both the widest spread (min 0.007, max
0.995) and the highest mean predicted suitability (0.618) of any season, versus ~0.52-0.55
for spring/summer/fall. Plausible ecological read: Robins are known to concentrate in
specific wintering areas rather than spreading evenly across their (much larger) breeding
range, which would show up as exactly this kind of sharper, more polarized suitability
surface. A concrete, interpretable example of the season toggle actually doing something
meaningful — worth a sentence in the write-up and a good moment in the talk.

### Task 10: Bias analysis — done, this is the project's central result

Ran cleanly, no bugs (built on already-debugged code, same as Task 9).

**Feature importance, naive vs. target-group background:**

| feature | Model A (naive) | Model B (target-group) |
|---|---|---|
| pct_urban | **0.375** | **0.099** |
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

`pct_urban` accounts for **37.5%** of Model A's total feature importance — nearly 4x any
other single feature — and collapses to 9.9% (roughly tied for third) in Model B. This is
the sampling bias mechanism made concrete and quantified: naive random background rarely
lands in a city, so the naive model can separate presence from background almost entirely
by learning "is this near a city," which reflects *where birders carry a phone*, not robin
ecology. Once background is drawn from the same birder-effort surface as the presence
points (target-group background), that shortcut disappears, and importance redistributes
across climate variables and multiple land-cover types — forest, wetland, agriculture,
water, grassland/shrub all become meaningfully more important (roughly doubling each) —
a far more ecologically plausible picture of what actually predicts robin presence.

**Predicted-surface comparison**: correlation between A's and B's predicted suitability
maps across the full 53,540-point grid is only **0.434**, with a **mean absolute
difference of 0.493** on a 0-1 scale — the two models substantively disagree about where
robins are likely to be, not just at the margins. Combined with Task 8's AUC gap
(0.993 -> 0.913) and this importance collapse, all three lines of evidence tell the same
story from different angles: naive background systematically overstates human-accessibility
signal at the expense of genuine habitat signal. This is the failure analysis's centerpiece
finding — the brief's "most important lesson," now with three independent, quantified
angles on it rather than one metric.

### Task 11: Streamlit app — done, one bug found via visual verification

Per the plan's own scope note, this task has no automated tests — verified by actually
running the app and looking at it (`preview_start` / browser tools), not by assumption.
Good thing: the app rendered dropdowns, title, and the feature-importance table correctly
on first load, but the **map itself was blank** — only the color legend showed, no base
map, no data.

**Root cause**: `px.density_mapbox` (used in the original code) is Plotly's older
Mapbox-GL-based map trace, deprecated in recent Plotly versions in favor of
`px.density_map` (MapLibre-based). With plotly 6.9.0 installed, `density_mapbox` produced
no console errors and no failed network requests — it just silently rendered nothing.
Fixed by switching to `px.density_map` (`map_style` param instead of `mapbox_style`,
otherwise identical call signature).

**Second issue, environmental not code**: `preview_start`'s managed server showed as
running but never actually bound to port 8501 (curl connection-refused, near-zero CPU
time) — looked stuck at startup. Running `streamlit run app.py` directly worked
immediately. Likely something about how the preview wrapper's disclaimer/helper process
interacts with Streamlit's startup in this environment; not investigated further since
running it directly was a reliable workaround. Separately, an old browser tab held a stale
WebSocket connection across two process restarts, which produced confusing "mapbox
deprecated" warnings that turned out to be a cached/stale page, not the actual fix failing
to apply — resolved by opening a genuinely fresh tab against a freshly-started process
rather than reusing either.

**Verified working**: species dropdown shows "American Robin" (single entry, confirming
the config-driven extension point), season dropdown has all 4 seasons, and — checked by
actually switching Winter to Summer, not assumed — the title *and* the rendered map both
update: Summer shows visibly more green/teal spread through the western mountain region
compared to Winter's more uniform high-suitability yellow across most of CONUS, a
plausible breeding-vs-wintering-ground climate difference. Feature-importance panel
populates with the same top-5 features from Task 10's output.

### Task 12-13: README and written deliverables — done

README, `docs/model_method.md`, `docs/failure_analysis.md`, `writeup.md`, and
`talk_outline.md` all written from the actual pipeline outputs (`models/model_comparison.csv`,
`outputs/feature_importance_comparison.csv`, `outputs/bias_comparison_summary.md`), not
placeholder structure. Also generated `outputs/headline_figure_bias_comparison.png` — a
side-by-side winter suitability map for Model A vs. Model B — since a described-but-not-
shown "headline figure" would undersell the actual finding. It came out unexpectedly
clean: Model A visibly shows bright suitability spikes concentrated in isolated points
against an otherwise dark map (the urban-proximity shortcut, literally visible), while
Model B shows a smooth, ecologically coherent gradient — higher in the well-watered
East/Midwest, tapering off toward the arid Southwest/Mountain West, matching known Robin
range patterns. The clearest single artifact this project produced for explaining the
bias-correction result to a non-specialist.

### Post-completion: Streamlit app polish (user-requested)

Three issues raised after the initial build: (1) heatmap colors unstable across zoom
levels — zoomed out enough to see the whole country, everything looked yellow (suitability
~1); (2) no state outlines; (3) eventually, clickable points linking to Google Earth
(explicitly deferred by the user — not built now).

**Root cause of (1)**: `density_map` (and its predecessor `density_mapbox`) renders a
*kernel-density estimate* with `radius` in screen pixels, not a direct per-point value
mapping. At low zoom, many grid points fall within one pixel's kernel and their
z-values accumulate/blend, saturating the color toward the top of the scale regardless of
what any individual point's actual value is. Since the data here is already a fixed
0.25° grid with one stable value per cell, a density estimate was the wrong chart type
for this data in the first place — not a tunable parameter, a wrong-tool problem. Fixed
by switching to `scatter_map`, which maps each point's color directly and stably to its
own value, independent of zoom or how many neighbors are visible. Verified by testing
multiple zoom levels in both directions (3 clicks out, 3+ clicks in from the default) and
confirming the color pattern's texture stays consistent rather than washing toward yellow.
Trade-off worth naming: at very high zoom, gaps between the fixed 0.25° grid points will
become visible as discrete dots rather than a continuous surface — inherent to
scatter-based rendering of a fixed grid, not fixable without a true raster overlay.

**(2) State outlines**: added a `us-states.geojson` (50 states + DC + PR) as a
`map.layers` line overlay. Fetched once via a new `download_us_states_geojson()` in
`fetch_environmental.py`, consistent with the pipeline's existing "fetch scripts
committed, fetched data gitignored" pattern — kept separate from the main environmental
fetch since it's static display/reference data, not a modeling input.

**(3) Clickable points -> Google Earth**: not built, per explicit "eventually" framing.
Noted here so it isn't lost: Streamlit's `st.plotly_chart(..., on_select=...)` click-event
API is the natural mechanism when this gets picked up.

### Post-completion: model toggle + occurrence overlay surfaced a real data bug

User requested two more app features: a naive-vs-target-group model toggle, and an overlay
of actual occurrence points. Implementing the toggle was mechanical (regenerate the
prediction grid for both model bundles, add a `model` column, add a sidebar radio).
Implementing the occurrence overlay **surfaced a serious pre-existing bug** that neither
the metrics nor the earlier verification steps had caught.

**The bug**: checking the occurrence-point legend count against expectations, then
checking directly — `feature_table_presence.csv`'s `season` column is **100% "winter"**
across all 28,104 rows. Traced to the raw fetch: 28,166 of 28,360 fetched presence records
(and, worse, all 17,951 target-group background records) have event dates in January, with
the rest of the year essentially unrepresented. Year-only stratification (Task 4's
original fix for the "20M+ records, only need 30K" volume problem) turned out to be
insufficient on its own — GBIF's search API appears to return results in roughly
chronological order within a year, so paginating from offset 0 with a per-year cap
captured almost exclusively the first few weeks of each year, not a spread across it.

**Why this matters more than a cosmetic issue**: the whole point of the season toggle is
letting the model learn season-specific habitat association from real seasonal presence
data. With training data collapsed to essentially one season, the model could only have
been extrapolating its winter-learned climate-response function to other seasons' climate
*values*, not learning genuine seasonal differences in habitat preference — a materially
weaker claim than what the write-up and failure analysis currently assert.

**Fix**: stratify by (year, month) instead of year alone — 132 strata instead of 11,
verified the `month` search parameter filters correctly before rewriting. Re-fetching now;
the entire downstream pipeline (features, models, prediction grid, bias analysis, headline
figure, and all four written deliverables) needs to be regenerated and re-verified against
the corrected data, since the previously-reported numbers (0.993 vs 0.913 AUC, 37.5% vs
9.9% pct_urban importance, etc.) were computed on data that barely varied by season. The
core bias-comparison *methodology* isn't affected by this bug — it doesn't depend on
seasonal spread — but the exact numbers may shift and need re-verification rather than
being assumed to carry over.

**Caught by**: implementing a feature that visualizes the raw data on the map, not by any
automated check — a concrete case for why the user's occurrence-point request was a good
idea independent of its own stated purpose.

**Downstream re-run, complete**:
- Re-fetched presence (26,858 rows) and target-group background (17,869 rows) with the
  (year, month)-stratified fetch — verified evenly spread across all 12 months
  (~2200-2300/month presence, ~1460-1530/month background).
- Rebuilt feature tables: presence 26,638 rows now genuinely balanced across all 4 seasons
  (6558-6755 each), target-group background 16,865 rows likewise balanced (4152-4246
  each) — confirms the fix actually reached the training data, not just the raw fetch.
- Retrained all 4 models. **The bias gap widened with correct data, it didn't shrink**:
  Model A (naive) 0.987 ROC-AUC / 0.984 PR-AUC, Model B (target-group) 0.821 / 0.849 — a
  0.166 AUC gap, versus 0.080 on the previous January-only data. Reasonable explanation:
  the earlier near-single-season data gave the naive model less varied "real" signal to
  separate from background across the board, whereas properly seasonal data gives the
  urban-proximity shortcut even more room to dominate Model A while Model B is stuck doing
  the harder, more honest job across genuinely diverse conditions. LogReg (0.668) and MLP
  (0.722) both also dropped somewhat — plausibly the same effect: a harder, more realistic
  problem across all four seasons rather than one collapsed one.
- Rebuilt prediction grid (both models, 107,080 rows) and bias analysis: `pct_urban`
  importance in Model A is now **43.7%** (up from 37.5% on the buggy data — the effect
  got *stronger* with correct data, not weaker), collapsing to 11.0% in Model B; map
  correlation dropped to **0.244** (from 0.434); Model A's mean predicted suitability
  across the whole grid is only ~0.13 versus Model B's ~0.57.
- Regenerated the headline figure and rewrote all four written deliverables
  (model+method, failure analysis, write-up, talk outline) plus README with the corrected
  numbers. Caught and fixed a carried-forward error in the process: the write-up's
  seasonal-pattern claim ("winter is more polarized/concentrated") was checked against
  the new prediction grid rather than assumed to still hold, and turned out to be
  backwards — with corrected data, winter now shows the *highest mean but lowest
  variability* (broadly, evenly suitable), and summer the *lowest mean but highest
  variability* (sharply polarized) — the opposite emphasis. A good reminder that a
  correct-sounding narrative claim from earlier in a project needs the same
  re-verification as a number when the underlying data changes.
- Re-verified the app live (fresh Streamlit process + fresh browser tab) against the
  corrected pipeline: sidebar feature-importance table now shows `bio4_temp_seasonality`
  and `pct_urban` at the top for Model B, matching the updated docs; occurrence-point
  legend for Winter reads "Actual occurrences (6558)", matching the verified season-filtered
  count exactly (previously would have shown ~28,104, the old all-seasons-collapsed-to-
  winter total). Tested the model toggle by switching to Naive background live: title and
  feature-importance panel both updated correctly (`pct_urban` jumps to the top), and the
  resulting map is strikingly illustrative on its own — overwhelmingly dark/low-suitability
  except for bright localized spikes that visibly co-locate with the dense red
  occurrence-point clusters (i.e. cities/accessible areas), a clean visual of the
  urban-accessibility-shortcut story that the numbers alone don't fully convey.

**Final state**: all 19 automated tests pass (`pytest`). All 13 plan tasks complete. The
task-tracking system was reset partway through (likely a context-compaction side effect on
this long session) but the actual project state — files, git history, this log — was
unaffected; the tracker was rebuilt from the real state rather than guessed.

### Post-completion: single consolidated project reference

User requested one file synthesizing the whole project — decisions, progression,
justifications — readable end to end by anyone with no prior context. Written as
`PROJECT_OVERVIEW.md` at the repo root (README stays focused on quick setup/reproduction;
this document is condensed from the spec, plan, this log, and the four deliverables into
one coherent narrative rather than a link list). README updated with a pointer to it as
the recommended starting point for new readers.

### Post-completion: documentation completeness check

User asked to verify the `.md` deliverables were complete. `docs/model_method.md` had
Model B's feature importance table but not Model A's (naive background), even though the
prose explicitly says "Contrast with Model A below" — a dangling reference. The numbers
existed in `outputs/feature_importance_comparison.csv` already; added the missing table
(pct_urban 43.7%, next-highest bio15_precip_seasonality 8.6% — nearly 5x gap, the same
imbalance already described in `failure_analysis.md`, just missing from this one file).
No other deliverable had a similar gap on inspection.

### Post-completion: occurrence counts by season + background-point visualization

Two more app additions, both requested together:

1. **"Point counts by season" sidebar table** — Season / Occurrences / Naive BG / Target
   BG counts for all four seasons, read directly from the three feature tables. Makes the
   balance claims in `model_method.md` (6,558-6,755 presence per season, etc.) visible and
   checkable inside the app itself, not just in prose.
2. **Background-point overlay toggle** — a checkbox (default off, to keep the default view
   uncluttered) that plots the currently-selected background model's actual points
   (small, semi-transparent white markers) on top of the suitability heatmap, alongside the
   existing occurrence-point overlay. Label and underlying data source both follow the
   existing Background model radio, so switching between naive/target-group while the
   toggle is on updates the overlay to match — this is the direct visual complement to the
   "target-group background approximates birder effort" claim that's otherwise only
   argued in text.

**Verified live**: point-counts table renders exact values matching the feature tables
(spot-checked via the browser's accessibility tree, not just visually). Background-point
overlay confirmed for target-group (legend correctly reads "Background points, Target-group
background (4152)" for Winter, points visible scattered under the heatmap). Switching the
Background model radio to Naive random background correctly changed the map title, the
top-drivers table (pct_urban back to #1, matching Model A), and the checkbox's own label
text to "(Naive random background)".

**Bug found while testing, not code — a rendering quirk**: switching the Background model
radio produced a blank/white map (no heatmap dots, though the red occurrence points and
legend still showed) until any map interaction — panning, zooming, or the modebar's Reset
view button — forced a redraw, after which the correct naive-model heatmap appeared
(overwhelmingly low-suitability/dark, consistent with Model A's known urban-shortcut
behavior). Confirmed via the browser console and by inspecting the live Plotly figure's
trace data directly (`document.querySelector('.js-plotly-plot').data`) that the
suitability trace's lat/lon/color arrays were fully present and correct the whole time —
this is a client-side MapLibre GL paint timing issue tied to Streamlit swapping the
figure's data on rerun, not a data or app-logic bug. Not fixed (would require digging into
Plotly's map-canvas internals for a cosmetic, self-resolving issue); noting it here so it
isn't mistaken for a real bug if seen again. Did not encounter this on initial page load
or on season changes, only on switching the Background model.

### Post-completion: second species (Dark-eyed Junco) added end-to-end

User's request: "add dark eyed junco to the project and app," then "push a final update to
relevant files." Dark-eyed Junco was one of the two species named at the very start of the
project (alongside Mallard) as a future toggle target, explicitly scoped out of the
original 3-day build (§5/§10 of `PROJECT_OVERVIEW.md`). This is that deferred work.

**Why this wasn't just "fetch more data and retrain"**: every pipeline script's `__main__`
block hardcoded single-species file paths (`data/raw/gbif_presence.csv`,
`models/model_a_rf_naive.joblib`, etc.) even though `config.py`'s `SPECIES` dict was
already structured as a registry. Doing this properly meant generalizing every stage to
loop over `SPECIES`, not bolting a second data pull onto paths that assumed one species —
the whole point of having kept `SPECIES` as a dict from the start.

**Approach, stage by stage**:
- `config.py`: added `dark_eyed_junco` (*Junco hyemalis*) to `SPECIES`. Taxon key resolved
  cleanly via `resolve_taxon_key` before committing to the full run.
- Renamed existing Robin outputs to an `_american_robin` suffix (raw presence, feature
  table, all four model `.joblib` files, feature-importance CSV, bias-summary md) to
  establish the naming convention the generalized scripts now use. Background data (naive
  random + target-group Aves) is **not** species-specific — same points, same
  environmental features, reused unchanged for every species — so those files were left
  as-is, no rename, no recomputation.
- `fetch_gbif.py`: presence fetch now loops `SPECIES`, skipping a species whose raw CSV
  already exists (so re-running doesn't re-fetch Robin). Target-group background fetch is
  hoisted out of the loop entirely and only runs if missing.
- `build_features.py`: presence feature-table building loops `SPECIES`
  (species-suffixed output); background feature tables stay a single shared build, as
  before.
- `train_model.py`: trains Model A/B + LogReg/MLP per species, species-suffixed `.joblib`
  files; `model_comparison.csv` gained a `species` column instead of being overwritten per
  run.
- `build_prediction_grid.py`: **restructured, not just parameterized**. A naive loop over
  `species x background-model` would call the existing per-bundle prediction function 4
  times (2 species x 2 models), each time recomputing the land-cover buffer sampling
  (the slowest step) against the *same* grid — the grid's environmental features don't
  depend on species or background model, only the trained model applied to them does.
  Added `build_feature_grid()` (computes the feature-augmented grid once per season) and
  `predict_from_feature_grid()` (cheap `predict_proba` against that precomputed feature
  set), so the expensive part runs once and all four model combinations reuse it —
  caught and fixed during code-writing, before ever running the slower version.
  `prediction_grid.csv` gained a `species` column alongside the existing `model` column.
- `bias_analysis.py`: feature-importance comparison now loops per species
  (species-suffixed output files). More importantly, it no longer recomputes prediction
  surfaces from raw rasters at all — it reads `pred_a`/`pred_b` as filtered slices of the
  already-built `prediction_grid.csv`, since `build_prediction_grid.py` now runs first in
  the pipeline and has already computed exactly this. Removes a second redundant round of
  land-cover sampling on top of the one already avoided above.
- `app.py`: the Species selectbox existed from the original build but was decorative —
  every data load below it used a hardcoded Robin-only path. Wired it to actually select
  the presence feature table, model bundle, prediction-grid subset, and feature-importance
  file per species. Background-point counts intentionally stay species-independent (added
  a one-line caption in the app explaining why, since it's not obvious from the table
  alone that "Naive BG"/"Target BG" don't change when Species changes).

**Run and verified**: GBIF fetch (26,845 raw records, clean 2,724/year even split),
feature build (26,412 rows retained, 433 dropped to ocean/no-data — consistent with
Robin's 220/26,858 drop rate), training (all 4 models per species), prediction grid
(214,160 total rows, verified even 53,540-row counts across all 4 species x model
combinations), bias analysis. Robin's re-generated outputs were diffed against the
pre-existing committed files and are **byte-identical** except for an intentional title
change (species name added to the bias-summary header) — confirms the whole
generalization was a refactor, not a behavior change, for the species that already existed.

**Result, briefly** (full numbers in `docs/model_method.md`): Junco shows the same
naive-background `pct_urban` shortcut Robin does, but weaker (29.0% vs. 43.7% importance,
0.333 vs. 0.244 naive/target-group map correlation) — consistent with Junco being a more
forest/temperature-associated species and less tied to human-accessible habitat than
Robin. This is a useful result independent of "the toggle works": it's evidence the
bias-comparison methodology is measuring an ecologically real, species-dependent effect
rather than a fixed artifact of the pipeline, since a pure artifact would look the same
regardless of which species' presence data went in.

**App verification**: species dropdown (a Streamlit/BaseWeb searchable combobox) required
the same synthetic-event workaround as the earlier checkbox/radio issues to drive via
browser automation — plain `computer` clicks and even keyboard arrow+Enter didn't register
a selection, but dispatching a full `pointerdown`/`mousedown`/`pointerup`/`mouseup`/`click`
sequence directly on the option element did. Confirmed switching to Dark-eyed Junco
updates the map title, the suitability heatmap (after the pre-existing MapLibre redraw
quirk above), the top-drivers table (correctly shows `seasonal_tmin`/`pct_forest` leading
instead of Robin's `bio4_temp_seasonality`/`pct_urban`), and the point-count table
(6,438/6,593/6,684/6,697 by season, summing to the exact 26,412-row feature table) — while
background counts correctly stayed unchanged from the Robin view.

No git remote is configured for this repository, so "push a final update" is being
delivered as a final local commit rather than an actual `git push`.
