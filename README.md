# Where Do the Birds Go? — Species Distribution Model

Predicts species presence across the continental US from seasonal climate and land-cover
variables, and quantifies how citizen-science sampling bias affects the result. Two
species are modeled — American Robin (*Turdus migratorius*) and Dark-eyed Junco (*Junco
hyemalis*), toggleable in the app — with American Robin as the primary/headline example:
its naive-background model's feature importance is dominated by proximity to urban areas
(43.7%), which collapses to 11.0% once background points are drawn from the same
birder-effort surface as the presence data (target-group background). Dark-eyed Junco, a
more forest-associated species, shows the same effect at a smaller magnitude (29.0% ->
8.8%). That second species is the point: it was run through identical code to test whether
the bias is real ecology or an artifact of the pipeline. A code artifact would have
produced the same number twice. See `docs/model_method.md` for both species' full numbers,
`docs/failure_analysis.md` for the Robin result in depth, and `report/report.pdf` for the
self-contained write-up.

**New to this project? Start with [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md)** — a
single self-contained document covering what this is, every design decision and its
justification, the full implementation journey (including bugs found and fixed), the
results in depth, and where everything else lives.

Full design: [`docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md`](docs/superpowers/specs/2026-08-04-bird-species-distribution-design.md).
Implementation plan: [`docs/superpowers/plans/2026-08-04-bird-species-distribution.md`](docs/superpowers/plans/2026-08-04-bird-species-distribution.md).
Running decision log (what changed during implementation and why): [`docs/project_log.md`](docs/project_log.md).

## Setup

1. Python 3.11+. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. No account/credential setup is required to reproduce the pipeline. (A GBIF account
   was set up during development for the originally-planned bulk-download API, but the
   pipeline was switched to GBIF's public search API — see `docs/project_log.md`, Task 4
   — which needs no login.)

## Reproducing the headline figure

Run in order (each script reads the previous stage's output from `data/`):

```bash
python fetch_gbif.py            # GBIF presence + target-group background (year+month-stratified search)
python fetch_environmental.py   # WorldClim monthly/bioclim + LCMAP land cover (via Planetary Computer)
python generate_background.py   # naive random background points
python build_features.py        # seasonal composites, land-cover buffers, feature tables
python train_model.py           # Random Forest (A/B) + LogReg/MLP comparison
python build_prediction_grid.py # CONUS prediction grid for the app
python bias_analysis.py         # naive vs. target-group background comparison -- the headline result
python make_report_figures.py   # report figures 1 and 2, drawn from the outputs above
streamlit run app.py            # interactive map -- the headline figure
```

Runtime on a laptop is roughly 1-2 hours end to end, dominated by the GBIF fetch
(rate-limited, ~15 min per species) and the 1 km land-cover buffer sampling in
`build_features.py` and `build_prediction_grid.py` (CPU-bound, ~20 min each). Nothing needs
a GPU. Downloads total ~2 GB (WorldClim monthly rasters plus the LCMAP CONUS mosaic) and are
cached, so re-running skips anything already on disk.

### Where the data comes from

| Source | What | How it is obtained |
|---|---|---|
| [GBIF](https://www.gbif.org) | Occurrence records for both species, plus all-Aves target-group background | `fetch_gbif.py`, public search API, no account needed |
| [WorldClim 2.1](https://www.worldclim.org) | Monthly tmin/tmax/precipitation + BIO4/BIO15 | `fetch_environmental.py`, direct download |
| [USGS LCMAP](https://www.usgs.gov/special-topics/lcmap) | Land cover, 2021 | `fetch_environmental.py`, via Microsoft Planetary Computer STAC |

### Main results

| Artifact | What it shows |
|---|---|
| `report/report.pdf` | The 5-page write-up: schematic, results, methods, failure analysis |
| `outputs/headline_figure_bias_comparison.png` | Predicted suitability under both background models |
| `outputs/figure2_main_results.png` | Feature-importance collapse and model comparison |
| `outputs/feature_importance_comparison_<species>.csv` | Per-feature importance, both models |
| `models/model_comparison.csv` | ROC-AUC / PR-AUC for all 4 models × 2 species |

Every script loops over every species in `config.py`'s `SPECIES` dict automatically
(currently American Robin and Dark-eyed Junco) and skips a species' data it detects is
already fetched/built, so adding a species is just adding a `SPECIES` entry and re-running
the pipeline.

`pytest` runs the pure-logic test suite (season/land-cover mapping, seasonal composite
arithmetic including nodata handling, background point generation).

## What changed from the original design

Two data sources originally planned turned out not to be reachable as expected once
implementation started, and were substituted with documented, working alternatives:

- **Land cover**: NLCD is not available as a plain collection on Microsoft Planetary
  Computer's live catalog. Substituted USGS LCMAP (`usgs-lcmap-conus-v13`), which uses an
  NLCD-derived 8-class scheme and required mosaicking ~422 CONUS tiles via `odc-stac`.
- **Occurrence data**: GBIF's async bulk-download API (originally planned) hit both
  volume problems (20M+ matching Robin records, 889M+ Aves records — far more than the
  ~30K/20K actually needed) and an auth error in testing. Switched to GBIF's synchronous
  search API with (year, month)-stratified pagination (year-only stratification was tried
  first and still collapsed to ~99% January — GBIF's search results come back in roughly
  chronological order within a year), which needs no account and pulls only the records
  actually used.

Full details, including four real bugs found and fixed during implementation (a boundless
raster-read crash, a silent nodata-overflow corruption, a GBIF fetch that initially
collapsed to ~99% January data, and a deprecated Plotly map component), are in
`docs/project_log.md`.

## Repository structure

- `config.py` — shared configuration (species registry, date ranges, feature list, paths)
- `season_utils.py`, `landcover_utils.py` — pure-logic utilities (tested)
- `fetch_gbif.py`, `fetch_environmental.py`, `generate_background.py` — data acquisition
- `build_features.py` — seasonal climate composites, land-cover buffers, feature tables
- `train_model.py` — Random Forest (naive vs. target-group background) + LogReg/MLP
- `build_prediction_grid.py`, `bias_analysis.py` — prediction grid (every species x
  background-model combination) and the bias comparison
- `make_report_figures.py` — report schematic and results figures, built from committed outputs
- `app.py` — Streamlit app (species, season, background-model and point-overlay toggles)
- `docs/model_method.md`, `docs/failure_analysis.md` — methods and limitations
- `report/report.pdf` — the 5-page write-up (schematic, results, methods, failure analysis)
