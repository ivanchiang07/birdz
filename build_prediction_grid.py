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


def build_feature_grid(grid_df: pd.DataFrame, seasonal_raster_paths: dict, bio_raster_paths: dict, nlcd_path: str) -> dict:
    """Feature-augmented grid per season. Environmental features don't depend on species,
    so this is computed once and reused for every species x background-model combination
    -- avoids redundantly recomputing the (slow) land-cover buffer sampling once per
    combination when building predictions for multiple species/models over the same grid."""
    season_features = {}
    for season in SEASONS:
        df = grid_df.copy()
        df["season"] = season
        df = attach_features(df, seasonal_raster_paths, bio_raster_paths, nlcd_path)
        season_features[season] = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    return season_features


def predict_from_feature_grid(model_bundle: dict, season_features: dict) -> pd.DataFrame:
    frames = []
    for season, df in season_features.items():
        X = df[model_bundle["feature_cols"]]
        if model_bundle["scaler"] is not None:
            X = model_bundle["scaler"].transform(X)
        out = df[["lon", "lat", "season"]].copy()
        out["predicted_suitability"] = model_bundle["model"].predict_proba(X)[:, 1]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def _default_raster_paths():
    from config import RAW_DIR, PROCESSED_DIR, WORLDCLIM_RESOLUTION, LANDCOVER_YEAR
    seasonal_paths = {
        (var, season): f"{PROCESSED_DIR}/seasonal_composites/{var}_{season}.tif"
        for var in ["tmin", "tmax", "prec"]
        for season in SEASONS
    }
    bio_paths = {
        "bio4": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_4.tif",
        "bio15": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_15.tif",
    }
    nlcd_path = f"{RAW_DIR}/landcover/landcover_conus_{LANDCOVER_YEAR}.tif"
    return seasonal_paths, bio_paths, nlcd_path


MODEL_BUNDLE_FILES = {
    "naive": "model_a_rf_naive",
    "target_group": "model_b_rf_targetgroup",
}


if __name__ == "__main__":
    from config import SPECIES, PROCESSED_DIR, MODELS_DIR

    seasonal_paths, bio_paths, nlcd_path = _default_raster_paths()
    grid = build_conus_grid()
    season_features = build_feature_grid(grid, seasonal_paths, bio_paths, nlcd_path)

    all_predictions = []
    for species_key in SPECIES:
        for model_key, prefix in MODEL_BUNDLE_FILES.items():
            model_bundle = joblib.load(f"{MODELS_DIR}/{prefix}_{species_key}.joblib")
            predictions = predict_from_feature_grid(model_bundle, season_features)
            predictions["model"] = model_key
            predictions["species"] = species_key
            all_predictions.append(predictions)
            print(f"{species_key}/{model_key}: {len(predictions)} rows across {len(SEASONS)} seasons")

    combined = pd.concat(all_predictions, ignore_index=True)
    combined.to_csv(f"{PROCESSED_DIR}/prediction_grid.csv", index=False)
    print(f"Prediction grid: {len(combined)} total rows ({len(SPECIES)} species x {len(MODEL_BUNDLE_FILES)} models)")
