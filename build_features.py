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
            nodata = ref.nodata
        profile.update(dtype="float32", count=1)
        for season, months in SEASON_MONTHS.items():
            arrays = []
            for m in months:
                with rasterio.open(paths[m - 1]) as src:
                    arrays.append(src.read(1).astype("float32"))
            stacked = np.stack(arrays, axis=0)
            if nodata is not None:
                # Averaging nodata sentinels directly (e.g. WorldClim's -3.4e38) can
                # overflow float32 when 2-3 of them get summed, producing a corrupted
                # value that no longer equals `nodata` -- silently defeating downstream
                # nodata checks. Mask out nodata before summing instead.
                valid = stacked != nodata
                counts = valid.sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    composite = np.where(valid, stacked, 0.0).sum(axis=0) / counts
                composite = np.where(counts == 0, nodata, composite).astype("float32")
            else:
                composite = np.mean(stacked, axis=0)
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
            # boundless + fill: points near/outside the raster's edge (e.g. Alaska
            # records against a CONUS-only raster) get a window that partially or
            # fully falls outside actual coverage; a non-boundless read would return
            # a truncated (possibly zero-sized) array and crash geometry_mask below.
            fill = nodata if nodata is not None else 0
            data = src.read(1, window=window, boundless=True, fill_value=fill)
            if data.size == 0:
                results.append({f"pct_{g}": np.nan for g in _LANDCOVER_KEYS})
                continue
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


if __name__ == "__main__":
    from config import SPECIES, RAW_DIR, PROCESSED_DIR, MAX_PRESENCE_POINTS, BACKGROUND_CAP, WORLDCLIM_RESOLUTION, LANDCOVER_YEAR

    monthly_paths = {
        var: sorted(f"{RAW_DIR}/worldclim/monthly/wc2.1_{WORLDCLIM_RESOLUTION}_{var}_{m:02d}.tif" for m in range(1, 13))
        for var in ["tmin", "tmax", "prec"]
    }
    seasonal_paths = build_seasonal_composites(monthly_paths, f"{PROCESSED_DIR}/seasonal_composites")
    bio_paths = {
        "bio4": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_4.tif",
        "bio15": f"{RAW_DIR}/worldclim/bio/wc2.1_{WORLDCLIM_RESOLUTION}_bio_15.tif",
    }
    nlcd_path = f"{RAW_DIR}/landcover/landcover_conus_{LANDCOVER_YEAR}.tif"

    # Presence is species-specific; background (naive + target-group) is not, so it's
    # built once below and reused across every species in SPECIES.
    for species_key, info in SPECIES.items():
        raw_path = f"{RAW_DIR}/gbif_presence_{species_key}.csv"
        presence_df = pd.read_csv(raw_path)
        if len(presence_df) > MAX_PRESENCE_POINTS:
            presence_df = presence_df.sample(n=MAX_PRESENCE_POINTS, random_state=42).reset_index(drop=True)
            presence_df.to_csv(raw_path, index=False)
            print(f"Subsampled {info['common_name']} presence to {MAX_PRESENCE_POINTS} rows")

        presence_features = build_training_feature_table(raw_path, seasonal_paths, bio_paths, nlcd_path)
        presence_features["label"] = 1
        presence_features.to_csv(f"{PROCESSED_DIR}/feature_table_presence_{species_key}.csv", index=False)
        print(f"{info['common_name']}: {len(presence_features)} presence rows with features")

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
