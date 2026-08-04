"""Naive random background point generation."""
import numpy as np
import pandas as pd

from config import SEASONS


def generate_random_points(n_points: int, bounds: dict, random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    lons = rng.uniform(bounds["lon_min"], bounds["lon_max"], n_points)
    lats = rng.uniform(bounds["lat_min"], bounds["lat_max"], n_points)
    return pd.DataFrame({"lon": lons, "lat": lats})


def replicate_across_seasons(points_df: pd.DataFrame, seasons: list = None) -> pd.DataFrame:
    seasons = seasons or SEASONS
    return pd.concat(
        [points_df.assign(season=season) for season in seasons],
        ignore_index=True,
    )


if __name__ == "__main__":
    from config import BACKGROUND_CAP, CONUS_BOUNDS, RAW_DIR

    points = generate_random_points(BACKGROUND_CAP, CONUS_BOUNDS)
    replicated = replicate_across_seasons(points)
    replicated.to_csv(f"{RAW_DIR}/background_naive.csv", index=False)
    print(f"Generated {len(points)} points x {len(SEASONS)} seasons = {len(replicated)} rows")
