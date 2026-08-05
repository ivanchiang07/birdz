"""Shared configuration for the bird species distribution pipeline."""

SPECIES = {
    "american_robin": {
        "scientific_name": "Turdus migratorius",
        "common_name": "American Robin",
    },
    "dark_eyed_junco": {
        "scientific_name": "Junco hyemalis",
        "common_name": "Dark-eyed Junco",
    },
}
DEFAULT_SPECIES = "american_robin"

COUNTRY = "US"
START_YEAR = 2015
END_YEAR = 2025
MAX_COORD_UNCERTAINTY_M = 1000
MAX_PRESENCE_POINTS = 30000
BACKGROUND_CAP = 20000

SEASON_MONTHS = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "fall": [9, 10, 11],
}
SEASONS = list(SEASON_MONTHS.keys())

WORLDCLIM_RESOLUTION = "2.5m"
LANDCOVER_YEAR = 2021  # most recent year in LCMAP's temporal extent (1985-2021)
LANDCOVER_BUFFER_M = 1000

FEATURE_COLS = [
    "seasonal_tmin", "seasonal_tmax", "seasonal_precip",
    "bio4_temp_seasonality", "bio15_precip_seasonality",
    "pct_forest", "pct_wetland", "pct_urban",
    "pct_agriculture", "pct_grassland_shrub", "pct_water",
]

CONUS_BOUNDS = {"lon_min": -125.0, "lon_max": -66.0, "lat_min": 24.0, "lat_max": 50.0}
PREDICTION_GRID_RESOLUTION_DEG = 0.25

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
