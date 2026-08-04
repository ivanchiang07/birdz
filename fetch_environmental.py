"""WorldClim monthly/bioclim + land-cover (via Microsoft Planetary Computer) download."""
import os
import zipfile

import requests

from config import WORLDCLIM_RESOLUTION, CONUS_BOUNDS

LANDCOVER_COLLECTION_ID = "usgs-lcmap-conus-v13"
LANDCOVER_ASSET = "lcpri"

WORLDCLIM_BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"
US_STATES_GEOJSON_URL = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"


def _download_zip(url: str, zip_path: str) -> None:
    if os.path.exists(zip_path):
        return
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(zip_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)


def download_worldclim_variable(variable: str, out_dir: str) -> list:
    url = f"{WORLDCLIM_BASE_URL}/wc2.1_{WORLDCLIM_RESOLUTION}_{variable}.zip"
    zip_path = os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_{variable}.zip")
    _download_zip(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    paths = [
        os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_{variable}_{m:02d}.tif")
        for m in range(1, 13)
    ]
    for p in paths:
        assert os.path.exists(p), f"Expected monthly file missing: {p}"
    return paths


def download_worldclim_bioclim(out_dir: str) -> dict:
    url = f"{WORLDCLIM_BASE_URL}/wc2.1_{WORLDCLIM_RESOLUTION}_bio.zip"
    zip_path = os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_bio.zip")
    _download_zip(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return {
        "bio4": os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_bio_4.tif"),
        "bio15": os.path.join(out_dir, f"wc2.1_{WORLDCLIM_RESOLUTION}_bio_15.tif"),
    }


def download_landcover_conus(year: int, out_path: str, resolution_m: float = 100) -> str:
    """Fetch USGS LCMAP Primary Land Cover for `year` via the Microsoft Planetary
    Computer STAC API, mosaicked across CONUS's ~400 tiles and clipped to the CONUS
    bounding box, saved as a local GeoTIFF. `resolution_m` downsamples from LCMAP's
    native 30m (nearest-neighbor, since this is categorical data) to keep the mosaic
    laptop-sized — still far finer than the 1km land-cover buffers it feeds.

    NLCD itself is not available as a plain collection in the live Planetary Computer
    catalog (verified during implementation); LCMAP is the confirmed-working substitute
    with a comparable, NLCD-derived classification scheme (see landcover_utils.py).
    """
    import pystac_client
    import planetary_computer
    import odc.stac
    import rioxarray  # noqa: F401 -- registers the .rio accessor used below

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    bbox = [CONUS_BOUNDS["lon_min"], CONUS_BOUNDS["lat_min"], CONUS_BOUNDS["lon_max"], CONUS_BOUNDS["lat_max"]]
    search = catalog.search(
        collections=[LANDCOVER_COLLECTION_ID],
        datetime=f"{year}-01-01/{year}-12-31",
        bbox=bbox,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No {LANDCOVER_COLLECTION_ID} items found for year {year}. Check the "
            f"collection's temporal extent (was 1985-2021 as of implementation)."
        )

    ds = odc.stac.load(
        items,
        bands=[LANDCOVER_ASSET],
        bbox=bbox,
        resolution=resolution_m,
        resampling="nearest",
        chunks={},
    )
    mosaic = ds[LANDCOVER_ASSET].max(dim="time")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mosaic.rio.to_raster(out_path)
    return out_path


def download_us_states_geojson(out_path: str) -> str:
    """State boundary outlines for the app's map layer -- display reference data, not
    used in modeling, so a static one-time fetch rather than part of the feature
    pipeline proper."""
    if os.path.exists(out_path):
        return out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    resp = requests.get(US_STATES_GEOJSON_URL, timeout=30)
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path


if __name__ == "__main__":
    from config import RAW_DIR, LANDCOVER_YEAR

    for var in ["tmin", "tmax", "prec"]:
        paths = download_worldclim_variable(var, f"{RAW_DIR}/worldclim/monthly")
        print(f"{var}: {len(paths)} monthly files")
    bio_paths = download_worldclim_bioclim(f"{RAW_DIR}/worldclim/bio")
    print(f"BIO4: {bio_paths['bio4']}, BIO15: {bio_paths['bio15']}")
    landcover_path = download_landcover_conus(LANDCOVER_YEAR, f"{RAW_DIR}/landcover/landcover_conus_{LANDCOVER_YEAR}.tif")
    print(f"Land cover saved to {landcover_path}")
    states_path = download_us_states_geojson(f"{RAW_DIR}/geo/us_states.geojson")
    print(f"US states GeoJSON saved to {states_path}")
