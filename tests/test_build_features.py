import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from build_features import build_seasonal_composites


def _write_tiny_raster(path, value):
    transform = from_origin(-100.0, 40.0, 1.0, 1.0)
    data = np.full((2, 2), value, dtype="float32")
    with rasterio.open(
        path, "w", driver="GTiff", height=2, width=2, count=1,
        dtype="float32", crs="EPSG:4326", transform=transform, nodata=-9999,
    ) as dst:
        dst.write(data, 1)


def test_seasonal_composite_averages_correct_months(tmp_path):
    monthly_dir = tmp_path / "monthly"
    monthly_dir.mkdir()
    paths = []
    for month in range(1, 13):
        p = monthly_dir / f"tmin_{month:02d}.tif"
        _write_tiny_raster(str(p), value=float(month))
        paths.append(str(p))

    out_dir = tmp_path / "composites"
    out_paths = build_seasonal_composites({"tmin": paths}, str(out_dir))

    with rasterio.open(out_paths[("tmin", "winter")]) as src:
        assert src.read(1)[0, 0] == pytest.approx((12 + 1 + 2) / 3)

    with rasterio.open(out_paths[("tmin", "summer")]) as src:
        assert src.read(1)[0, 0] == pytest.approx((6 + 7 + 8) / 3)
