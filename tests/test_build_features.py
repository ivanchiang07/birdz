import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from build_features import build_seasonal_composites


NODATA = -3.4e38  # matches WorldClim's actual sentinel, chosen to reproduce the overflow


def _write_tiny_raster(path, value):
    _write_raster_2x2(path, np.full((2, 2), value, dtype="float32"))


def _write_raster_2x2(path, data):
    transform = from_origin(-100.0, 40.0, 1.0, 1.0)
    with rasterio.open(
        path, "w", driver="GTiff", height=2, width=2, count=1,
        dtype="float32", crs="EPSG:4326", transform=transform, nodata=NODATA,
    ) as dst:
        dst.write(data.astype("float32"), 1)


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


def test_seasonal_composite_handles_nodata_without_overflow(tmp_path):
    """Regression test: naively averaging WorldClim's extreme nodata sentinel
    (-3.4e38) overflows float32 when 2-3 months are summed, producing a corrupted
    value instead of nodata -- silently defeating downstream nodata checks."""
    monthly_dir = tmp_path / "monthly"
    monthly_dir.mkdir()
    paths = []
    # 2x2 grid, columns represent: [0]=always valid, [1]=always nodata,
    # [2]=nodata in Dec/Jan only -- but our raster is 2x2, so use rows for the
    # third case in a second raster set isn't needed; encode as (row, col):
    # [0,0]=valid every month, [0,1]=nodata every month, [1,0]=nodata in Dec+Jan
    # only (valid in Feb), [1,1]=valid every month with a different value.
    for month in range(1, 13):
        grid = np.array([
            [10.0, NODATA],
            [NODATA if month in (12, 1) else 5.0, 20.0 + month],
        ], dtype="float32")
        p = monthly_dir / f"tmin_{month:02d}.tif"
        _write_raster_2x2(str(p), grid)
        paths.append(str(p))

    out_dir = tmp_path / "composites"
    out_paths = build_seasonal_composites({"tmin": paths}, str(out_dir))

    with rasterio.open(out_paths[("tmin", "winter")]) as src:
        winter = src.read(1)
        assert winter[0, 0] == pytest.approx(10.0)  # always valid: 10,10,10 -> 10
        assert winter[0, 1] == NODATA  # always nodata: stays nodata, not overflowed
        assert winter[1, 0] == pytest.approx(5.0)  # nodata in Dec/Jan, valid (5.0) in Feb only
        assert winter[1, 1] == pytest.approx((32.0 + 21.0 + 22.0) / 3)  # 20+12, 20+1, 20+2
