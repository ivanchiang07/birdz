import pandas as pd

from generate_background import generate_random_points, replicate_across_seasons


def test_generate_random_points_within_bounds():
    bounds = {"lon_min": -10, "lon_max": 10, "lat_min": -5, "lat_max": 5}
    df = generate_random_points(100, bounds, random_seed=1)
    assert len(df) == 100
    assert df["lon"].between(-10, 10).all()
    assert df["lat"].between(-5, 5).all()


def test_generate_random_points_reproducible():
    bounds = {"lon_min": -10, "lon_max": 10, "lat_min": -5, "lat_max": 5}
    df1 = generate_random_points(50, bounds, random_seed=7)
    df2 = generate_random_points(50, bounds, random_seed=7)
    assert (df1["lon"].values == df2["lon"].values).all()


def test_replicate_across_seasons():
    points = pd.DataFrame({"lon": [1.0, 2.0], "lat": [3.0, 4.0]})
    result = replicate_across_seasons(points, seasons=["winter", "summer"])
    assert len(result) == 4
    assert set(result["season"].unique()) == {"winter", "summer"}
