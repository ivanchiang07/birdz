import math

from landcover_utils import collapse_landcover_class, compute_group_percentages


def test_collapse_forest_class():
    assert collapse_landcover_class(4) == "forest"


def test_collapse_urban_class():
    assert collapse_landcover_class(1) == "urban"


def test_collapse_wetland_and_water():
    assert collapse_landcover_class(5) == "wetland"
    assert collapse_landcover_class(6) == "water"


def test_collapse_unknown_class_is_other():
    assert collapse_landcover_class(999) == "other"
    assert collapse_landcover_class(7) == "other"
    assert collapse_landcover_class(8) == "other"


def test_compute_group_percentages_all_forest():
    result = compute_group_percentages([4, 4, 4, 4])
    assert result["pct_forest"] == 1.0
    assert result["pct_water"] == 0.0


def test_compute_group_percentages_mixed():
    result = compute_group_percentages([4, 4, 6, 6])
    assert result["pct_forest"] == 0.5
    assert result["pct_water"] == 0.5
    assert result["pct_urban"] == 0.0


def test_compute_group_percentages_empty():
    result = compute_group_percentages([])
    assert math.isnan(result["pct_forest"])
