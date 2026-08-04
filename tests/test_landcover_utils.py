import math

from landcover_utils import collapse_landcover_class, compute_group_percentages


def test_collapse_forest_classes():
    assert collapse_landcover_class(41) == "forest"
    assert collapse_landcover_class(42) == "forest"
    assert collapse_landcover_class(43) == "forest"


def test_collapse_urban_classes():
    assert collapse_landcover_class(21) == "urban"
    assert collapse_landcover_class(24) == "urban"


def test_collapse_wetland_and_water():
    assert collapse_landcover_class(90) == "wetland"
    assert collapse_landcover_class(95) == "wetland"
    assert collapse_landcover_class(11) == "water"


def test_collapse_unknown_class_is_other():
    assert collapse_landcover_class(999) == "other"
    assert collapse_landcover_class(31) == "other"


def test_compute_group_percentages_all_forest():
    result = compute_group_percentages([41, 41, 42, 43])
    assert result["pct_forest"] == 1.0
    assert result["pct_water"] == 0.0


def test_compute_group_percentages_mixed():
    result = compute_group_percentages([41, 41, 11, 11])
    assert result["pct_forest"] == 0.5
    assert result["pct_water"] == 0.5
    assert result["pct_urban"] == 0.0


def test_compute_group_percentages_empty():
    result = compute_group_percentages([])
    assert math.isnan(result["pct_forest"])
