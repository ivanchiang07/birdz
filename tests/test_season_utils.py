import datetime
import pytest

from season_utils import month_to_season, date_to_season


def test_month_to_season_winter():
    assert month_to_season(12) == "winter"
    assert month_to_season(1) == "winter"
    assert month_to_season(2) == "winter"


def test_month_to_season_spring():
    assert month_to_season(3) == "spring"
    assert month_to_season(4) == "spring"
    assert month_to_season(5) == "spring"


def test_month_to_season_summer():
    assert month_to_season(6) == "summer"
    assert month_to_season(7) == "summer"
    assert month_to_season(8) == "summer"


def test_month_to_season_fall():
    assert month_to_season(9) == "fall"
    assert month_to_season(10) == "fall"
    assert month_to_season(11) == "fall"


def test_month_to_season_invalid_raises():
    with pytest.raises(ValueError):
        month_to_season(13)
    with pytest.raises(ValueError):
        month_to_season(0)


def test_date_to_season_from_iso_string():
    assert date_to_season("2023-01-15") == "winter"
    assert date_to_season("2023-07-04") == "summer"


def test_date_to_season_from_date_object():
    assert date_to_season(datetime.date(2023, 4, 10)) == "spring"
