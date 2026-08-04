"""Pure date/month -> season logic."""
import datetime

from config import SEASON_MONTHS

MONTH_TO_SEASON = {
    month: season
    for season, months in SEASON_MONTHS.items()
    for month in months
}


def month_to_season(month: int) -> str:
    if month not in MONTH_TO_SEASON:
        raise ValueError(f"Invalid month: {month}")
    return MONTH_TO_SEASON[month]


def date_to_season(date) -> str:
    if isinstance(date, str):
        date = datetime.date.fromisoformat(date[:10])
    return month_to_season(date.month)
