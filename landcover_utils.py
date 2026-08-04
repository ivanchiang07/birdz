"""Pure NLCD class-code -> collapsed group logic.

NLCD codes per the Anderson Level II legend (CONUS subset):
11/12 water, 21-24 developed/urban, 31 barren, 41-43 forest, 52 shrub/scrub,
71 grassland, 81-82 agriculture, 90/95 wetlands.
"""

_GROUP_KEYS = ["forest", "wetland", "urban", "agriculture", "grassland_shrub", "water"]

NLCD_CLASS_GROUPS = {
    11: "water", 12: "water",
    21: "urban", 22: "urban", 23: "urban", 24: "urban",
    41: "forest", 42: "forest", 43: "forest",
    52: "grassland_shrub",
    71: "grassland_shrub",
    81: "agriculture", 82: "agriculture",
    90: "wetland", 95: "wetland",
}


def collapse_landcover_class(nlcd_code: int) -> str:
    return NLCD_CLASS_GROUPS.get(int(nlcd_code), "other")


def compute_group_percentages(codes) -> dict:
    groups = [collapse_landcover_class(c) for c in codes]
    n = len(groups)
    if n == 0:
        return {f"pct_{g}": float("nan") for g in _GROUP_KEYS}
    return {f"pct_{g}": groups.count(g) / n for g in _GROUP_KEYS}
