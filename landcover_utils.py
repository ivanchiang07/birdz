"""Pure land-cover class-code -> collapsed group logic.

Source: USGS LCMAP Primary Land Cover (lcpri band), an Anderson Level 1-equivalent
8-class scheme (Planetary Computer's `usgs-lcmap-conus-v13` collection). Swapped in for
NLCD when NLCD access proved unreliable during implementation (see Task 5 of the
implementation plan) — codes: 1 Developed, 2 Cropland, 3 Grass/Shrub, 4 Tree Cover,
5 Wetland, 6 Water, 7 Ice/Snow, 8 Barren.
"""

_GROUP_KEYS = ["forest", "wetland", "urban", "agriculture", "grassland_shrub", "water"]

LCMAP_CLASS_GROUPS = {
    1: "urban",
    2: "agriculture",
    3: "grassland_shrub",
    4: "forest",
    5: "wetland",
    6: "water",
}


def collapse_landcover_class(landcover_code: int) -> str:
    return LCMAP_CLASS_GROUPS.get(int(landcover_code), "other")


def compute_group_percentages(codes) -> dict:
    groups = [collapse_landcover_class(c) for c in codes]
    n = len(groups)
    if n == 0:
        return {f"pct_{g}": float("nan") for g in _GROUP_KEYS}
    return {f"pct_{g}": groups.count(g) / n for g in _GROUP_KEYS}
