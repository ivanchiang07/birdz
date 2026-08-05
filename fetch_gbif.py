"""GBIF occurrence + target-group background fetch.

Uses the synchronous search API with year-stratified pagination, not the async
download API. Robin alone has 20M+ US records and Aves has 889M+ over the configured
date range (checked during implementation) — since the pipeline only needs
MAX_PRESENCE_POINTS / BACKGROUND_CAP of them, downloading the full matching set and
subsampling locally would mean pulling millions of rows to keep tens of thousands. No
GBIF credentials are needed for this (only the download/export API requires login).
"""
import time

import pandas as pd
from pygbif import species as gbif_species
from pygbif import occurrences as occ

from config import COUNTRY, START_YEAR, END_YEAR, MAX_COORD_UNCERTAINTY_M


def resolve_taxon_key(scientific_name: str) -> int:
    result = gbif_species.name_backbone(scientificName=scientific_name)
    match_type = result.get("diagnostics", {}).get("matchType")
    if match_type in ("NONE", "HIGHERRANK"):
        raise ValueError(f"Could not resolve taxon: {scientific_name} (matchType={match_type})")
    return int(result["usage"]["key"])


def _search_with_retry(max_attempts: int = 6, **kwargs) -> dict:
    for attempt in range(max_attempts):
        try:
            return occ.search(**kwargs)
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(2 ** attempt, 30))


def fetch_occurrences_stratified(taxon_key: int, target_count: int, page_size: int = 300) -> pd.DataFrame:
    """Fetch up to `target_count` occurrence records for `taxon_key`, spread evenly
    across each (year, month) pair in [START_YEAR, END_YEAR] to avoid the ordering bias
    of taking GBIF's default-sorted first N results from a much larger matching set.

    Year-only stratification was tried first and found insufficient: GBIF's search API
    appears to return results in roughly chronological order within a year, so paginating
    from offset 0 with a per-year cap captured almost exclusively January (28,166 of
    28,360 fetched presence records, checked during implementation) rather than a spread
    across the year. Stratifying by month too fixes this at the root rather than papering
    over it with a differently-shaped sample.
    """
    years = list(range(START_YEAR, END_YEAR + 1))
    months = list(range(1, 13))
    per_stratum = max(1, target_count // (len(years) * len(months)))
    records = []
    for year in years:
        year_records = 0
        for month in months:
            offset = 0
            month_records = 0
            while month_records < per_stratum:
                limit = min(page_size, per_stratum - month_records)
                result = _search_with_retry(
                    taxonKey=taxon_key, country=COUNTRY, hasCoordinate=True,
                    occurrenceStatus="PRESENT", basisOfRecord="HUMAN_OBSERVATION",
                    year=year, month=month, limit=limit, offset=offset,
                )
                batch = result["results"]
                if not batch:
                    break
                records.extend(batch)
                month_records += len(batch)
                offset += len(batch)
                if result.get("endOfRecords"):
                    break
            year_records += month_records
        print(f"  year {year}: {year_records} records")

    df = pd.DataFrame([
        {
            "lat": r.get("decimalLatitude"),
            "lon": r.get("decimalLongitude"),
            "date": r.get("eventDate"),
            "coordinateUncertaintyInMeters": r.get("coordinateUncertaintyInMeters"),
        }
        for r in records
    ])
    df = df.dropna(subset=["lat", "lon", "date"])
    df = df[
        df["coordinateUncertaintyInMeters"].isna()
        | (df["coordinateUncertaintyInMeters"] <= MAX_COORD_UNCERTAINTY_M)
    ]
    return df[["lat", "lon", "date"]].reset_index(drop=True)


def fetch_presence(scientific_name: str, target_count: int, out_csv_path: str) -> str:
    taxon_key = resolve_taxon_key(scientific_name)
    df = fetch_occurrences_stratified(taxon_key, target_count)
    df.to_csv(out_csv_path, index=False)
    return out_csv_path


def fetch_target_group_background(target_count: int, out_csv_path: str) -> str:
    aves_key = resolve_taxon_key("Aves")
    df = fetch_occurrences_stratified(aves_key, target_count)
    df.to_csv(out_csv_path, index=False)
    return out_csv_path


if __name__ == "__main__":
    import os

    from config import SPECIES, RAW_DIR, MAX_PRESENCE_POINTS, BACKGROUND_CAP

    # Target-group background is Aves-wide, not species-specific -- one shared fetch
    # covers every species in SPECIES, so it's fetched once and skipped if already present.
    bg_out_path = f"{RAW_DIR}/gbif_background_targetgroup.csv"
    if os.path.exists(bg_out_path):
        print(f"Target-group background already present at {bg_out_path}, skipping")
    else:
        print(f"Fetching ~{BACKGROUND_CAP} target-group (Aves) background records...")
        bg_path = fetch_target_group_background(BACKGROUND_CAP, bg_out_path)
        print(f"Target-group background saved to {bg_path}")

    for species_key, info in SPECIES.items():
        out_path = f"{RAW_DIR}/gbif_presence_{species_key}.csv"
        if os.path.exists(out_path):
            print(f"Presence for {info['common_name']} already present at {out_path}, skipping")
            continue
        sci_name = info["scientific_name"]
        print(f"Fetching ~{MAX_PRESENCE_POINTS} presence records for {info['common_name']} ({sci_name})...")
        presence_path = fetch_presence(sci_name, MAX_PRESENCE_POINTS, out_path)
        print(f"Presence saved to {presence_path}")
