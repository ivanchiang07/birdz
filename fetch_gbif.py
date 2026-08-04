"""GBIF occurrence + target-group background download."""
import os
import time
import zipfile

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


def submit_download(predicates: list, user: str, pwd: str, email: str) -> str:
    download_key = occ.download(predicates, user=user, pwd=pwd, email=email)
    if isinstance(download_key, (list, tuple)):
        download_key = download_key[0]
    return download_key


def wait_for_download(download_key: str, poll_seconds: int = 30, timeout_seconds: int = 3600) -> None:
    waited = 0
    while waited < timeout_seconds:
        meta = occ.download_meta(download_key)
        status = meta["status"]
        if status == "SUCCEEDED":
            return
        if status in ("KILLED", "FAILED", "CANCELLED"):
            raise RuntimeError(f"GBIF download {download_key} ended with status {status}")
        time.sleep(poll_seconds)
        waited += poll_seconds
    raise TimeoutError(f"GBIF download {download_key} did not finish within {timeout_seconds}s")


def fetch_and_extract(download_key: str, out_csv_path: str) -> str:
    zip_dir = os.path.dirname(out_csv_path) or "."
    os.makedirs(zip_dir, exist_ok=True)
    result = occ.download_get(download_key, path=zip_dir)
    with zipfile.ZipFile(result["path"]) as zf:
        with zf.open("occurrence.txt") as src:
            df = pd.read_csv(
                src, sep="\t", low_memory=False,
                usecols=["decimalLatitude", "decimalLongitude", "eventDate", "coordinateUncertaintyInMeters"],
            )
    df = df.rename(columns={"decimalLatitude": "lat", "decimalLongitude": "lon", "eventDate": "date"})
    df = df.dropna(subset=["lat", "lon", "date"])
    df = df[
        df["coordinateUncertaintyInMeters"].isna()
        | (df["coordinateUncertaintyInMeters"] <= MAX_COORD_UNCERTAINTY_M)
    ]
    df = df[["lat", "lon", "date"]].reset_index(drop=True)
    df.to_csv(out_csv_path, index=False)
    return out_csv_path


def _base_predicates(taxon_key: int) -> list:
    return [
        f"taxonKey = {taxon_key}",
        f"country = {COUNTRY}",
        "hasCoordinate = TRUE",
        "occurrenceStatus = PRESENT",
        f"year >= {START_YEAR}",
        f"year <= {END_YEAR}",
        "basisOfRecord = HUMAN_OBSERVATION",
    ]


def fetch_presence(scientific_name: str, user: str, pwd: str, email: str, out_csv_path: str) -> str:
    taxon_key = resolve_taxon_key(scientific_name)
    key = submit_download(_base_predicates(taxon_key), user, pwd, email)
    print(f"GBIF presence download submitted: {key}")
    wait_for_download(key)
    return fetch_and_extract(key, out_csv_path)


def fetch_target_group_background(user: str, pwd: str, email: str, out_csv_path: str) -> str:
    aves_key = resolve_taxon_key("Aves")
    key = submit_download(_base_predicates(aves_key), user, pwd, email)
    print(f"GBIF target-group background download submitted: {key}")
    wait_for_download(key)
    return fetch_and_extract(key, out_csv_path)


if __name__ == "__main__":
    from config import SPECIES, DEFAULT_SPECIES, RAW_DIR

    gbif_user = os.environ["GBIF_USER"]
    gbif_pwd = os.environ["GBIF_PWD"]
    gbif_email = os.environ["GBIF_EMAIL"]
    sci_name = SPECIES[DEFAULT_SPECIES]["scientific_name"]

    presence_path = fetch_presence(sci_name, gbif_user, gbif_pwd, gbif_email, f"{RAW_DIR}/gbif_presence.csv")
    print(f"Presence saved to {presence_path}")

    bg_path = fetch_target_group_background(gbif_user, gbif_pwd, gbif_email, f"{RAW_DIR}/gbif_background_targetgroup.csv")
    print(f"Target-group background saved to {bg_path}")
