"""Download and parse Ken French factor files (percent -> decimals), cached as parquet.

French factors are already long-short (excess) returns, so they are used as-is.
RF (the daily T-bill rate) is what we subtract from asset returns to get excess returns
in French mode (see factor_data_modes in config/factors.yaml).
"""

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.config import cache_dir, load_factor_registry
from src.data.cache import load_or_build, with_retries

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{file_name}_CSV.zip"

# French uses these sentinel values for "missing" in some files.
MISSING_VALUES = [-99.99, -999.0]

DATE_ROW = re.compile(r"^\s*\d{8}\s*,")


def download_french_csv_text(file_name: str) -> str:
    """Download one French zip and return the text of the CSV inside it."""
    url = FRENCH_URL.format(file_name=file_name)
    request = urllib.request.Request(url, headers={"User-Agent": "risk-factor-tracker"})

    def fetch() -> bytes:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()

    zipped = with_retries(fetch)
    with zipfile.ZipFile(io.BytesIO(zipped)) as archive:
        csv_name = archive.namelist()[0]
        return archive.read(csv_name).decode("utf-8", errors="replace")


def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse a French daily CSV into a date-indexed table of decimal returns.

    File layout: free-text intro, a header line starting with ',' (e.g. ",Mkt-RF,SMB,..."),
    rows like "20260930,  -0.26, ...", then a blank line and a copyright note.
    """
    lines = text.splitlines()
    header_index = next(i for i, line in enumerate(lines) if line.strip().startswith(","))
    # Strip whitespace: some files have padded names like "Mom   ".
    columns = [name.strip() for name in lines[header_index].split(",")[1:]]

    rows = []
    for line in lines[header_index + 1:]:
        if not DATE_ROW.match(line):
            break  # end of the daily table (blank line / copyright)
        fields = [field.strip() for field in line.split(",")]
        rows.append([fields[0]] + [float(value) for value in fields[1:]])

    table = pd.DataFrame(rows, columns=["date"] + columns)
    table["date"] = pd.to_datetime(table["date"], format="%Y%m%d")
    table = table.set_index("date").replace(MISSING_VALUES, float("nan"))
    return table / 100.0  # French files are in percent


def get_french_file(file_name: str, folder: Path, refresh: bool = False) -> pd.DataFrame:
    """One French dataset by its file name, from cache unless refresh=True."""
    path = folder / f"french_{file_name}.parquet"
    return load_or_build(path, lambda: parse_french_csv(download_french_csv_text(file_name)), refresh)


def get_french_dataset(dataset_key: str, refresh: bool = False) -> pd.DataFrame:
    """One French dataset by its key in factors.yaml (e.g. 'ff5_daily')."""
    file_name = load_factor_registry()["french_datasets"][dataset_key]
    return get_french_file(file_name, cache_dir(), refresh)
