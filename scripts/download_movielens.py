"""Download the MovieLens "latest-small" dataset from GroupLens.

The dataset is not committed to this repository: its licence allows research
use but does not grant redistribution. See https://grouplens.org/datasets/movielens/.

Usage:
    python scripts/download_movielens.py --output-directory data/raw/movielens
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import httpx

from catalog_ml.common.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)

MOVIELENS_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
FILES_TO_EXTRACT = ("ratings.csv", "movies.csv", "README.txt")


def download_archive(url: str) -> bytes:
    """Download the zip archive into memory."""
    logger.info("Downloading %s", url)
    response = httpx.get(url, timeout=120, follow_redirects=True)
    response.raise_for_status()
    return response.content


def extract_selected_files(archive_bytes: bytes, output_directory: Path) -> None:
    """Extract only the files we need, refusing any unexpected path."""
    output_directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for member_name in archive.namelist():
            file_name = Path(member_name).name
            if file_name not in FILES_TO_EXTRACT:
                continue
            (output_directory / file_name).write_bytes(archive.read(member_name))
            logger.info("Wrote %s", output_directory / file_name)


def main() -> None:
    """Parse arguments, download and extract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=Path("data/raw/movielens"))
    parser.add_argument("--url", default=MOVIELENS_SMALL_URL)
    arguments = parser.parse_args()
    configure_logging()
    extract_selected_files(download_archive(arguments.url), arguments.output_directory)


if __name__ == "__main__":
    main()
