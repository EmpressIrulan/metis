"""Locations of data outside the repo. Each defaults to a folder beside the repo."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Training data folder. Set METIS_DATA_DIR to override ../chess-data."""
    return Path(os.environ.get("METIS_DATA_DIR", REPO_ROOT.parent / "chess-data"))
