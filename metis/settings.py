"""Locations of data outside the repo. Each defaults to a folder beside the repo."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Training data folder. Set METIS_DATA_DIR to override ../chess-data."""
    return Path(os.environ.get("METIS_DATA_DIR", REPO_ROOT.parent / "chess-data"))


def train_dir() -> Path:
    """ChessBench training shard folder. Set METIS_TRAIN_DIR to override <data_dir>/deepmind/train."""
    return Path(os.environ.get("METIS_TRAIN_DIR", data_dir() / "deepmind" / "train"))


def checkpoint_dir() -> Path:
    """Checkpoint folder. Set METIS_CHECKPOINT_DIR to override ../checkpoints."""
    return Path(os.environ.get("METIS_CHECKPOINT_DIR", REPO_ROOT.parent / "checkpoints"))


def tools_dir() -> Path:
    """Tools folder. Set METIS_TOOLS_DIR to override ../tools."""
    return Path(os.environ.get("METIS_TOOLS_DIR", REPO_ROOT.parent / "tools"))


def cutechess_cli() -> Path:
    """cutechess-cli binary. Set METIS_CUTECHESS_CLI to override <tools_dir>/cutechess-cli."""
    return Path(os.environ.get("METIS_CUTECHESS_CLI", tools_dir() / "cutechess-cli"))


def stockfish_path() -> Path:
    """Stockfish binary. Set METIS_STOCKFISH to override <tools_dir>/stockfish."""
    return Path(os.environ.get("METIS_STOCKFISH", tools_dir() / "stockfish"))


def play_checkpoint() -> Path:
    """Weights the engine plays with. Set METIS_CHECKPOINT to override <checkpoint_dir>/metis.pt.

    The engine plays with seeded random weights when this file does not exist.
    """
    return Path(os.environ.get("METIS_CHECKPOINT", checkpoint_dir() / "metis.pt"))
