"""
Central configuration for the nba-predictor project.

This module defines canonical paths for data and models, along with
project-wide constants such as season range and rolling window sizes.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from a .env file in the project root (if present)
load_dotenv()

# ---------------------------------------------------------------------------
# Path configuration
# ---------------------------------------------------------------------------

# config.py is at: <PROJECT_ROOT>/src/nba_predictor/config.py
# So PROJECT_ROOT is two levels up from this file's parent "nba_predictor".
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"

# Optional: ensure the key directories exist. Comment out if you prefer
# a purely declarative config with no side effects.
for _dir in (DATA_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Project constants
# ---------------------------------------------------------------------------

# First and last season you intend to scrape/model.
# Example: 2005 corresponds to the 2005–2006 NBA season.
SEASON_START: int = 2005
SEASON_END: int = 2024  # Adjust as you expand your dataset

# Rolling window sizes (in games) that you might use for features
# such as rolling average points, offensive rating, etc.
ROLLING_WINDOWS: tuple[int, ...] = (5, 10, 20)

# Example date constants if you later want to filter by calendar date.
# These are optional, but can be handy in EDA or filters.
DEFAULT_START_DATE: date | None = None
DEFAULT_END_DATE: date | None = None

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DIR",
    "INTERIM_DIR",
    "PROCESSED_DIR",
    "MODELS_DIR",
    "SEASON_START",
    "SEASON_END",
    "ROLLING_WINDOWS",
    "DEFAULT_START_DATE",
    "DEFAULT_END_DATE",
]
