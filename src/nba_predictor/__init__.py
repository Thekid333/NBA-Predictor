"""
Top-level package for the nba-predictor project.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nba-predictor")
except PackageNotFoundError:
    # Fallback when running from a source checkout without installation
    __version__ = "0.0.0"

__all__ = ["__version__"]
