from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd


# ---------------------------------------------------------------------------
# Column ordering and dtype configuration
# ---------------------------------------------------------------------------

# Preferred column order based on the parse_boxscore schema we created earlier.
# Any extra columns not listed here will be appended afterward in sorted order.
PREFERRED_ORDER: List[str] = [
    "game_id",
    "season",
    "date",
    "home_team_name",
    "away_team_name",
    "home_score",
    "away_score",
    "home_win",
    # Home team stats
    "home_fgm",
    "home_fga",
    "home_fg_pct",
    "home_3pm",
    "home_3pa",
    "home_3p_pct",
    "home_ftm",
    "home_fta",
    "home_ft_pct",
    "home_oreb",
    "home_dreb",
    "home_reb",
    "home_ast",
    "home_stl",
    "home_blk",
    "home_tov",
    "home_pf",
    # Away team stats
    "away_fgm",
    "away_fga",
    "away_fg_pct",
    "away_3pm",
    "away_3pa",
    "away_3p_pct",
    "away_ftm",
    "away_fta",
    "away_ft_pct",
    "away_oreb",
    "away_dreb",
    "away_reb",
    "away_ast",
    "away_stl",
    "away_blk",
    "away_tov",
    "away_pf",
]

# Columns that should be integer-like.
INT_COLUMNS: List[str] = [
    "season",
    "home_score",
    "away_score",
    "home_win",
    "home_fgm",
    "home_fga",
    "home_3pm",
    "home_3pa",
    "home_ftm",
    "home_fta",
    "home_oreb",
    "home_dreb",
    "home_reb",
    "home_ast",
    "home_stl",
    "home_blk",
    "home_tov",
    "home_pf",
    "away_fgm",
    "away_fga",
    "away_3pm",
    "away_3pa",
    "away_ftm",
    "away_fta",
    "away_oreb",
    "away_dreb",
    "away_reb",
    "away_ast",
    "away_stl",
    "away_blk",
    "away_tov",
    "away_pf",
]

# Columns that should be float-like (percentages).
FLOAT_COLUMNS: List[str] = [
    "home_fg_pct",
    "home_3p_pct",
    "home_ft_pct",
    "away_fg_pct",
    "away_3p_pct",
    "away_ft_pct",
]

# Columns that should be treated as strings.
STRING_COLUMNS: List[str] = [
    "game_id",
    "date",
    "home_team_name",
    "away_team_name",
]


def _discover_csv_files(raw_dir: Path) -> list[Path]:
    """
    Find all per-season CSVs in raw_dir matching games_*.csv.

    Only actual files with a `.csv` suffix are returned; anything else
    is ignored.
    """
    return sorted(
        p
        for p in raw_dir.glob("games_*.csv")
        if p.is_file() and p.suffix.lower() == ".csv"
    )


def _compute_column_order(col_names: Iterable[str]) -> list[str]:
    """
    Compute a consistent column order given a set of column names.

    Columns listed in PREFERRED_ORDER come first (in that order), followed by
    any remaining columns sorted alphabetically.
    """
    col_set = set(col_names)
    ordered: list[str] = [c for c in PREFERRED_ORDER if c in col_set]
    remaining = sorted(col_set - set(ordered))
    ordered.extend(remaining)
    return ordered


def combine_raw_games(raw_dir: Path, output_path: Path) -> None:
    """
    Load all games_*.csv from raw_dir, concatenate into a single DataFrame,
    enforce a consistent column order/dtype, and save as Parquet to output_path.

    Parameters
    ----------
    raw_dir : Path
        Directory containing per-season raw CSV files named like games_2005.csv,
        games_2006.csv, etc.
    output_path : Path
        Destination file for the combined Parquet dataset.

    Behavior
    --------
    - Uses glob to discover `games_*.csv` in `raw_dir`. Non-CSV files are ignored.
    - Loads each CSV with pandas.read_csv.
    - Computes the union of all columns across seasons and reindexes each
      DataFrame to that union, filling missing columns with NaN.
    - Enforces a consistent column order (PREFERRED_ORDER first, then any extras).
    - Coerces known numeric columns to appropriate dtypes (nullable Int64 for
      integer-like columns and float for percentage columns).
    - String-like columns are coerced to pandas "string" dtype.
    - Saves the final combined table as Parquet using the pyarrow engine.
    """
    raw_dir = raw_dir.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    csv_files = _discover_csv_files(raw_dir)
    if not csv_files:
        raise FileNotFoundError(f"No games_*.csv files found in {raw_dir}")

    dfs: list[pd.DataFrame] = []
    all_columns: set[str] = set()

    # Load per-season CSVs and accumulate column names.
    for path in csv_files:
        df = pd.read_csv(path)
        dfs.append(df)
        all_columns.update(df.columns)

    # Determine final column order across all seasons.
    ordered_columns = _compute_column_order(all_columns)

    # Reindex each frame to the full set of columns (aligned).
    aligned: list[pd.DataFrame] = [
        df.reindex(columns=ordered_columns) for df in dfs
    ]

    # Concatenate into a single DataFrame.
    combined = pd.concat(aligned, ignore_index=True)

    # Coerce dtypes: integers, floats, strings.
    for col in INT_COLUMNS:
        if col in combined.columns:
            # Use nullable integer dtype to allow NaN values.
            combined[col] = (
                pd.to_numeric(combined[col], errors="coerce")
                .astype("Int64")
            )

    for col in FLOAT_COLUMNS:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors="coerce")

    for col in STRING_COLUMNS:
        if col in combined.columns:
            combined[col] = combined[col].astype("string")

    # Optionally sort by season/date/game_id if those columns exist.
    sort_cols: list[str] = [
        c for c in ["season", "date", "game_id"] if c in combined.columns
    ]
    if sort_cols:
        combined = combined.sort_values(sort_cols).reset_index(drop=True)

    # Save as Parquet using pyarrow.
    combined.to_parquet(output_path, engine="pyarrow", index=False)
