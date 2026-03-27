from __future__ import annotations

from typing import Dict

import pandas as pd
from pandas.api.types import is_numeric_dtype


CRITICAL_FIELDS = ["game_id", "team_id", "date"]


def _filter_regular_season(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optionally filter out non-regular-season games if a `season_type` column exists.

    Assumptions
    -----------
    - If `season_type` is numeric, ESPN-style codes are used:
        1 = Preseason
        2 = Regular season
        3+ = Postseason / play-in etc.
      In this case we keep rows where season_type == 2.

    - If `season_type` is textual, we keep rows whose lowercased value
      contains the substring "regular" (e.g., "Regular Season").
    """
    if "season_type" not in df.columns:
        return df

    st = df["season_type"]

    if is_numeric_dtype(st):
        mask = st == 2
    else:
        # Treat as string-like and look for "regular" substring
        st_str = st.astype("string").str.lower()
        mask = st_str.str.contains("regular", na=False)

    return df.loc[mask].copy()


def clean_team_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """
    Apply cleaning rules to a team_games DataFrame:

      - Drop duplicate (game_id, team_id) pairs (keep first occurrence).
      - Enforce 0 <= team_score <= 200 and 0 <= opponent_score <= 200.
      - Drop rows with missing critical fields (game_id, team_id, date).
      - Optionally filter out non-regular-season games if a season_type column exists.

    The function is pure (no file I/O) and returns a new DataFrame.
    """
    df = team_games.copy()

    # ------------------------------------------------------------------
    # 1. Drop rows with missing critical fields
    # ------------------------------------------------------------------
    existing_critical = [c for c in CRITICAL_FIELDS if c in df.columns]
    if existing_critical:
        not_null_mask = df[existing_critical].notna().all(axis=1)
        df = df.loc[not_null_mask].copy()

    # ------------------------------------------------------------------
    # 2. Drop duplicate (game_id, team_id) pairs
    # ------------------------------------------------------------------
    if "game_id" in df.columns and "team_id" in df.columns:
        dup_mask = df.duplicated(subset=["game_id", "team_id"], keep="first")
        df = df.loc[~dup_mask].copy()

    # ------------------------------------------------------------------
    # 3. Enforce reasonable score ranges
    # ------------------------------------------------------------------
    # Only apply if columns exist.
    score_mask = pd.Series(True, index=df.index)

    if "team_score" in df.columns:
        score_mask &= df["team_score"].between(0, 200, inclusive="both")
    if "opponent_score" in df.columns:
        score_mask &= df["opponent_score"].between(0, 200, inclusive="both")

    df = df.loc[score_mask].copy()

    # ------------------------------------------------------------------
    # 4. Filter to regular-season games if season_type exists
    # ------------------------------------------------------------------
    df = _filter_regular_season(df)

    # Optionally enforce some convenient dtypes after cleaning
    if "is_home" in df.columns:
        df["is_home"] = df["is_home"].astype("Int64")
    if "won" in df.columns:
        df["won"] = df["won"].astype("Int64")

    return df


def validate_team_games(team_games: pd.DataFrame) -> Dict[str, int]:
    """
    Run data quality checks on a team_games DataFrame.

    Returns a summary dict with:
      - num_rows: total number of rows.
      - num_unique_games: number of unique game_id values.
      - num_duplicate_game_team_rows: count of duplicate (game_id, team_id) pairs.
      - num_invalid_scores: rows where team_score or opponent_score is outside [0, 200].
      - num_missing_critical_fields: rows with missing any of (game_id, team_id, date).

    This function does not modify the input DataFrame.
    """
    df = team_games

    num_rows = len(df)

    # Unique games
    if "game_id" in df.columns:
        num_unique_games = df["game_id"].nunique(dropna=True)
    else:
        num_unique_games = 0

    # Duplicate game/team pairs
    if "game_id" in df.columns and "team_id" in df.columns:
        dup_mask = df.duplicated(subset=["game_id", "team_id"], keep="first")
        num_duplicate_game_team_rows = int(dup_mask.sum())
    else:
        num_duplicate_game_team_rows = 0

    # Invalid scores
    invalid_score_mask = pd.Series(False, index=df.index)

    if "team_score" in df.columns:
        invalid_score_mask |= ~df["team_score"].between(0, 200, inclusive="both")
    if "opponent_score" in df.columns:
        invalid_score_mask |= ~df["opponent_score"].between(0, 200, inclusive="both")

    num_invalid_scores = int(invalid_score_mask.sum())

    # Missing critical fields
    existing_critical = [c for c in CRITICAL_FIELDS if c in df.columns]
    if existing_critical:
        missing_mask = df[existing_critical].isna().any(axis=1)
        num_missing_critical_fields = int(missing_mask.sum())
    else:
        num_missing_critical_fields = 0

    return {
        "num_rows": int(num_rows),
        "num_unique_games": int(num_unique_games),
        "num_duplicate_game_team_rows": int(num_duplicate_game_team_rows),
        "num_invalid_scores": int(num_invalid_scores),
        "num_missing_critical_fields": int(num_missing_critical_fields),
    }
