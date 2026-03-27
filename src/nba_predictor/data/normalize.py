from __future__ import annotations

from typing import List

import pandas as pd


def create_team_games(raw_games: pd.DataFrame) -> pd.DataFrame:
    """
    Convert wide raw_games (one row per game with home_*/away_* columns)
    into long format with one row per (team, game).

    Output columns include:
      game_id, season, date,
      team_id, team_name, opponent_id, opponent_name,
      is_home, team_score, opponent_score, won,
      and unified stat columns:
        fgm, fga, fg_pct, 3pm, 3pa, 3p_pct, ftm, fta, ft_pct,
        oreb, dreb, reb, ast, stl, blk, tov, pf.

    Notes
    -----
    - If `home_team_id` / `away_team_id` columns are present in raw_games,
      they are used for team_id / opponent_id. Otherwise, team_name is used
      as the identifier.
    - `is_home` and `won` are encoded as integers {0, 1}.
    - The result is sorted by team_id, then date, then game_id.
    """
    df = raw_games.copy()

    # ------------------------------------------------------------------
    # Determine which columns to use for team IDs (IDs vs names).
    # ------------------------------------------------------------------
    home_team_id_col = "home_team_id" if "home_team_id" in df.columns else None
    away_team_id_col = "away_team_id" if "away_team_id" in df.columns else None

    # If IDs are missing, fall back to names as IDs.
    def home_id_series() -> pd.Series:
        if home_team_id_col is not None:
            return df[home_team_id_col]
        return df["home_team_name"]

    def away_id_series() -> pd.Series:
        if away_team_id_col is not None:
            return df[away_team_id_col]
        return df["away_team_name"]

    # ------------------------------------------------------------------
    # Unified stat columns we want on the long-format output.
    # ------------------------------------------------------------------
    stat_cols: List[str] = [
        "fgm",
        "fga",
        "fg_pct",
        "3pm",
        "3pa",
        "3p_pct",
        "ftm",
        "fta",
        "ft_pct",
        "oreb",
        "dreb",
        "reb",
        "ast",
        "stl",
        "blk",
        "tov",
        "pf",
    ]

    # ------------------------------------------------------------------
    # Build home-side rows
    # ------------------------------------------------------------------
    home_base = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "date": df["date"],
            "team_id": home_id_series(),
            "team_name": df["home_team_name"],
            "opponent_id": away_id_series(),
            "opponent_name": df["away_team_name"],
            "is_home": 1,  # home rows
            "team_score": df["home_score"],
            "opponent_score": df["away_score"],
        }
    )

    # Determine home won/loss. Prefer existing home_win if present.
    if "home_win" in df.columns:
        home_base["won"] = df["home_win"]
    else:
        home_base["won"] = (df["home_score"] > df["away_score"]).astype(int)

    # Attach unified stat columns for home side.
    for stat in stat_cols:
        col_name = f"home_{stat}"
        if col_name in df.columns:
            home_base[stat] = df[col_name]
        else:
            # If a particular stat column is missing for some seasons,
            # fill with NaN to keep schema consistent.
            home_base[stat] = pd.NA

    # ------------------------------------------------------------------
    # Build away-side rows
    # ------------------------------------------------------------------
    away_base = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "date": df["date"],
            "team_id": away_id_series(),
            "team_name": df["away_team_name"],
            "opponent_id": home_id_series(),
            "opponent_name": df["home_team_name"],
            "is_home": 0,  # away rows
            "team_score": df["away_score"],
            "opponent_score": df["home_score"],
        }
    )

    # Away won is 1 when home did not win (assuming no ties).
    if "home_win" in df.columns:
        away_base["won"] = 1 - df["home_win"]
    else:
        away_base["won"] = (df["away_score"] > df["home_score"]).astype(int)

    # Attach unified stat columns for away side.
    for stat in stat_cols:
        col_name = f"away_{stat}"
        if col_name in df.columns:
            away_base[stat] = df[col_name]
        else:
            away_base[stat] = pd.NA

    # ------------------------------------------------------------------
    # Combine home and away into one long-format DataFrame.
    # ------------------------------------------------------------------
    team_games = pd.concat([home_base, away_base], ignore_index=True)

    # Enforce some convenient dtypes.
    # Use pandas nullable integer dtype for won/is_home to allow NA if any.
    team_games["is_home"] = team_games["is_home"].astype("Int64")
    team_games["won"] = team_games["won"].astype("Int64")

    # Treat IDs and names as strings.
    team_games["team_id"] = team_games["team_id"].astype("string")
    team_games["opponent_id"] = team_games["opponent_id"].astype("string")
    team_games["team_name"] = team_games["team_name"].astype("string")
    team_games["opponent_name"] = team_games["opponent_name"].astype("string")

    # ------------------------------------------------------------------
    # Sort by team_id then date (and game_id for deterministic ordering).
    # ------------------------------------------------------------------
    sort_cols = ["team_id"]
    if "date" in team_games.columns:
        sort_cols.append("date")
    if "game_id" in team_games.columns:
        sort_cols.append("game_id")

    team_games = team_games.sort_values(sort_cols).reset_index(drop=True)

    return team_games
