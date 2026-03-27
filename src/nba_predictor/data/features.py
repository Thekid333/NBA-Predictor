from __future__ import annotations

import re
from typing import List

import pandas as pd


def add_team_rolling_features(team_games: pd.DataFrame, window_sizes: List[int]) -> pd.DataFrame:
    """
    For each team_id, sorted by date, compute rolling features for each window in window_sizes:
      - points_for_lastN
      - points_against_lastN
      - win_rate_lastN
      - fg_pct_lastN
      - 3p_pct_lastN
      - tov_lastN

    Implementation details
    ----------------------
    - Uses only past games for each row to avoid label leakage:
        * For each team_id, the base series is shifted by 1 before rolling.
          That means the current game's stats are NOT included in its own features.
    - Sorting
        * The DataFrame is sorted by (team_id, date, game_id) if those columns exist.
          If `game_id` is missing, sorting falls back to (team_id, date).
          If `date` is missing, sorting is by team_id only.
        * It assumes `date` is either a proper datetime or an ISO string "YYYY-MM-DD"
          so lexical sorting preserves chronological order.

    Parameters
    ----------
    team_games : pd.DataFrame
        Long-format DataFrame with one row per (team, game), as produced by
        create_team_games. Expected columns:
          - team_id, date, game_id (recommended)
          - team_score, opponent_score, won
          - fg_pct, 3p_pct, tov
    window_sizes : list[int]
        Rolling window sizes (in number of games) to compute.

    Returns
    -------
    pd.DataFrame
        A copy of team_games with additional rolling feature columns:
          - points_for_last{N}
          - points_against_last{N}
          - win_rate_last{N}
          - fg_pct_last{N}
          - 3p_pct_last{N}
          - tov_last{N}

        Each uses a rolling mean over the previous N games (min_periods=1).
    """
    df = team_games.copy()

    # ------------------------------------------------------------------
    # Ensure deterministic time ordering within each team
    # ------------------------------------------------------------------
    sort_cols: List[str] = ["team_id"]
    if "date" in df.columns:
        sort_cols.append("date")
    if "game_id" in df.columns:
        sort_cols.append("game_id")

    df = df.sort_values(sort_cols).reset_index(drop=True)

    # Helper: shifted rolling mean within each team
    def _shifted_rolling_mean(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        # Shift by 1 to exclude the current game's stats (no label leakage)
        return series.shift(1).rolling(window=window, min_periods=1).mean()

    # ------------------------------------------------------------------
    # For each window, compute features per team
    # ------------------------------------------------------------------
    has_team_score = "team_score" in df.columns
    has_opponent_score = "opponent_score" in df.columns
    has_won = "won" in df.columns
    has_fg_pct = "fg_pct" in df.columns
    has_3p_pct = "3p_pct" in df.columns
    has_tov = "tov" in df.columns

    grouped = df.groupby("team_id", sort=False)

    for window in window_sizes:
        if has_team_score:
            df[f"points_for_last{window}"] = grouped["team_score"].transform(
                lambda s, w=window: _shifted_rolling_mean(s, w)
            )

        if has_opponent_score:
            df[f"points_against_last{window}"] = grouped["opponent_score"].transform(
                lambda s, w=window: _shifted_rolling_mean(s, w)
            )

        if has_won:
            df[f"win_rate_last{window}"] = grouped["won"].transform(
                lambda s, w=window: _shifted_rolling_mean(s, w)
            )

        if has_fg_pct:
            df[f"fg_pct_last{window}"] = grouped["fg_pct"].transform(
                lambda s, w=window: _shifted_rolling_mean(s, w)
            )

        if has_3p_pct:
            df[f"3p_pct_last{window}"] = grouped["3p_pct"].transform(
                lambda s, w=window: _shifted_rolling_mean(s, w)
            )

        if has_tov:
            df[f"tov_last{window}"] = grouped["tov"].transform(
                lambda s, w=window: _shifted_rolling_mean(s, w)
            )

    # Final sort: keep the same ordering convention (team_id then date then game_id)
    df = df.sort_values(sort_cols).reset_index(drop=True)

    return df


def build_game_features(team_games_with_features: pd.DataFrame) -> pd.DataFrame:
    """
    Starting from the long team_games_with_features (two rows per game: one home, one away),
    build a wide game-level DataFrame with:
      - identity: game_id, season, date, home_team_name, away_team_name
      - label: home_win
      - feature columns: home_* and away_* (for all rolling/stat features)
      - matchup features like rating_diff_lastN and winrate_diff_lastN

    Assumptions
    -----------
    - `team_games_with_features` has exactly two rows per game_id:
        * one with is_home == 1 (home team)
        * one with is_home == 0 (away team)
    - Columns include (at minimum):
        game_id, season, date, team_id, team_name, opponent_id, opponent_name,
        is_home, won, and various stat/rolling feature columns such as:
        points_for_lastN, points_against_lastN, win_rate_lastN, fg_pct_lastN, etc.

    The function:
      1. Splits into home and away subsets based on is_home.
      2. Renames home/away columns to home_* / away_*.
      3. Merges the two rows per game_id into a single wide row.
      4. Derives matchup-level features:
           rating_diff_lastN = (home_net_rating_lastN - away_net_rating_lastN)
           winrate_diff_lastN = home_win_rate_lastN - away_win_rate_lastN
         where net_rating_lastN is (points_for_lastN - points_against_lastN).
      5. Sorts by date, then game_id.
    """
    df = team_games_with_features.copy()

    if "is_home" not in df.columns:
        raise ValueError("Expected column 'is_home' in team_games_with_features.")

    # ------------------------------------------------------------------
    # Ensure deterministic ordering (not strictly required, but nice)
    # ------------------------------------------------------------------
    sort_cols: List[str] = []
    if "date" in df.columns:
        sort_cols.append("date")
    if "game_id" in df.columns:
        sort_cols.append("game_id")
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Identify base columns vs feature columns
    # ------------------------------------------------------------------
    base_cols = [
        "game_id",
        "season",
        "date",
        "team_id",
        "team_name",
        "opponent_id",
        "opponent_name",
        "is_home",
        "won",
    ]
    base_cols_present = [c for c in base_cols if c in df.columns]
    feature_cols = [c for c in df.columns if c not in base_cols_present]

    # ------------------------------------------------------------------
    # Build home-side frame (one row per game)
    # ------------------------------------------------------------------
    home_mask = df["is_home"] == 1
    home = df.loc[home_mask, base_cols_present + feature_cols].copy()

    # Rename identity / label columns for home
    rename_home = {}
    if "team_id" in home.columns:
        rename_home["team_id"] = "home_team_id"
    if "team_name" in home.columns:
        rename_home["team_name"] = "home_team_name"
    if "opponent_id" in home.columns:
        rename_home["opponent_id"] = "away_team_id"
    if "opponent_name" in home.columns:
        rename_home["opponent_name"] = "away_team_name"
    if "won" in home.columns:
        rename_home["won"] = "home_win"

    home = home.rename(columns=rename_home)

    # We no longer need is_home in the wide game frame
    if "is_home" in home.columns:
        home = home.drop(columns=["is_home"])

    # Prefix all feature columns with "home_"
    for c in feature_cols:
        if c in home.columns:
            home.rename(columns={c: f"home_{c}"}, inplace=True)

    # ------------------------------------------------------------------
    # Build away-side frame (one row per game)
    # ------------------------------------------------------------------
    away_mask = df["is_home"] == 0
    # For away we only need game_id + team identity + features;
    # we do not need opponent_* or won here (label is defined by home).
    base_cols_away = ["game_id", "team_id", "team_name"]
    base_cols_away_present = [c for c in base_cols_away if c in df.columns]

    away = df.loc[away_mask, base_cols_away_present + feature_cols].copy()

    rename_away = {}
    if "team_id" in away.columns:
        rename_away["team_id"] = "away_team_id"
    if "team_name" in away.columns:
        rename_away["team_name"] = "away_team_name"

    away = away.rename(columns=rename_away)

    # Prefix feature columns with "away_"
    for c in feature_cols:
        if c in away.columns:
            away.rename(columns={c: f"away_{c}"}, inplace=True)

    # ------------------------------------------------------------------
    # Merge home and away rows into single wide game-level rows
    # ------------------------------------------------------------------
    games = pd.merge(
        home,
        away,
        on="game_id",
        how="inner",
        validate="one_to_one",
    )

    # Ensure types for label/identities
    if "home_win" in games.columns:
        games["home_win"] = games["home_win"].astype("Int64")

    # ------------------------------------------------------------------
    # Derive matchup features:
    #   - rating_diff_lastN
    #   - winrate_diff_lastN
    #
    # rating_diff_lastN uses net rating for each side:
    #   home_net_rating_lastN = home_points_for_lastN - home_points_against_lastN
    #   away_net_rating_lastN = away_points_for_lastN - away_points_against_lastN
    #   rating_diff_lastN = home_net_rating_lastN - away_net_rating_lastN
    #
    # winrate_diff_lastN = home_win_rate_lastN - away_win_rate_lastN
    # ------------------------------------------------------------------
    # Find all Ns for which we have home_points_for_lastN
    rating_windows = set()
    for col in games.columns:
        m = re.match(r"home_points_for_last(\d+)$", col)
        if m:
            rating_windows.add(int(m.group(1)))

    for window in sorted(rating_windows):
        hp_for = f"home_points_for_last{window}"
        hp_against = f"home_points_against_last{window}"
        aw_for = f"away_points_for_last{window}"
        aw_against = f"away_points_against_last{window}"

        if all(c in games.columns for c in (hp_for, hp_against, aw_for, aw_against)):
            home_net_col = f"home_net_rating_last{window}"
            away_net_col = f"away_net_rating_last{window}"
            diff_col = f"rating_diff_last{window}"

            games[home_net_col] = games[hp_for] - games[hp_against]
            games[away_net_col] = games[aw_for] - games[aw_against]
            games[diff_col] = games[home_net_col] - games[away_net_col]

    # Now win-rate differences
    winrate_windows = set()
    for col in games.columns:
        m = re.match(r"home_win_rate_last(\d+)$", col)
        if m:
            winrate_windows.add(int(m.group(1)))

    for window in sorted(winrate_windows):
        hwr = f"home_win_rate_last{window}"
        awr = f"away_win_rate_last{window}"
        if hwr in games.columns and awr in games.columns:
            games[f"winrate_diff_last{window}"] = games[hwr] - games[awr]

    # ------------------------------------------------------------------
    # Final ordering: sort by date then game_id
    # ------------------------------------------------------------------
    sort_cols_games: List[str] = []
    if "date" in games.columns:
        sort_cols_games.append("date")
    if "game_id" in games.columns:
        sort_cols_games.append("game_id")

    if sort_cols_games:
        games = games.sort_values(sort_cols_games).reset_index(drop=True)

    return games
