from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd

from .train import load_model_and_metadata


def _extract_window_sizes(feature_cols: List[str]) -> List[int]:
    """
    Infer rolling window sizes (N) from feature column names like:
      - home_points_for_last10
      - away_fg_pct_last5
      - rating_diff_last20
      - winrate_diff_last15
    """
    windows: Set[int] = set()
    pattern = re.compile(r"last(\d+)")
    for col in feature_cols:
        m = pattern.search(col)
        if m:
            windows.add(int(m.group(1)))
    return sorted(windows)


def _compute_team_rolling_features(
    history: pd.DataFrame,
    window_sizes: List[int],
) -> Dict[str, float]:
    """
    Given a history DataFrame for a single team (sorted by date),
    compute rolling summary features as of "now" (just before the next game):

      points_for_lastN      = mean(team_score over last N games)
      points_against_lastN  = mean(opponent_score over last N games)
      win_rate_lastN        = mean(won over last N games)
      fg_pct_lastN          = mean(fg_pct over last N games)
      3p_pct_lastN          = mean(3p_pct over last N games)
      tov_lastN             = mean(tov over last N games)

    If there are fewer than N games, we use all available games.
    If some base stat columns are missing, we fill those features with NaN.
    """
    if history.empty:
        raise ValueError("Cannot compute rolling features: no historical games for team.")

    # Ensure chronological order
    if "date" in history.columns:
        history = history.sort_values("date")

    feats: Dict[str, float] = {}

    for window in window_sizes:
        tail = history.tail(window)

        # points_for_lastN
        if "team_score" in tail.columns:
            feats[f"points_for_last{window}"] = float(tail["team_score"].mean())
        else:
            feats[f"points_for_last{window}"] = np.nan

        # points_against_lastN
        if "opponent_score" in tail.columns:
            feats[f"points_against_last{window}"] = float(tail["opponent_score"].mean())
        else:
            feats[f"points_against_last{window}"] = np.nan

        # win_rate_lastN
        if "won" in tail.columns:
            feats[f"win_rate_last{window}"] = float(tail["won"].mean())
        else:
            feats[f"win_rate_last{window}"] = np.nan

        # fg_pct_lastN
        if "fg_pct" in tail.columns:
            feats[f"fg_pct_last{window}"] = float(tail["fg_pct"].mean())
        else:
            feats[f"fg_pct_last{window}"] = np.nan

        # 3p_pct_lastN
        if "3p_pct" in tail.columns:
            feats[f"3p_pct_last{window}"] = float(tail["3p_pct"].mean())
        else:
            feats[f"3p_pct_last{window}"] = np.nan

        # tov_lastN
        if "tov" in tail.columns:
            feats[f"tov_last{window}"] = float(tail["tov"].mean())
        else:
            feats[f"tov_last{window}"] = np.nan

    return feats


def predict_game(
    home_team: str,
    away_team: str,
    date: str,
    team_games_path: str,
    model_path: str,
) -> Dict[str, Any]:
    """
    Load historical team_games_with_features (from Parquet),
    filter to games strictly before `date`,
    reconstruct the latest rolling features for both teams,
    load the trained model, build a single feature row,
    and return:
      {
        "home_team": home_team,
        "away_team": away_team,
        "date": date,
        "home_win_proba": float
      }

    Assumptions
    -----------
    - team_games_path points to a Parquet file with a long-format dataset similar to
      `team_games` output, including columns:
          team_name, team_score, opponent_score, won, fg_pct, 3p_pct, tov, date
      (and possibly precomputed rolling features, which we do not rely on here).
    - Team names in the data match the `home_team` and `away_team` strings.
    - model_path points to a model saved with `save_model` and accompanying metadata
      (including `feature_cols`).

    Notes
    -----
    - We recompute the latest rolling features for each team based on games strictly
      before `date`, using the same naming conventions as in training:
          points_for_lastN, points_against_lastN, win_rate_lastN, fg_pct_lastN,
          3p_pct_lastN, tov_lastN.
    - Then we construct a single game-level row with:
        - home_* and away_* features
        - matchup-level features like rating_diff_lastN and winrate_diff_lastN
      matching the feature columns used in the trained model.
    """
    team_games_path = str(team_games_path)
    model_path = str(model_path)

    # ------------------------------------------------------------------
    # Load historical team-games data
    # ------------------------------------------------------------------
    team_games = pd.read_parquet(team_games_path)

    # Ensure datetime comparison works
    team_games = team_games.copy()
    team_games["date"] = pd.to_datetime(team_games["date"])
    target_date = pd.to_datetime(date)

    # Use only games strictly before the prediction date
    history = team_games[team_games["date"] < target_date].copy()
    if history.empty:
        raise ValueError("No historical games before the specified date.")

    # Ensure we have the expected identifier column
    if "team_name" not in history.columns:
        raise ValueError("Expected 'team_name' column in team_games data.")

    # ------------------------------------------------------------------
    # Filter history for each team and compute rolling features
    # ------------------------------------------------------------------
    home_hist = history[history["team_name"] == home_team]
    away_hist = history[history["team_name"] == away_team]

    if home_hist.empty:
        raise ValueError(f"No historical games found for home_team={home_team!r} before {date}.")
    if away_hist.empty:
        raise ValueError(f"No historical games found for away_team={away_team!r} before {date}.")

    # ------------------------------------------------------------------
    # Load trained model and metadata (including feature_cols)
    # ------------------------------------------------------------------
    model, metadata = load_model_and_metadata(model_path)
    feature_cols = metadata.get("feature_cols")
    if feature_cols is None:
        raise ValueError("Metadata is missing 'feature_cols'. Cannot build feature row.")

    feature_cols = list(feature_cols)

    # Infer which rolling windows we need from feature column names
    window_sizes = _extract_window_sizes(feature_cols)

    # Compute per-team rolling stats as of the prediction date
    home_feats = _compute_team_rolling_features(home_hist, window_sizes)
    away_feats = _compute_team_rolling_features(away_hist, window_sizes)

    # ------------------------------------------------------------------
    # Build a single game-level feature row matching the training schema
    # ------------------------------------------------------------------
    row: Dict[str, Any] = {}

    # Identity fields (not necessarily used in model features, but nice to keep)
    row["home_team_name"] = home_team
    row["away_team_name"] = away_team
    row["date"] = target_date
    # Season can be inferred from the year of the date (approximate)
    row["season"] = target_date.year

    # Initialize all feature columns with NaN to ensure they exist
    for col in feature_cols:
        row[col] = np.nan

    # Helper regexes
    rating_diff_re = re.compile(r"rating_diff_last(\d+)$")
    winrate_diff_re = re.compile(r"winrate_diff_last(\d+)$")
    home_prefix = "home_"
    away_prefix = "away_"

    for col in feature_cols:
        # Match matchup-level difference features first
        m_rating = rating_diff_re.match(col)
        m_winrate = winrate_diff_re.match(col)

        if m_rating:
            # rating_diff_lastN = (home_net - away_net)
            window = int(m_rating.group(1))
            pf_h = home_feats.get(f"points_for_last{window}", np.nan)
            pa_h = home_feats.get(f"points_against_last{window}", np.nan)
            pf_a = away_feats.get(f"points_for_last{window}", np.nan)
            pa_a = away_feats.get(f"points_against_last{window}", np.nan)

            home_net = pf_h - pa_h if (pf_h is not np.nan and pa_h is not np.nan) else np.nan
            away_net = pf_a - pa_a if (pf_a is not np.nan and pa_a is not np.nan) else np.nan
            row[col] = home_net - away_net if (
                home_net is not np.nan and away_net is not np.nan
            ) else np.nan
            continue

        if m_winrate:
            # winrate_diff_lastN = home_win_rate_lastN - away_win_rate_lastN
            window = int(m_winrate.group(1))
            wr_h = home_feats.get(f"win_rate_last{window}", np.nan)
            wr_a = away_feats.get(f"win_rate_last{window}", np.nan)
            row[col] = wr_h - wr_a if (
                wr_h is not np.nan and wr_a is not np.nan
            ) else np.nan
            continue

        # Home-prefixed features: map to home_feats[base_name]
        if col.startswith(home_prefix):
            base = col[len(home_prefix) :]  # e.g. "points_for_last10"
            if base in home_feats:
                row[col] = home_feats[base]
            continue

        # Away-prefixed features: map to away_feats[base_name]
        if col.startswith(away_prefix):
            base = col[len(away_prefix) :]
            if base in away_feats:
                row[col] = away_feats[base]
            continue

        # Any other features (if present) we leave as NaN, or you can add
        # custom handling here if you later introduce more feature types.

    # Build a single-row DataFrame in the same spirit as game_features
    features_df = pd.DataFrame([row])

    # ------------------------------------------------------------------
    # Use the model to predict home win probability
    # ------------------------------------------------------------------
    if not hasattr(model, "predict_proba"):
        raise ValueError("Loaded model does not implement predict_proba().")

    proba = model.predict_proba(features_df)
    if proba.shape[1] != 2:
        raise ValueError("Model is not a binary classifier (predict_proba output != 2 columns).")

    home_win_proba = float(proba[0, 1])

    return {
        "home_team": home_team,
        "away_team": away_team,
        "date": target_date.date().isoformat(),
        "home_win_proba": home_win_proba,
    }
