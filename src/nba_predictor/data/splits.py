from __future__ import annotations

from typing import Tuple

import pandas as pd


def split_by_season(
    features: pd.DataFrame,
    train_end: int,
    val_end: int,
    season_col: str = "season",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split features into (train_df, val_df, test_df) based on season:

      - train: season <= train_end
      - val:   train_end < season <= val_end
      - test:  season > val_end

    Parameters
    ----------
    features : pd.DataFrame
        Input feature table containing at least the season column.
    train_end : int
        Last season to include in the training set.
    val_end : int
        Last season to include in the validation set (must be >= train_end).
    season_col : str, default "season"
        Name of the column containing season identifiers.

    Returns
    -------
    (train_df, val_df, test_df) : tuple of pd.DataFrame
        Disjoint splits of the original DataFrame.

    Raises
    ------
    ValueError
        If the season column is missing or val_end < train_end.
    AssertionError
        If any row appears in more than one split or if rows are lost during splitting.
    """
    if season_col not in features.columns:
        raise ValueError(f"Column {season_col!r} not found in features DataFrame.")

    if val_end < train_end:
        raise ValueError("val_end must be greater than or equal to train_end.")

    df = features.copy()

    # Boolean masks for the three splits
    train_mask = df[season_col] <= train_end
    val_mask = (df[season_col] > train_end) & (df[season_col] <= val_end)
    test_mask = df[season_col] > val_end

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()
    test_df = df.loc[test_mask].copy()

    # ------------------------------------------------------------------
    # Sanity checks: each row appears in exactly one split
    # ------------------------------------------------------------------
    # 1. No rows lost or duplicated across splits (by count).
    total_split_rows = len(train_df) + len(val_df) + len(test_df)
    assert total_split_rows == len(df), (
        "Row count mismatch after splitting: "
        f"{total_split_rows} (splits) vs {len(df)} (original). "
        "This indicates overlap or dropped rows."
    )

    # 2. Explicitly ensure disjointness using indices.
    #    (Assumes original index uniquely identifies rows, which is typical
    #     for model-ready feature tables.)
    assert train_df.index.intersection(val_df.index).empty, (
        "Some rows appear in both train and validation splits."
    )
    assert train_df.index.intersection(test_df.index).empty, (
        "Some rows appear in both train and test splits."
    )
    assert val_df.index.intersection(test_df.index).empty, (
        "Some rows appear in both validation and test splits."
    )

    return train_df, val_df, test_df
