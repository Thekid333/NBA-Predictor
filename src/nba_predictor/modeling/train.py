from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import evaluate_model


class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    Simple transformer that selects a subset of columns from a pandas DataFrame.

    This allows us to keep the Pipeline interface clean:
      Pipeline([
        ("select", ColumnSelector(feature_cols)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(...)),
      ])

    Assumes X is a pandas DataFrame at transform time.
    """

    def __init__(self, columns: Sequence[str]):
        self.columns: List[str] = list(columns)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnSelector":
        # Nothing to learn; just store column names.
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        # Return a 2D numpy array with only the selected columns.
        return X.loc[:, self.columns].to_numpy()


def train_baseline_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "home_win",
) -> Tuple[Pipeline, Dict[str, float]]:
    """
    Build and train a baseline scikit-learn pipeline:

      - ColumnSelector for feature_cols
      - StandardScaler
      - LogisticRegression (balanced class weights)

    Then evaluate on val_df using evaluate_model.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data, including feature_cols and target_col.
    val_df : pd.DataFrame
        Validation data, including feature_cols and target_col.
    feature_cols : sequence of str
        Names of the feature columns to use as model inputs.
    target_col : str, default "home_win"
        Name of the binary target column (0/1).

    Returns
    -------
    model : sklearn.pipeline.Pipeline
        Fitted pipeline.
    metrics : Dict[str, float]
        Validation metrics computed by evaluate_model:
          {"accuracy": ..., "log_loss": ..., "roc_auc": ...}
    """
    feature_cols = list(feature_cols)

    # ------------------------------------------------------------------
    # Drop rows with missing target or feature values
    # ------------------------------------------------------------------
    train_df_clean = train_df.dropna(subset=feature_cols + [target_col]).copy()
    val_df_clean = val_df.dropna(subset=feature_cols + [target_col]).copy()

    if train_df_clean.empty:
        raise ValueError("Training DataFrame is empty after dropping rows with NaN values.")
    if val_df_clean.empty:
        raise ValueError("Validation DataFrame is empty after dropping rows with NaN values.")

    # Ensure binary target is numeric 0/1
    y_train = train_df_clean[target_col].astype(int)
    y_val = val_df_clean[target_col].astype(int)

    # ------------------------------------------------------------------
    # Build the pipeline
    # ------------------------------------------------------------------
    pipeline = Pipeline(
        steps=[
            ("select", ColumnSelector(feature_cols)),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # Fit on training data
    # ------------------------------------------------------------------
    pipeline.fit(train_df_clean, y_train)

    # ------------------------------------------------------------------
    # Evaluate on validation data
    # ------------------------------------------------------------------
    metrics = evaluate_model(pipeline, val_df_clean, y_val)

    return pipeline, metrics


# ---------------------------------------------------------------------------
# Model persistence utilities
# ---------------------------------------------------------------------------

def save_model(model: Pipeline, feature_cols: Sequence[str], path: str | Path) -> None:
    """
    Save a fitted model and its metadata to disk.

    - The model is saved using joblib to `path`.
    - A JSON metadata file is written next to it, containing:
        * feature_cols: the list of feature columns used for training.
        * training_seasons: optional seasons if present on the model as
          `model.training_seasons` (otherwise omitted).

    Example
    -------
    >>> save_model(model, feature_cols, "models/baseline.pkl")
    # Writes:
    #   models/baseline.pkl
    #   models/baseline.json
    """
    model_path = Path(path).resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the model
    joblib.dump(model, model_path)

    # Build metadata dict
    metadata: Dict[str, Any] = {
        "feature_cols": list(feature_cols),
        "model_class": type(model).__name__,
        "model_module": type(model).__module__,
    }

    # If caller attached training_seasons to the model, persist it as well.
    # You can do, for example:
    #   model.training_seasons = [2005, 2006, 2007]
    # before calling save_model.
    training_seasons = getattr(model, "training_seasons", None)
    if training_seasons is not None:
        # Convert to a plain list for JSON-serializability.
        metadata["training_seasons"] = list(training_seasons)

    # Save metadata as JSON next to the model, with the same base name.
    meta_path = model_path.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def load_model_and_metadata(path: str | Path) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Load a model and its metadata previously saved by `save_model`.

    Parameters
    ----------
    path : str or Path
        Path to the serialized model file (e.g., 'models/baseline.pkl').

    Returns
    -------
    (model, metadata) : (Pipeline, dict)
        The loaded scikit-learn Pipeline and a metadata dictionary containing
        at least:
          - feature_cols: list[str]
          - model_class, model_module
          - optionally training_seasons
    """
    model_path = Path(path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    meta_path = model_path.with_suffix(".json")
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Metadata JSON file not found next to model: {meta_path}"
        )

    # Load model
    model: Pipeline = joblib.load(model_path)

    # Load metadata
    with meta_path.open("r", encoding="utf-8") as f:
        metadata: Dict[str, Any] = json.load(f)

    return model, metadata
