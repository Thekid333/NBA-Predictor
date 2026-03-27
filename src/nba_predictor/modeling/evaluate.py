from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


def evaluate_model(model: Any, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> Dict[str, float]:
    """
    Compute accuracy, log loss, and ROC AUC for a binary classifier.

    Parameters
    ----------
    model :
        Fitted scikit-learn estimator / pipeline with predict and predict_proba
        (or decision_function) methods.
    X : array-like or DataFrame
        Feature matrix to evaluate on.
    y : array-like
        True binary labels (0/1 or {False, True}).

    Returns
    -------
    Dict[str, float]
        Dictionary like:
            {
                "accuracy": ...,
                "log_loss": ...,
                "roc_auc": ...,
            }
    """
    # Convert y to a flat array for metric functions.
    y_true = np.asarray(y)

    # Predicted class labels
    y_pred = model.predict(X)
    acc = float(accuracy_score(y_true, y_pred))

    # Predicted probabilities or scores for the positive class
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        # Assume binary classification; take probability of positive class (index 1).
        if proba.shape[1] == 2:
            y_scores = proba[:, 1]
        else:
            # Fallback: if more than two classes for some reason, use argmax as score proxy.
            y_scores = proba.max(axis=1)
    elif hasattr(model, "decision_function"):
        y_scores = model.decision_function(X)
    else:
        raise ValueError(
            "Model must implement predict_proba or decision_function to compute "
            "log loss and ROC AUC."
        )

    # Log loss and ROC AUC
    # For log_loss, we prefer probabilities on [0, 1]. If y_scores is not bounded,
    # log_loss will still work but may be less interpretable.
    # If we have only decision_function, we pass scores directly and let log_loss handle it.
    # When using predict_proba (standard case for LogisticRegression), this is fine.
    try:
        ll = float(log_loss(y_true, y_scores, labels=[0, 1]))
    except ValueError:
        # Fallback: if labels are not exactly {0,1}, let log_loss infer them.
        ll = float(log_loss(y_true, y_scores))

    # ROC AUC requires both classes present; if not, sklearn will raise.
    try:
        auc = float(roc_auc_score(y_true, y_scores))
    except ValueError:
        # If ROC AUC cannot be computed (e.g., only one class present), fall back to NaN.
        auc = float("nan")

    return {
        "accuracy": acc,
        "log_loss": ll,
        "roc_auc": auc,
    }
