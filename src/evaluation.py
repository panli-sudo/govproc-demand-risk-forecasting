"""Evaluation utilities for demand surge risk models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Dict[str, float], np.ndarray]:
    """Evaluate a fitted classifier using threshold-based and ranking metrics."""
    predictions = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]
    else:
        probabilities = predictions.astype(float)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)) if len(set(y_test)) > 1 else float("nan"),
    }
    return metrics, probabilities


def save_metrics(metrics: Dict[str, Dict[str, float]], output_path: Path) -> None:
    """Save experiment metrics as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def metrics_to_frame(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert nested metric dictionary to a tidy dataframe."""
    return pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
