"""Baseline model for procurement demand surge risk prediction."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def build_baseline_model(use_dummy: bool = False):
    """Build a transparent baseline classifier.

    By default the baseline is logistic regression, which provides a simple
    linear benchmark. Set use_dummy=True for a majority-class sanity check.
    """
    if use_dummy:
        return DummyClassifier(strategy="most_frequent")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
