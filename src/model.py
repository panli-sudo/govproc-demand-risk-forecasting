"""Improved lightweight model for procurement demand surge risk prediction."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def build_improved_model() -> RandomForestClassifier:
    """Build a nonlinear model that can capture interactions among risk drivers."""
    return RandomForestClassifier(
        n_estimators=180,
        max_depth=7,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
