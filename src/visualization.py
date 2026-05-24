"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Create a simple comparison chart for baseline and improved models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = metrics_df.set_index("model")[["precision", "recall", "f1", "roc_auc"]]
    ax = plot_df.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Procurement demand surge risk model comparison")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_risk_scores(test_frame: pd.DataFrame, probabilities, output_path: Path, title: str) -> None:
    """Plot predicted risk scores over the temporal test period."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = test_frame[["month", "surge_risk"]].copy()
    frame["predicted_risk"] = probabilities
    monthly = frame.groupby("month", as_index=False).agg(
        observed_surge_rate=("surge_risk", "mean"),
        predicted_risk=("predicted_risk", "mean"),
    )
    ax = monthly.plot(x="month", y=["observed_surge_rate", "predicted_risk"], figsize=(8, 4), marker="o")
    ax.set_title(title)
    ax.set_ylabel("Rate / score")
    ax.set_xlabel("Month")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
