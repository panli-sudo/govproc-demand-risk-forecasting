"""Run the complete reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_procurement_data
from src.evaluation import evaluate_classifier, metrics_to_frame, save_metrics
from src.model import build_improved_model
from src.preprocessing import create_features, get_feature_columns, temporal_train_test_split
from src.visualization import plot_metric_comparison, plot_risk_scores


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "synthetic_procurement_monthly.csv"
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    raw = generate_synthetic_procurement_data(output_path=data_path, n_months=48, random_state=42)
    engineered = create_features(raw)
    train, test = temporal_train_test_split(engineered, test_months=8)
    features = get_feature_columns(engineered)

    X_train, y_train = train[features], train["surge_risk"]
    X_test, y_test = test[features], test["surge_risk"]

    baseline = build_baseline_model()
    improved = build_improved_model()

    baseline.fit(X_train, y_train)
    improved.fit(X_train, y_train)

    baseline_metrics, baseline_probs = evaluate_classifier(baseline, X_test, y_test)
    improved_metrics, improved_probs = evaluate_classifier(improved, X_test, y_test)

    all_metrics = {
        "baseline_logistic_regression": baseline_metrics,
        "improved_random_forest": improved_metrics,
    }
    save_metrics(all_metrics, outputs_dir / "metrics.json")
    metrics_df = metrics_to_frame(all_metrics)
    metrics_df.to_csv(outputs_dir / "metrics.csv", index=False)

    plot_metric_comparison(metrics_df, outputs_dir / "metric_comparison.png")
    plot_risk_scores(test, improved_probs, outputs_dir / "risk_scores_over_time.png", "Improved model: average monthly surge risk")

    print("Experiment complete.")
    print(f"Synthetic data saved to: {data_path.relative_to(PROJECT_ROOT)}")
    print(f"Metrics saved to: {(outputs_dir / 'metrics.json').relative_to(PROJECT_ROOT)}")
    print(metrics_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
