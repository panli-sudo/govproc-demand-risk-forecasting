"""Basic smoke tests for the research prototype."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import generate_synthetic_procurement_data
from src.preprocessing import create_features, get_feature_columns, temporal_train_test_split
from src.baseline import build_baseline_model
from src.model import build_improved_model


def test_data_generation_has_expected_columns():
    df = generate_synthetic_procurement_data(n_months=12, random_state=7)
    expected = {"month", "agency", "category", "demand_units", "total_spend", "lead_time_days"}
    assert expected.issubset(df.columns)
    assert len(df) > 0


def test_feature_engineering_and_split_are_valid():
    df = generate_synthetic_procurement_data(n_months=18, random_state=7)
    features_df = create_features(df)
    train, test = temporal_train_test_split(features_df, test_months=4)
    feature_cols = get_feature_columns(features_df)
    assert "surge_risk" not in feature_cols
    assert len(train) > 0
    assert len(test) > 0


def test_models_fit_small_dataset():
    df = generate_synthetic_procurement_data(n_months=20, random_state=9)
    features_df = create_features(df)
    train, _ = temporal_train_test_split(features_df, test_months=4)
    feature_cols = get_feature_columns(features_df)
    X_train = train[feature_cols]
    y_train = train["surge_risk"]
    baseline = build_baseline_model()
    improved = build_improved_model()
    baseline.fit(X_train, y_train)
    improved.fit(X_train, y_train)
    assert hasattr(baseline, "predict")
    assert hasattr(improved, "predict")
