"""Feature engineering for procurement demand surge risk prediction."""

from __future__ import annotations

import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged, rolling, and calendar features.

    The target is whether next-month demand is at least 20% above the recent
    3-month rolling average for the same agency-category pair.
    """
    data = df.copy()
    data["month"] = pd.to_datetime(data["month"])
    data = data.sort_values(["agency", "category", "month"]).reset_index(drop=True)
    group_cols = ["agency", "category"]

    grouped = data.groupby(group_cols, group_keys=False)
    data["demand_lag_1"] = grouped["demand_units"].shift(1)
    data["demand_lag_2"] = grouped["demand_units"].shift(2)
    data["spend_lag_1"] = grouped["total_spend"].shift(1)
    data["lead_time_lag_1"] = grouped["lead_time_days"].shift(1)
    data["demand_roll_mean_3"] = grouped["demand_units"].transform(lambda s: s.shift(1).rolling(3).mean())
    data["demand_roll_std_3"] = grouped["demand_units"].transform(lambda s: s.shift(1).rolling(3).std())
    data["next_month_demand"] = grouped["demand_units"].shift(-1)

    data["surge_risk"] = (data["next_month_demand"] > 1.20 * data["demand_roll_mean_3"]).astype(int)
    data["month_num"] = data["month"].dt.month
    data["quarter"] = data["month"].dt.quarter
    data["is_fiscal_year_end"] = data["month_num"].isin([10, 11, 12]).astype(int)

    data = pd.get_dummies(data, columns=["agency", "category"], drop_first=False)
    data = data.dropna().reset_index(drop=True)
    return data


def temporal_train_test_split(data: pd.DataFrame, test_months: int = 8):
    """Split engineered data by time to reduce look-ahead leakage."""
    cutoff = data["month"].max() - pd.DateOffset(months=test_months)
    train = data[data["month"] <= cutoff].copy()
    test = data[data["month"] > cutoff].copy()
    return train, test


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    """Return model feature columns, excluding labels and identifiers."""
    excluded = {"month", "surge_risk", "next_month_demand"}
    return [c for c in data.columns if c not in excluded]
