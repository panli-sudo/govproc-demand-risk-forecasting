"""Synthetic data generation for public-procurement demand surge risk forecasting.

The generated data mimics monthly procurement demand by item category and agency.
It is synthetic and should not be interpreted as evidence about any real agency,
supplier, or procurement market.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


CATEGORIES = [
    "medical_supplies",
    "it_equipment",
    "office_supplies",
    "road_maintenance",
    "emergency_goods",
    "public_safety",
]
AGENCIES = ["city_health", "transport", "education", "public_safety", "general_services"]


def generate_synthetic_procurement_data(
    output_path: Optional[Path] = None,
    n_months: int = 48,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a monthly panel dataset for procurement demand-risk experiments.

    Parameters
    ----------
    output_path:
        Optional CSV path. If provided, the parent folder is created and data is saved.
    n_months:
        Number of monthly observations per agency-category pair.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Synthetic monthly procurement observations.
    """
    rng = np.random.default_rng(random_state)
    months = pd.date_range("2020-01-01", periods=n_months, freq="MS")

    rows = []
    category_base = {
        "medical_supplies": 160,
        "it_equipment": 95,
        "office_supplies": 70,
        "road_maintenance": 120,
        "emergency_goods": 50,
        "public_safety": 90,
    }
    category_volatility = {
        "medical_supplies": 0.22,
        "it_equipment": 0.18,
        "office_supplies": 0.12,
        "road_maintenance": 0.20,
        "emergency_goods": 0.35,
        "public_safety": 0.16,
    }

    for agency in AGENCIES:
        agency_scale = rng.uniform(0.75, 1.25)
        for category in CATEGORIES:
            base = category_base[category] * agency_scale
            volatility = category_volatility[category]
            supplier_concentration = np.clip(rng.normal(0.45, 0.18), 0.10, 0.90)
            avg_lead_time = np.clip(rng.normal(18, 5), 7, 35)

            for t, month in enumerate(months):
                seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * (month.month / 12))
                fiscal_year_end = 1.20 if month.month in [10, 11, 12] else 1.00
                emergency_flag = int(rng.random() < (0.05 if category != "emergency_goods" else 0.15))
                policy_change_flag = int((month.year == 2022 and month.month in [4, 5, 6]) or rng.random() < 0.025)
                disruption_index = np.clip(
                    0.25 * supplier_concentration
                    + 0.18 * emergency_flag
                    + 0.12 * policy_change_flag
                    + rng.normal(0.15, 0.08),
                    0,
                    1,
                )
                trend = 1.0 + 0.006 * t
                noise = rng.normal(0, volatility)
                demand_units = max(
                    1,
                    base * seasonal * fiscal_year_end * trend * (1 + 0.55 * emergency_flag) * (1 + noise),
                )
                unit_price = np.clip(rng.normal(95, 25), 20, 220)
                total_spend = demand_units * unit_price * (1 + 0.25 * disruption_index)
                supplier_count = max(1, int(rng.poisson(5 * (1 - supplier_concentration)) + 1))
                lead_time_days = max(3, avg_lead_time + 9 * disruption_index + rng.normal(0, 3))

                rows.append(
                    {
                        "month": month,
                        "agency": agency,
                        "category": category,
                        "demand_units": round(demand_units, 2),
                        "total_spend": round(total_spend, 2),
                        "supplier_count": supplier_count,
                        "supplier_concentration": round(float(supplier_concentration), 3),
                        "lead_time_days": round(float(lead_time_days), 2),
                        "emergency_flag": emergency_flag,
                        "policy_change_flag": policy_change_flag,
                        "disruption_index": round(float(disruption_index), 3),
                    }
                )

    df = pd.DataFrame(rows)
    df = df.sort_values(["agency", "category", "month"]).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generate_synthetic_procurement_data(Path("data/synthetic_procurement_monthly.csv"))
    print("Saved data/synthetic_procurement_monthly.csv")
