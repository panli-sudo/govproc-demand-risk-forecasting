# GovProc Demand Risk Forecasting

## Project overview

This repository is a small research prototype for forecasting **next-month demand surge risk** in public procurement supply chains. It uses synthetic monthly procurement records and compares a transparent baseline model with a lightweight improved model.

The project is designed to run on a normal laptop in a few minutes using Python, pandas, numpy, scikit-learn, and matplotlib.

## Research problem

Public procurement teams often need early warning signals when demand for a category may rise sharply in the next month. This prototype focuses on one narrow question:

> Can historical procurement demand, lead time, supplier concentration, disruption indicators, and calendar features predict whether a public procurement category will experience a next-month demand surge?

The target variable is a binary **surge_risk** label: whether next-month demand is more than 20% above the recent 3-month rolling average for the same agency-category pair.

## Why the topic matters

Digital government procurement systems generate structured traces of demand, suppliers, lead times, spending, and emergency purchasing behavior. Even a small and transparent forecasting prototype can demonstrate how those traces may be converted into decision-support signals for procurement planning and supply chain monitoring.

This repository does not claim to solve procurement planning in practice. It demonstrates a reproducible, narrow, technically meaningful workflow.

## Repository structure

```text
govproc-demand-risk-forecasting/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Optional smoke tests:

```bash
pytest
```

## Methodology summary

1. Generate a synthetic monthly panel of agency-category procurement demand.
2. Engineer lagged, rolling, calendar, supplier-risk, and disruption features.
3. Define the target as a next-month demand surge relative to a recent rolling average.
4. Split train and test data using time order rather than random splitting.
5. Compare:
   - Baseline: balanced logistic regression.
   - Improved method: balanced random forest classifier.
6. Evaluate accuracy, precision, recall, F1 score, and ROC-AUC.
7. Save metrics and simple visualizations to the `outputs/` folder.

## Example output

After running the experiment, the repository will create:

```text
data/synthetic_procurement_monthly.csv
outputs/metrics.json
outputs/metrics.csv
outputs/metric_comparison.png
outputs/risk_scores_over_time.png
```

A typical console output looks like:

```text
Experiment complete.
Synthetic data saved to: data/synthetic_procurement_monthly.csv
Metrics saved to: outputs/metrics.json
                       model  accuracy  precision  recall     f1  roc_auc
baseline_logistic_regression     0.xxx      0.xxx   0.xxx  0.xxx    0.xxx
      improved_random_forest     0.xxx      0.xxx   0.xxx  0.xxx    0.xxx
```

Exact values may vary slightly by Python and package versions, but the random seed is fixed.

## Limitations

- The data is synthetic and simplified.
- The target definition is a research approximation, not an operational risk rule.
- The prototype does not include real procurement law, contracting workflows, supplier qualification processes, or budget constraints.
- The improved model is intentionally lightweight and does not use deep learning.
- The analysis is suitable for method demonstration, not direct policy use.

## Future work

- Replace synthetic data with public open procurement data where available.
- Test additional temporal validation windows.
- Compare alternative target definitions for procurement surge risk.
- Add interpretable feature importance analysis.
- Extend the task from binary surge risk to probabilistic demand forecasting.
- Add category-specific thresholds and agency-specific evaluation.

## Disclaimer

This repository is a research prototype. It uses synthetic data and is intended for reproducible method demonstration only. It should not be used as a production procurement system or as evidence about any real government agency, supplier, or market.
