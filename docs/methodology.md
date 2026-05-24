# Methodology

## Objective

The prototype studies a narrow applied research question in digital government procurement and supply chain analytics: predicting whether a procurement category will experience a next-month demand surge.

## Synthetic data design

The data generator creates monthly observations for combinations of public agencies and procurement categories. Each row contains:

- demand units
- total spend
- supplier count
- supplier concentration
- lead time
- emergency purchasing flag
- policy change flag
- disruption index

The data is synthetic. It is designed to create realistic-looking temporal variation, seasonality, fiscal-year-end demand changes, category volatility, and occasional disruptions without claiming to describe any real procurement entity.

## Target definition

The binary label `surge_risk` is defined as:

```text
next_month_demand > 1.20 * three_month_rolling_average_demand
```

This converts a procurement planning issue into a small supervised classification task.

## Feature engineering

The preprocessing step creates:

- one-month and two-month demand lags
- one-month spending lag
- one-month lead-time lag
- three-month rolling mean of demand
- three-month rolling standard deviation of demand
- month and quarter indicators
- fiscal-year-end indicator
- one-hot encoded agency and category variables

Lagged and rolling features are built within each agency-category pair to avoid mixing different procurement contexts.

## Train-test design

The project uses a temporal train-test split. Earlier months are used for training and the most recent months are used for testing. This is more appropriate than a random split for a forecasting-oriented task because it better resembles future prediction.

## Models

### Baseline method

The baseline model is a balanced logistic regression classifier. It provides a transparent linear benchmark and helps identify whether simple features already contain useful predictive information.

### Improved method

The improved model is a balanced random forest classifier. It is still lightweight, but can capture nonlinear patterns and interactions among demand history, lead time, supplier concentration, disruption indicators, and calendar effects.

## Evaluation metrics

The experiment reports:

- accuracy
- precision
- recall
- F1 score
- ROC-AUC

F1 and recall are important because demand surge risk is an early-warning task where missing a high-risk case may be costly. Precision is also reported because too many false alarms reduce practical usefulness.

## Reproducibility

The data generator and model training use fixed random seeds. Running:

```bash
python experiments/run_experiment.py
```

recreates the synthetic data, trains both models, evaluates them, and writes metrics and plots to the `outputs/` folder.
