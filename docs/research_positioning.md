# Research Positioning

## Connection to the research/professional field

This project is positioned at the intersection of digital government, government procurement, and supply chain analytics. Modern procurement platforms record information about demand, spending, suppliers, delivery timing, emergency purchases, and administrative events. These records can support small, focused analytics tasks that improve understanding of procurement risk and supply chain pressure.

The prototype focuses on one specific task: predicting whether a procurement category may experience a near-term demand surge. This is relevant to public procurement because demand surges can affect budgeting, supplier coordination, inventory planning, and service continuity.

## Practical relevance of the problem

A demand surge warning is a narrow but meaningful decision-support signal. In practice, procurement teams may need to know which categories require closer attention before demand changes become visible in purchase orders or stockouts. A lightweight model can help structure this question as a reproducible analytical workflow:

- define a measurable target;
- construct interpretable historical features;
- compare a baseline against an improved model;
- evaluate performance using transparent metrics;
- report limitations rather than overstating conclusions.

The prototype does not claim to replace professional procurement judgment. It shows how procurement data can be organized into a research-style predictive experiment.

## Demonstration of technical implementation ability

The repository demonstrates technical implementation ability through:

- modular Python code;
- reproducible synthetic data generation;
- clear preprocessing and feature engineering;
- a baseline model and an improved model;
- time-based evaluation suitable for forecasting tasks;
- saved metrics and visual outputs;
- documentation of methodology, limitations, and future work;
- basic tests to verify the main workflow.

The project is intentionally small enough to run on a laptop while still being more substantial than a simple script. It shows the ability to translate a research idea from digital government procurement and supply chain management into a working, documented, reproducible prototype.
