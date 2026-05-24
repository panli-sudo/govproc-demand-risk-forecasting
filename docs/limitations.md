# Limitations and Future Work

## Limitations

1. **Synthetic data only**  
   The project uses synthetic data. It is useful for reproducible experimentation but cannot validate real procurement behavior.

2. **Simplified procurement process**  
   Real procurement includes budget approvals, tender rules, vendor eligibility, framework contracts, emergency procedures, delivery constraints, and auditing requirements. These are not modeled here.

3. **Single target definition**  
   A next-month demand surge is defined as demand exceeding 120% of a recent rolling average. Other thresholds may be more appropriate for specific categories or agencies.

4. **Limited forecasting horizon**  
   The prototype predicts only one month ahead. It does not compare multiple forecast horizons.

5. **Lightweight model design**  
   The improved model is a random forest rather than a deep learning model. This is intentional because the goal is a small, understandable, laptop-runnable research prototype.

6. **No causal interpretation**  
   The model estimates associations useful for prediction. It does not prove that supplier concentration, lead time, policy change, or emergency flags cause future demand surges.

## Future work

- Use open government procurement data when available.
- Add richer category-level and supplier-level features.
- Test rolling-origin evaluation across multiple time windows.
- Compare classification with direct demand forecasting.
- Add model interpretability outputs such as permutation importance.
- Introduce cost-sensitive evaluation for false positives and false negatives.
- Extend the prototype into a simple procurement risk dashboard while keeping the method transparent.
