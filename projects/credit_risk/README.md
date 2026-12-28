# Credit Risk Modelling

**Problem:** Estimate probability of a generated loan-default label using only features available before the outcome.

The project uses 8,000 simulated lending records to demonstrate credit risk classification and probability estimation. The target is sampled from a noisy logistic risk mechanism, providing nontrivial classification rather than a deterministic label.

## Pipeline

1. Exclude the target and the deliberately included post-outcome recovery field.
2. Stratified 60% train / 20% validation / 20% test.
3. Learn quantile-bin boundaries and smoothed weight-of-evidence (WoE) values on training only; compute information value (IV).
4. Compare prior baseline, WoE logistic regression and gradient boosting using validation ROC AUC.
5. Refit the selected model on development data; calculate ROC AUC, KS, Gini, precision/recall, Brier score and risk decile ordering on held-out records.

**Measured:** gradient boosting selected; test ROC AUC 0.717, KS 0.351, Gini 0.434, accuracy 74.4% at the demonstration threshold.

![Actual classification evaluation](../../reports/credit_risk/evaluation.png)

```bash
python -m projects.credit_risk.train
python -m projects.credit_risk.train --predict-example
```

The local playground exposes a sample inference workflow. This model is **not** validated for loans, financial eligibility, underwriting or pricing. It processes fictional records, not borrowers.
