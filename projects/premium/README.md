# Healthcare Premium Prediction

**Problem:** Estimate a simulated annual health-insurance premium from seven policy/customer characteristics.

The dataset consists of 6,000 generated rows with fictional premium values, nonlinear pricing relationships, variation and missing values. This project revisits a practical regression problem covered in the Codebasics Machine Learning certification.

## Pipeline

1. Generate records and inspect missingness.
2. Split 60% train / 20% validation / 20% held-out test.
3. Impute numeric and categorical missing values; scale numeric fields and one-hot encode categories inside the pipeline.
4. Compare a median baseline, ridge regression and histogram gradient boosting on validation MAE.
5. Refit the chosen model on development data and evaluate the untouched test partition.
6. Analyze residuals and errors by age segment.

**Measured:** selected gradient boosting; test R² 0.940, MAE 369.92 and RMSE 486.91 in fictional units.

![Actual regression evaluation](../../reports/premium/evaluation.png)

```bash
python -m projects.premium.train
python -m projects.premium.train --predict-example
```

Use the local playground from the root README for interactive inputs.

**Limitations:** fictional distributions, no genuine pricing inputs; not suitable for insurance decisions or real premium quotations. No protected customer records included.
