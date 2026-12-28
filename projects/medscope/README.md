# MedScope — Healthcare ML Reliability Console

An end-to-end healthcare research prototype illustrating model development, probability calibration, deployment, explainability and model monitoring. The system demonstrates healthcare ML engineering workflows in an independent research environment.

## Design

```text
Public WDBC research features
    → stratified development / validation / test partitions
    → calibrated classifier comparison and selection
    → final model + development reference distribution
    → FastAPI research inference → local SQLite telemetry
      ↳ feature-range / uncertainty flags
      ↳ one-feature perturbation sensitivity
      ↳ PSI distribution shift dashboard
```

The model uses 30 precomputed numerical features from the public scikit-learn Wisconsin Diagnostic Breast Cancer dataset. It does **not** accept raw scans, detect lesions or produce medical advice. Labels are mapped explicitly so the positive research label is malignant.

### Training and evaluation

- 341 training, 114 validation, 114 held-out test records.
- Compare sigmoid-calibrated logistic regression and random forest on validation ROC AUC, each calibrated via internal cross-validation.
- Refit the selected model on 455 development records; use the test set for final metrics.
- Selected: calibrated logistic regression. Held-out accuracy 98.2%, ROC AUC 0.998 and Brier score 0.023. A small single-source experiment is not evidence of clinical readiness.

![Actual held-out evaluation](../../reports/medscope/evaluation.png)

### Dashboard

Load one of two public feature vectors, adjust inputs and run model inference. The dashboard reports a research-label probability, flags the illustrative uncertainty interval (0.35–0.65) or features outside development min–max, and displays sensitivity from substituting development-set medians one feature at a time.

Select **Add reference sample batch** to insert 40 public holdout feature vectors into the local telemetry window. **Simulate feature shift** multiplies five selected feature values by 1.45 to demonstrate a distribution shift. This is artificial instrument/feature shift, not a biological or clinical simulation. PSI is computed with development-set quantile bins and 0.5-count smoothing; it requires at least 25 observations and uses a demonstration threshold of 0.20. The history is capped at a 500-record analysis window. Unlabelled telemetry cannot measure actual deployed accuracy or concept drift.

### Run

```bash
python -m projects.medscope.train
python -m uvicorn projects.medscope.app:create_app --factory --host 127.0.0.1 --port 8001
```

Local dashboard: http://127.0.0.1:8001 · API docs: http://127.0.0.1:8001/docs

| Endpoint | Purpose |
|---|---|
| GET /api/health | Model availability |
| GET /api/meta | Features, public examples, metrics and reference distributions |
| POST /api/predict | Schema-validated feature inference |
| GET /api/monitor | PSI, observation counts and review flags |
| POST /api/demo-batch | Reference or deliberately shifted example records |
| GET /api/history | Local event history (without raw feature payloads) |
| DELETE /api/history | Clear local demonstration history |

**Privacy and limitations:** The local SQLite database stores numerical inputs for drift computation; do not submit real patient data. This demo has no production authentication, encryption, external validation, monitoring labels, clinical workflow integration or regulatory clearance. It must remain local and research-only. Feature sensitivity is not causal explanation, and no automated flag does not imply safety. See [provenance](../../DATASETS.md).
