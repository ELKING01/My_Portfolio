# Machine Learning & Applied AI Portfolio

Four reproducible implementations across regression, financial-risk classification, computer vision and healthcare ML reliability.

This portfolio showcases applied machine learning, deep learning, computer vision, and healthcare AI engineering. The first three projects revisit topics completed during Codebasics machine learning and deep learning certifications using reconstructed implementations. MedScope is an independent healthcare ML research prototype inspired by professional experience in model development, deployment, evaluation, and monitoring. The implementations use synthetic and publicly available research datasets to ensure reproducibility and data privacy.

## Projects and measured results

| Project | Model / technical approach | Held-out result | Dataset |
|---|---|---|---|
| [Healthcare Premium Prediction](projects/premium/README.md) | Regression, preprocessing pipelines, model comparison, subgroup error analysis | R² 0.940; MAE 369.92 simulated units | 6,000 generated records |
| [Credit Risk Modelling](projects/credit_risk/README.md) | Logistic regression with WoE/IV, gradient boosting, rank ordering, KS/Gini | ROC AUC 0.717; KS 0.351; Gini 0.434 | 8,000 generated records |
| [Car Damage Detection](projects/car_damage/README.md) | Two-convolution-layer CNN with explicit NumPy backpropagation and Adam | Accuracy 95.8%; macro F1 0.959 | 1,220 procedural panel images |
| [MedScope — Healthcare ML Reliability](projects/medscope/README.md) | Calibrated classifier, FastAPI, feature perturbation, SQLite telemetry, PSI monitoring | ROC AUC 0.998; accuracy 98.2%; Brier 0.023 | 569 public WDBC research records |

These are results from actual local execution (seed 42). The first three models use **synthetic data**, so observed performance must not be treated as real-world performance. MedScope uses a small public research dataset, not a clinically validated deployment. See each project's limitations and full JSON reports for exact results.

## Run locally

Python 3.12 recommended. No GPU, external data download, paid API or credentials required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_all.py
python -m unittest discover -s tests -v
```

The source repository intentionally excludes regenerated checkpoints and telemetry. The downloadable portfolio bundle includes freshly generated model checkpoints for convenience; if you obtained the source alone, run training first. Only load model artifacts you generated yourself or received from a trusted source.

### Interactive demos

Run one or both commands in separate terminals from the repository root:

```bash
# Three course-topic models: premium, credit and car damage playground
python -m uvicorn portfolio_demo:create_app --factory --host 127.0.0.1 --port 8000
# MedScope healthcare reliability dashboard
python -m uvicorn projects.medscope.app:create_app --factory --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8000 and http://127.0.0.1:8001 respectively. Add `/docs` for FastAPI's interactive API documentation. These are **local-only research demos**, not secured public services.

### Experiment outputs

- [Premium evaluation](reports/premium/evaluation.png) · [metrics](reports/premium/metrics.json)
- [Credit risk evaluation](reports/credit_risk/evaluation.png) · [metrics](reports/credit_risk/metrics.json)
- [Car damage evaluation](reports/car_damage/evaluation.png) · [synthetic examples](reports/car_damage/examples.png) · [metrics](reports/car_damage/metrics.json)
- [MedScope evaluation](reports/medscope/evaluation.png) · [metrics](reports/medscope/metrics.json)

## Structure

```text
projects/
  premium/       Synthetic regression, validation, error analysis
  credit_risk/   Synthetic default classification, WOE/IV, rank diagnostics
  car_damage/    Procedural image generation, CNN, training and inference
  medscope/      Public research data, calibration, telemetry and API/dashboard
reports/         Generated evaluation plots and JSON metrics
tests/           Numerical, data, trained-model and API integration checks
train_all.py     Reproducible training entry point
portfolio_demo.py  FastAPI playground for three course topics
.github/workflows/ci.yml  Training and test workflow
```

## Engineering decisions

- Fit preprocessing, feature encoding and calibration on development data only; hold test data out of model selection.
- Use MAE/RMSE/R² for regression and ROC AUC, balanced accuracy, recall, F1 and calibration for classification.
- Validate input schema and numerical ranges.
- Implement CNN gradients explicitly and compare analytical derivatives with numerical finite differences.
- Track local model inference events, flag out-of-reference feature values and demonstrate distribution shift.
- Include limitations and source provenance rather than reporting unsupported deployment or clinical claims.

## Verification

Python 3.12, NumPy, pandas, scikit-learn, Matplotlib, FastAPI and SQLite. The training pipeline and 20 automated tests were executed locally; both FastAPI applications are exercised through the test client. A GitHub Actions workflow is included for fresh training and testing upon upload; it has not run on GitHub yet.

See [dataset provenance](DATASETS.md) and [verification record](VERIFICATION.md).
