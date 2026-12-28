# Verification record

Executed on 28 December 2026 in a Python 3.12 environment.

## Completed checks

- Re-trained all four models via `python train_all.py` (seed 42). All reports and checkpoints were produced by the training scripts.
- Executed `python -m unittest discover -s tests -v`: **20 passed, 0 failed**.
- Verified deterministic synthetic data generation, positive regression targets, exclusion of outcome-derived features, train-only WoE bins, balanced and independent image splits, finite-difference convolution gradients, odd-sized pooling backpropagation, CNN learning and normalized probabilities, PSI identity/shift behavior and WDBC label encoding.
- Loaded trained checkpoints and ran actual premium, credit and medical predictions; validated bad input handling, research data schema, sensitivity output, model monitoring, SQLite logging and telemetry clearing.
- Exercised all three playground inference endpoints including multipart image inference, plus MedScope API endpoints.
- Started both FastAPI applications using Uvicorn and successfully fetched their home pages and API endpoints over local HTTP.
- Checked both JavaScript sources with Node's syntax checker and checked HTML IDs and static DOM references.

## Not verified

- Browser rendering and browser-click interaction were not end-to-end checked: the execution environment had a Chromium launcher but lacked the executable, and no Playwright browser binary was installed. API tests, HTTP startup checks and static checks passed.
- GitHub Actions workflow has not yet run remotely. No public repository or external deployment has been created.
- No real-world clinical, financial, insurance, or photographic validation; no production security audit.

The test suite and experiment outputs are included so these checks can be repeated. The car CNN is implemented in NumPy (no PyTorch/torchvision runtime was available); its synthetic dataset and results are clearly labelled.
