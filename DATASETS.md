# Dataset provenance and scope

| Project | Source | Use and limitations |
|---|---|---|
| Premium prediction | `projects/premium/train.py` | Deterministically simulated records, no real customers, prices or actual insurance claims. The generated target encodes made-up relationships with noise. |
| Credit risk | `projects/credit_risk/train.py` | Deterministically simulated records and default labels. No real borrower records, actual credit policy or protected demographic variables. A post-outcome field illustrates leakage and is excluded from predictors. |
| Car damage | `projects/car_damage/data.py` | Original procedural images of abstract vehicle panels with simulated scratches, dents and cracks. Independently seeded splits; no licensed photographs or actual inspections. Synthetic accuracy is not evidence of photographic generalization. |
| MedScope | `sklearn.datasets.load_breast_cancer` (Wisconsin Diagnostic Breast Cancer data) | 569 de-identified public research rows with 30 precomputed image-derived numerical features and binary labels. Raw images are not included or reconstructed. Not a clinical validation population. |

## MedScope attribution

Wisconsin Diagnostic Breast Cancer (WDBC), creators W. H. Wolberg, W. N. Street and O. L. Mangasarian, distributed through the UCI Machine Learning Repository and bundled by scikit-learn. See the installed dataset's `DESCR` documentation:

```python
from sklearn.datasets import load_breast_cancer
print(load_breast_cancer().DESCR)
```

Reference: W. N. Street, W. H. Wolberg and O. L. Mangasarian, *Nuclear feature extraction for breast tumor diagnosis*, IS&T/SPIE International Symposium on Electronic Imaging, volume 1905, pp. 861–870, 1993.

Training uses the bundled data directly, without writing the original dataset to the repository. The demo only uses its public research feature vectors. No employer or patient-identifiable data is needed or accepted.

## Course context

The three certification-based project topics are: Healthcare Premium Prediction (Regression), Credit Risk Modelling (Classification), and Car Damage Detection. This repository is not affiliated with Codebasics and does not include their course code, exercises, recordings or original datasets. The implementations, numerical results and procedural data are new.
