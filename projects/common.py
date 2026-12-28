"""Shared reproducibility, metrics and plotting helpers."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, average_precision_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, mean_absolute_error, mean_squared_error, r2_score,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

def artifact_dir(name):
    path = ROOT / "artifacts" / name
    path.mkdir(parents=True, exist_ok=True)
    return path

def report_dir(name):
    path = ROOT / "reports" / name
    path.mkdir(parents=True, exist_ok=True)
    return path

def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, default=json_default, indent=2, allow_nan=False) + "\n")

def binary_metrics(y, probability, threshold=0.5):
    p = np.asarray(probability)
    pred = (p >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {
        "threshold": threshold, "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "roc_auc": auc, "average_precision": average_precision_score(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, p), "ks": np.max(tpr-fpr),
        "gini": 2*auc-1, "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]),
    }

def regression_metrics(y, p):
    return {"mae": mean_absolute_error(y,p), "rmse": float(np.sqrt(mean_squared_error(y,p))),
            "r2": r2_score(y,p)}

def style():
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": .16,
                         "figure.facecolor": "white", "axes.facecolor": "white"})

def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
