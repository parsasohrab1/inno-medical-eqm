"""Lightweight numpy models and metrics for MedEQM risk scoring."""
from __future__ import annotations

import numpy as np


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    return mu, sd


def standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 800, lr: float = 0.25) -> dict:
    mu, sd = standardize_fit(X)
    Z = np.column_stack([np.ones(len(X)), standardize_apply(X, mu, sd)])
    b = np.zeros(Z.shape[1])
    y = y.astype(float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        g = Z.T @ (p - y) / len(y) + l2 * np.r_[0.0, b[1:]]
        b -= lr * g
    return {"mu": mu, "sd": sd, "b": b, "kind": "logistic"}


def predict_proba(model: dict, X: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), standardize_apply(X, model["mu"], model["sd"])])
    return 1 / (1 + np.exp(-np.clip(Z @ model["b"], -30, 30)))


def fit_ridge_rul(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> dict:
    mu, sd = standardize_fit(X)
    Z = np.column_stack([np.ones(len(X)), standardize_apply(X, mu, sd)])
    A = Z.T @ Z + l2 * np.eye(Z.shape[1])
    A[0, 0] -= l2  # do not penalize intercept
    b = np.linalg.solve(A, Z.T @ y.astype(float))
    return {"mu": mu, "sd": sd, "b": b, "kind": "ridge_rul"}


def predict_rul(model: dict, X: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), standardize_apply(X, model["mu"], model["sd"])])
    return Z @ model["b"]


def auc_roc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    # step AP
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += p * (r - prev_r)
        prev_r = r
    return float(ap)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y.astype(float)) ** 2))


def confusion_at_threshold(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "alert_rate": float(pred.mean()),
    }


def sensor_threshold_baseline(X: np.ndarray, y: np.ndarray, cal_frac: float = 0.5, seed: int = 0) -> dict:
    """Baseline: max z-scored |sensor mean| features → threshold on calibration half."""
    rng = np.random.default_rng(seed)
    # first third of features are sensor means
    p = X.shape[1] // 3
    score = np.abs((X[:, :p] - X[:, :p].mean(0)) / (X[:, :p].std(0) + 1e-9)).max(1)
    idx = rng.permutation(len(y))
    cut = max(1, int(cal_frac * len(y)))
    cal, te = idx[:cut], idx[cut:]
    # choose threshold for ~same alert rate as positive rate on cal
    target = max(float(y[cal].mean()), 0.05)
    thr = float(np.quantile(score[cal], 1 - target))
    return {
        "scores_all": score,
        "threshold": thr,
        "metrics": confusion_at_threshold(y[te], score[te], thr)
        | {"auc": auc_roc(y[te], score[te]), "ap": average_precision(y[te], score[te])},
    }
