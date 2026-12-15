"""Split conformal binary alerts with finite-sample marginal coverage control."""
from __future__ import annotations

import numpy as np


def conformal_threshold(cal_scores: np.ndarray, cal_y: np.ndarray, alpha: float = 0.1) -> float:
    """Inductive conformal for 'alert if score >= thr' targeting recall-oriented coverage
    on positives via class-conditional (Mondrian) threshold on positive calibration scores,
    plus a fallback marginal quantile for negatives to bound false alarms.

    For MedEQM we use a practical PHM rule:
    - score = P(near-failure)
    - threshold = quantile of calibration scores among *negatives* at level (1 - alpha_fa)
      so that empirical FPR on calibration ≈ alpha_fa when alerting above thr,
    OR standard split-conformal for classification with nonconformity = 1 - p_y.

    Here we implement split conformal classification:
    nonconformity for true class: 1 - p_hat(y). For alert decision we threshold risk scores
    so that conformal p-values for class 1 reject normality at level alpha.
    """
    # Mondrian / class-conditional threshold on negatives: control false-alarm rate ≈ alpha
    neg = cal_scores[cal_y == 0]
    if len(neg) == 0:
        return float(np.quantile(cal_scores, 1 - alpha))
    # (1-alpha) quantile of negative scores → FPR≈alpha on exchangeable negatives
    q = np.ceil((len(neg) + 1) * (1 - alpha)) / len(neg)
    q = min(q, 1.0)
    return float(np.quantile(neg, q, method="higher"))


def conformal_p_values(cal_scores_pos_class: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """p-value for labeling as class 1 using nonconformity = 1 - score."""
    cal_nc = 1.0 - np.asarray(cal_scores_pos_class, dtype=float)
    test_nc = 1.0 - np.asarray(test_scores, dtype=float)
    # fraction of cal nonconformity >= test nonconformity (+1 smoothing)
    out = np.empty(len(test_nc))
    for i, nc in enumerate(test_nc):
        out[i] = (np.sum(cal_nc >= nc) + 1) / (len(cal_nc) + 1)
    return out


def alert_from_pvalues(pvals: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    return (pvals <= alpha).astype(int)
