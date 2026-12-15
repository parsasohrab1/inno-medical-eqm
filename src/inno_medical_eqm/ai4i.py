"""AI4I 2020 predictive-maintenance tabular loader (UCI).

Secondary external check: manufacturing equipment failure labels — still not
clinical devices; used for domain-transfer stress of the same conformal risk
pipeline.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np


FEATURE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def data_path(root: str | Path | None = None) -> Path:
    if root is None:
        root = Path(__file__).resolve().parents[2] / "data" / "public" / "ai4i" / "ai4i2020.csv"
    return Path(root)


def load_ai4i(path: str | Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X (n,5), y_failure (n,), type_code (n,) with L=0,M=1,H=2."""
    import csv

    p = data_path(path)
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in FEATURE_COLS] for r in rows], dtype=float)
    y = np.array([int(r["Machine failure"]) for r in rows], dtype=int)
    tmap = {"L": 0, "M": 1, "H": 2}
    t = np.array([tmap[r["Type"]] for r in rows], dtype=int)
    # one-hot type appended
    oh = np.eye(3)[t]
    X = np.column_stack([X, oh])
    return X, y, t
