"""NASA C-MAPSS loaders and window features for run-to-failure risk scoring.

Honest domain note: C-MAPSS is turbofan simulation, not hospital equipment.
It is used only as a public multi-sensor run-to-failure benchmark for MedEQM
software methods (conformal near-failure alerts).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

COLS = (
    ["unit", "cycle", "op1", "op2", "op3"]
    + [f"s{i}" for i in range(1, 22)]
)

# Sensors commonly informative on FD001/FD003 (drop constant channels)
USEFUL_SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]


def data_root(root: str | Path | None = None) -> Path:
    if root is None:
        root = Path(__file__).resolve().parents[2] / "data" / "public" / "cmapss"
    return Path(root)


def load_train(fd: str = "FD001", root: str | Path | None = None) -> np.ndarray:
    path = data_root(root) / f"train_{fd}.txt"
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr[:, :26]


def load_test(fd: str = "FD001", root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    path = data_root(root) / f"test_{fd}.txt"
    rul_path = data_root(root) / f"RUL_{fd}.txt"
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    rul = np.loadtxt(rul_path).astype(float).reshape(-1)
    return arr[:, :26], rul


def units(arr: np.ndarray) -> np.ndarray:
    return np.unique(arr[:, 0].astype(int))


def add_rul_labels(train: np.ndarray) -> np.ndarray:
    """Append RUL column (cycles to end of each unit's run-to-failure)."""
    out = []
    for u in units(train):
        block = train[train[:, 0] == u]
        max_c = block[:, 1].max()
        rul = max_c - block[:, 1]
        out.append(np.column_stack([block, rul]))
    return np.vstack(out)


def window_features(
    block: np.ndarray,
    window: int = 30,
    sensors: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cycle features from trailing window: mean, std, slope of sensors.

    Returns X (n, p), y_rul (n,), cycles (n,).
    """
    sensors = sensors or USEFUL_SENSORS
    # sensor columns are 1-indexed in USEFUL_SENSORS → column index = 4 + s
    idx = [4 + s for s in sensors]
    n = len(block)
    feats = []
    ruls = []
    cycles = []
    rul_col = block.shape[1] - 1
    for i in range(window - 1, n):
        w = block[i - window + 1 : i + 1][:, idx]
        mean = w.mean(0)
        std = w.std(0)
        t = np.arange(window, dtype=float)
        t = (t - t.mean()) / (t.std() + 1e-9)
        slope = (t @ (w - w.mean(0))) / (window - 1)
        feats.append(np.concatenate([mean, std, slope]))
        ruls.append(block[i, rul_col])
        cycles.append(block[i, 1])
    return np.asarray(feats), np.asarray(ruls), np.asarray(cycles)


def build_unit_dataset(
    train: np.ndarray,
    window: int = 30,
    horizon: int = 30,
) -> dict[int, dict]:
    """Map unit -> {X, y_near, y_rul, cycles} with near-failure label RUL<=horizon."""
    labeled = add_rul_labels(train)
    out = {}
    for u in units(labeled):
        block = labeled[labeled[:, 0] == u]
        X, y_rul, cycles = window_features(block, window=window)
        y_near = (y_rul <= horizon).astype(int)
        out[int(u)] = {"X": X, "y_near": y_near, "y_rul": y_rul, "cycles": cycles}
    return out


def concat_units(ds: dict[int, dict], unit_ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, us = [], [], []
    for u in unit_ids:
        Xs.append(ds[u]["X"])
        ys.append(ds[u]["y_near"])
        us.append(np.full(len(ds[u]["X"]), u))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(us)


def test_end_features(
    test: np.ndarray,
    rul: np.ndarray,
    window: int = 30,
    horizon: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One feature vector per test unit at the last available cycle."""
    Xs, y_near, y_rul = [], [], []
    for i, u in enumerate(units(test)):
        block = test[test[:, 0] == u]
        # fabricate temporary RUL along trajectory ending at provided RUL
        true_rul = float(rul[i])
        max_c = block[:, 1].max()
        traj_rul = true_rul + (max_c - block[:, 1])
        block_l = np.column_stack([block, traj_rul])
        X, y_r, _ = window_features(block_l, window=window)
        Xs.append(X[-1])
        y_rul.append(y_r[-1])
        y_near.append(int(y_r[-1] <= horizon))
    return np.vstack(Xs), np.asarray(y_near), np.asarray(y_rul)
