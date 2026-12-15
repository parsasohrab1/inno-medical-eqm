"""Maturity level 5 evaluation on public run-to-failure / equipment-failure data."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from . import ai4i, cmapss, conformal, models


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def _split_units(unit_ids: list[int], seed: int = 7, ratios=(0.6, 0.2, 0.2)):
    rng = np.random.default_rng(seed)
    u = np.array(sorted(unit_ids))
    rng.shuffle(u)
    n = len(u)
    n_tr = int(ratios[0] * n)
    n_cal = int(ratios[1] * n)
    tr = u[:n_tr].tolist()
    cal = u[n_tr : n_tr + n_cal].tolist()
    te = u[n_tr + n_cal :].tolist()
    if not te:  # tiny fleets
        te = cal[-max(1, len(cal) // 4) :]
        cal = cal[: -len(te)] or cal
    return tr, cal, te


def eval_cmapss_fd(
    fd: str = "FD001",
    horizon: int = 30,
    window: int = 30,
    alpha: float = 0.1,
    seed: int = 7,
    external_model: dict | None = None,
    external_cal: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    train = cmapss.load_train(fd)
    ds = cmapss.build_unit_dataset(train, window=window, horizon=horizon)
    unit_ids = sorted(ds.keys())

    if external_model is None:
        tr_u, cal_u, te_u = _split_units(unit_ids, seed=seed)
        Xtr, ytr, _ = cmapss.concat_units(ds, tr_u)
        Xcal, ycal, _ = cmapss.concat_units(ds, cal_u)
        Xte, yte, ute = cmapss.concat_units(ds, te_u)
        model = models.fit_logistic(Xtr, ytr)
        rul_model = models.fit_ridge_rul(
            Xtr, np.concatenate([ds[u]["y_rul"] for u in tr_u])
        )
    else:
        # external FD: use all units as test; calibrate with provided cal or holdout 20%
        model = external_model["logistic"]
        rul_model = external_model["ridge"]
        tr_u, cal_u, te_u = [], [], unit_ids
        if external_cal is not None:
            Xcal, ycal = external_cal
        else:
            _, cal_u, te_u = _split_units(unit_ids, seed=seed + 11, ratios=(0.0, 0.25, 0.75))
            # ratios with 0 train → fix
            rng = np.random.default_rng(seed + 11)
            u = np.array(unit_ids)
            rng.shuffle(u)
            n_cal = max(5, int(0.25 * len(u)))
            cal_u = u[:n_cal].tolist()
            te_u = u[n_cal:].tolist()
            Xcal, ycal, _ = cmapss.concat_units(ds, cal_u)
        Xte, yte, ute = cmapss.concat_units(ds, te_u)
        Xtr, ytr = np.empty((0, Xte.shape[1])), np.empty((0,))

    p_cal = models.predict_proba(model, Xcal)
    p_te = models.predict_proba(model, Xte)
    thr_fa = conformal.conformal_threshold(p_cal, ycal, alpha=alpha)
    pvals = conformal.conformal_p_values(p_cal[ycal == 1] if (ycal == 1).any() else p_cal, p_te)
    # Primary alert rule: score >= false-alarm-controlled threshold
    alerts = (p_te >= thr_fa).astype(int)
    conf = models.confusion_at_threshold(yte, p_te, thr_fa)

    # RUL metrics on held-out cycles (clipped)
    if external_model is None:
        y_rul_te = np.concatenate([ds[u]["y_rul"] for u in te_u])
    else:
        y_rul_te = np.concatenate([ds[u]["y_rul"] for u in te_u])
    rul_hat = models.predict_rul(rul_model, Xte)
    mae = float(np.mean(np.abs(rul_hat - y_rul_te)))
    rmse = float(np.sqrt(np.mean((rul_hat - y_rul_te) ** 2)))

    # Official C-MAPSS test set (truncated trajectories) end-of-series evaluation
    test_arr, rul_true = cmapss.load_test(fd)
    Xt, yt_near, yt_rul = cmapss.test_end_features(test_arr, rul_true, window=window, horizon=horizon)
    p_off = models.predict_proba(model, Xt)
    # calibrate threshold already from train-cal
    off_conf = models.confusion_at_threshold(yt_near, p_off, thr_fa)
    rul_off = models.predict_rul(rul_model, Xt)
    off_mae = float(np.mean(np.abs(rul_off - yt_rul)))

    # Baselines on unit-held-out cycles
    base_rate = float(ytr.mean()) if len(ytr) else float(ycal.mean())
    const_p = np.full_like(p_te, base_rate, dtype=float)
    sensor_base = models.sensor_threshold_baseline(np.vstack([Xcal, Xte]), np.concatenate([ycal, yte]), seed=seed)

    # Per-unit lead time: cycles from first alert to failure (run-to-failure train units only)
    lead_times = []
    for u in te_u:
        Xu = ds[u]["X"]
        cycles = ds[u]["cycles"]
        pu = models.predict_proba(model, Xu)
        hit = np.where(pu >= thr_fa)[0]
        if len(hit):
            first_alert_cycle = float(cycles[hit[0]])
            fail_cycle = float(cycles[-1])
            lead_times.append(fail_cycle - first_alert_cycle)
    lead = {
        "n_units_with_alert": int(len(lead_times)),
        "n_units_evaluated": int(len(te_u)),
        "mean_lead_cycles": float(np.mean(lead_times)) if lead_times else None,
        "median_lead_cycles": float(np.median(lead_times)) if lead_times else None,
    }

    out = {
        "dataset": f"C-MAPSS {fd}",
        "horizon_cycles": horizon,
        "window": window,
        "alpha_false_alarm_target": alpha,
        "n_units_train": len(tr_u),
        "n_units_cal": len(cal_u) if external_model is None or cal_u else "external_cal",
        "n_units_test": len(te_u),
        "n_cycles_test": int(len(yte)),
        "positive_rate_test": float(yte.mean()),
        "logistic": {
            "auc": models.auc_roc(yte, p_te),
            "ap": models.average_precision(yte, p_te),
            "brier": models.brier(yte, p_te),
            "brier_constant": models.brier(yte, const_p),
            "brier_skill": 1.0 - models.brier(yte, p_te) / max(models.brier(yte, const_p), 1e-12),
            "conformal_threshold": thr_fa,
            "alerts": conf,
        },
        "rul_regression": {"mae_cycles": mae, "rmse_cycles": rmse},
        "lead_time_to_failure": lead,
        "official_test_truncated": {
            "n_engines": int(len(yt_near)),
            "near_failure_rate": float(yt_near.mean()),
            "auc": models.auc_roc(yt_near, p_off),
            "alerts": off_conf,
            "rul_mae": off_mae,
        },
        "baselines": {
            "constant_rate_auc": 0.5,
            "sensor_max_z_heldout_proxy": sensor_base["metrics"],
        },
        "model": model if external_model is None else "reused_external",
        "_artifacts": {
            "p_te": p_te,
            "y_te": yte,
            "thr": thr_fa,
            "rul_hat": rul_hat,
            "y_rul_te": y_rul_te,
            "p_off": p_off,
            "y_off": yt_near,
            "logistic_model": model,
            "ridge_model": rul_model,
            "Xcal": Xcal,
            "ycal": ycal,
        },
    }
    return out


def eval_ai4i(alpha: float = 0.1, seed: int = 7) -> dict:
    X, y, _ = ai4i.load_ai4i()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n = len(y)
    tr, cal, te = idx[: int(0.6 * n)], idx[int(0.6 * n) : int(0.8 * n)], idx[int(0.8 * n) :]
    model = models.fit_logistic(X[tr], y[tr])
    p_cal = models.predict_proba(model, X[cal])
    p_te = models.predict_proba(model, X[te])
    thr = conformal.conformal_threshold(p_cal, y[cal], alpha=alpha)
    conf = models.confusion_at_threshold(y[te], p_te, thr)
    const = np.full_like(p_te, float(y[tr].mean()))
    return {
        "dataset": "AI4I 2020 Predictive Maintenance (UCI)",
        "n_train": int(len(tr)),
        "n_cal": int(len(cal)),
        "n_test": int(len(te)),
        "positive_rate_test": float(y[te].mean()),
        "auc": models.auc_roc(y[te], p_te),
        "ap": models.average_precision(y[te], p_te),
        "brier": models.brier(y[te], p_te),
        "brier_skill_vs_constant": 1.0 - models.brier(y[te], p_te) / max(models.brier(y[te], const), 1e-12),
        "conformal_threshold": thr,
        "alerts": conf,
        "_artifacts": {"p_te": p_te, "y_te": y[te], "thr": thr},
    }


def _plot_results(fd001: dict, fd003: dict, ai4i_res: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = []

    # Fig 1: ROC-like score distributions FD001
    a = fd001["_artifacts"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(a["p_te"][a["y_te"] == 0], bins=30, alpha=0.65, label="Healthy cycles", color="#4C6A7A")
    ax.hist(a["p_te"][a["y_te"] == 1], bins=30, alpha=0.65, label="Near-failure (RUL≤H)", color="#B85C38")
    ax.axvline(a["thr"], color="#1B1B1B", ls="--", lw=1.5, label=f"Conformal thr={a['thr']:.3f}")
    ax.set_xlabel("Predicted near-failure risk")
    ax.set_ylabel("Count")
    ax.set_title("C-MAPSS FD001 held-out units — risk scores")
    ax.legend(frameon=False)
    fig.tight_layout()
    p1 = FIGURES / "fig1_fd001_score_hist.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    paths.append(str(p1))

    # Fig 2: RUL scatter
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.scatter(a["y_rul_te"], a["rul_hat"], s=8, alpha=0.35, c="#2F5D50")
    lim = max(a["y_rul_te"].max(), a["rul_hat"].max())
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(f"FD001 held-out RUL (MAE={fd001['rul_regression']['mae_cycles']:.1f})")
    fig.tight_layout()
    p2 = FIGURES / "fig2_fd001_rul_scatter.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    paths.append(str(p2))

    # Fig 3: metrics bars
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = ["FD001 AUC", "FD001 AP", "FD003 AUC", "AI4I AUC"]
    vals = [
        fd001["logistic"]["auc"],
        fd001["logistic"]["ap"],
        fd003["logistic"]["auc"],
        ai4i_res["auc"],
    ]
    colors = ["#2F5D50", "#2F5D50", "#4C6A7A", "#B85C38"]
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Discrimination across benchmarks (domain-transfer study)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    p3 = FIGURES / "fig3_discrimination_bars.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    paths.append(str(p3))

    # Fig 4: alert precision/recall/FPR
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    metrics = ["precision", "recall", "fpr"]
    x = np.arange(len(metrics))
    w = 0.25
    for i, (name, res) in enumerate(
        [("FD001", fd001["logistic"]["alerts"]), ("FD003", fd003["logistic"]["alerts"]), ("AI4I", ai4i_res["alerts"])]
    ):
        ax.bar(x + (i - 1) * w, [res[m] for m in metrics], width=w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(["Precision", "Recall", "FPR"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Conformal false-alarm–controlled alerts")
    ax.legend(frameon=False)
    fig.tight_layout()
    p4 = FIGURES / "fig4_alert_metrics.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    paths.append(str(p4))

    # Fig 5: official truncated test near-failure detection FD001 vs FD003
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    names = ["FD001 official test", "FD003 official test"]
    aucs = [fd001["official_test_truncated"]["auc"], fd003["official_test_truncated"]["auc"]]
    ax.bar(names, aucs, color=["#2F5D50", "#4C6A7A"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Near-failure detection on official truncated trajectories")
    for i, v in enumerate(aucs):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    fig.tight_layout()
    p5 = FIGURES / "fig5_official_test_auc.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    paths.append(str(p5))

    return paths


def _strip_artifacts(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "_artifacts" and k != "model"}


def run(alpha: float = 0.1, horizon: int = 30, seed: int = 7) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    fd001 = eval_cmapss_fd("FD001", horizon=horizon, alpha=alpha, seed=seed)
    # External FD003: reuse FD001 models, recalibrate threshold on FD003 cal split
    ext_models = {
        "logistic": fd001["_artifacts"]["logistic_model"],
        "ridge": fd001["_artifacts"]["ridge_model"],
    }
    fd003 = eval_cmapss_fd(
        "FD003",
        horizon=horizon,
        alpha=alpha,
        seed=seed + 3,
        external_model=ext_models,
    )
    ai4i_res = eval_ai4i(alpha=alpha, seed=seed)

    fig_paths = _plot_results(fd001, fd003, ai4i_res)

    provenance = json.loads((ROOT / "data" / "public" / "DATA_PROVENANCE.json").read_text())

    summary = {
        "product": "MedEQM (inno-medical-eqm)",
        "maturity_level": 5,
        "claim": (
            "Validated software prototype for conformal near-failure alerts and RUL regression "
            "on public run-to-failure benchmarks (NASA C-MAPSS) with external FD003 transfer "
            "and secondary AI4I equipment-failure check. NOT clinical validation; NOT hospital "
            "deployment; NOT closed-loop control."
        ),
        "domain_transfer": (
            "C-MAPSS = turbofan simulation (primary public run-to-failure benchmark). "
            "AI4I = synthetic manufacturing-style failure table (secondary only). "
            "Neither is medical device telemetry. Results support MedEQM *methods* readiness only."
        ),
        "seed": seed,
        "horizon_cycles": horizon,
        "alpha_false_alarm_target": alpha,
        "provenance": provenance,
        "cmapss_fd001_unit_heldout": _strip_artifacts(fd001),
        "cmapss_fd003_external_transfer": _strip_artifacts(fd003),
        "ai4i_external": _strip_artifacts(ai4i_res),
        "headline_metrics": {
            "fd001_auc": fd001["logistic"]["auc"],
            "fd001_ap": fd001["logistic"]["ap"],
            "fd001_alert_precision": fd001["logistic"]["alerts"]["precision"],
            "fd001_alert_recall": fd001["logistic"]["alerts"]["recall"],
            "fd001_alert_fpr": fd001["logistic"]["alerts"]["fpr"],
            "fd001_rul_mae": fd001["rul_regression"]["mae_cycles"],
            "fd001_median_lead_cycles": fd001["lead_time_to_failure"]["median_lead_cycles"],
            "fd001_official_test_auc": fd001["official_test_truncated"]["auc"],
            "fd003_transfer_auc": fd003["logistic"]["auc"],
            "fd003_official_test_auc": fd003["official_test_truncated"]["auc"],
            "fd003_median_lead_cycles": fd003["lead_time_to_failure"]["median_lead_cycles"],
            "ai4i_auc": ai4i_res["auc"],
            "ai4i_alert_fpr": ai4i_res["alerts"]["fpr"],
        },
        "figures": fig_paths,
        "reproduce": "bash scripts/run_maturity5.sh",
    }

    out_path = RESULTS / "results.json"
    # JSON-safe floats
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            x = float(o)
            if np.isnan(x) or np.isinf(x):
                return None
            return x
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    summary = _clean(summary)
    out_path.write_text(json.dumps(summary, indent=2))
    return summary
