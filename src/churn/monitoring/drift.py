"""Drift statistics. Small, dependency-light, and explainable.

PSI (Population Stability Index) compares binned distributions:
    PSI = sum( (cur_i - ref_i) * ln(cur_i / ref_i) )
Rule of thumb used by credit-risk teams: <0.10 stable, 0.10-0.25 moderate, >=0.25 major.
These cut-offs are conventions, not laws; see MODEL_CARD.md for limitations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import config as cfg
from ..data import _feature_problems
from ..evaluation import apply_threshold, compute_metrics

EPS = 1e-4


def psi_from_proportions(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p = np.clip(np.asarray(ref_p, dtype=float), EPS, None)
    cur_p = np.clip(np.asarray(cur_p, dtype=float), EPS, None)
    ref_p, cur_p = ref_p / ref_p.sum(), cur_p / cur_p.sum()
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Bin edges are the reference deciles; current values outside the reference range fall in the open end bins."""
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature
        edges = np.array([-np.inf, np.median(ref), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, edges)
    cur_counts, _ = np.histogram(cur, edges)
    return psi_from_proportions(ref_counts / ref_counts.sum(), cur_counts / max(cur_counts.sum(), 1))


def _category_counts(ref: pd.Series, cur: pd.Series) -> tuple[list, np.ndarray, np.ndarray]:
    cats = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
    rc = ref.astype(str).value_counts()
    cc = cur.astype(str).value_counts()
    return cats, np.array([rc.get(c, 0) for c in cats]), np.array([cc.get(c, 0) for c in cats])


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    _, rc, cc = _category_counts(ref, cur)
    return psi_from_proportions(rc / rc.sum(), cc / max(cc.sum(), 1))


def status_from_psi(psi: float) -> str:
    return "alert" if psi >= cfg.PSI_ALERT else "warn" if psi >= cfg.PSI_WARN else "ok"


def numeric_drift(ref: pd.Series, cur: pd.Series) -> dict:
    psi = psi_numeric(ref, cur)
    ks = stats.ks_2samp(ref.dropna(), cur.dropna())
    significant = bool(ks.pvalue < cfg.KS_ALPHA)
    status = status_from_psi(psi)
    if status == "ok" and significant:
        status = "warn"
    return {
        "type": "numeric",
        "psi": round(psi, 4),
        "ks_statistic": round(float(ks.statistic), 4),
        "ks_pvalue": float(ks.pvalue),
        "ks_significant": significant,
        "ref_mean": round(float(ref.mean()), 4),
        "cur_mean": round(float(cur.mean()), 4),
        "status": status,
    }


def categorical_drift(ref: pd.Series, cur: pd.Series) -> dict:
    cats, rc, cc = _category_counts(ref, cur)
    psi = psi_categorical(ref, cur)
    if len(cats) > 1 and cc.sum() > 0:
        chi2, p, _, _ = stats.chi2_contingency(np.vstack([rc, cc]) + 0)  # 2 x k table
        chi2, p = float(chi2), float(p)
    else:
        chi2, p = 0.0, 1.0
    unseen = sorted(set(cur.dropna().astype(str)) - set(ref.dropna().astype(str)))
    status = status_from_psi(psi)
    if status == "ok" and p < cfg.CHI2_ALPHA:
        status = "warn"
    if unseen:
        status = "alert"
    return {
        "type": "categorical",
        "psi": round(psi, 4),
        "chi2": round(chi2, 3),
        "chi2_pvalue": p,
        "ref_share": {c: round(float(r / rc.sum()), 4) for c, r in zip(cats, rc, strict=True)},
        "cur_share": {c: round(float(v / max(cc.sum(), 1)), 4) for c, v in zip(cats, cc, strict=True)},
        "unseen_categories": unseen,
        "status": status,
    }


def schema_report(cur: pd.DataFrame) -> dict:
    missing_cols = [c for c in cfg.FEATURES if c not in cur.columns]
    return {
        "missing_columns": missing_cols,
        "extra_columns": sorted(set(cur.columns) - set(cfg.FEATURES) - {cfg.TARGET}),
        "constraint_violations": _feature_problems(cur) if not missing_cols else [],
    }


def worst(statuses) -> str:
    order = {"ok": 0, "insufficient_data": 0, "warn": 1, "alert": 2}
    return max(statuses, key=lambda s: order[s], default="ok")


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    ref_proba: np.ndarray | None = None,
    cur_proba: np.ndarray | None = None,
    threshold: float | None = None,
    cur_labels=None,
    ref_metrics: dict | None = None,
    label: str = "current",
) -> dict:
    """Full monitoring report for one batch of current data against the reference."""
    schema = schema_report(current)
    alerts: list[str] = []
    warnings: list[str] = []
    report: dict = {
        "label": label,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "schema": schema,
    }

    if schema["missing_columns"]:
        alerts.append(f"schema: missing columns {schema['missing_columns']}")
        report.update({"status": "alert", "alerts": alerts, "warnings": warnings})
        return report
    if schema["constraint_violations"]:
        alerts.append("schema: " + "; ".join(schema["constraint_violations"]))
    if len(current) < cfg.MIN_ROWS_FOR_DRIFT:
        warnings.append(f"only {len(current)} rows (< {cfg.MIN_ROWS_FOR_DRIFT}); drift statistics are unreliable")

    missing = {c: float(current[c].isna().mean()) for c in cfg.FEATURES}
    report["missing_fraction"] = {c: round(v, 4) for c, v in missing.items()}
    alerts += [f"missing values: {c} {v:.1%}" for c, v in missing.items() if v > cfg.MISSING_ALERT_FRACTION]

    features = {}
    for c in cfg.NUMERIC_FEATURES + cfg.BINARY_FEATURES:
        features[c] = numeric_drift(reference[c], pd.to_numeric(current[c], errors="coerce"))
    for c in cfg.CATEGORICAL_FEATURES:
        features[c] = categorical_drift(reference[c], current[c])
    report["features"] = features
    for c, f in features.items():
        if f["status"] == "alert":
            alerts.append(
                f"feature drift: {c} PSI={f['psi']}"
                + (f" unseen={f['unseen_categories']}" if f.get("unseen_categories") else "")
            )
        elif f["status"] == "warn":
            warnings.append(f"feature drift (moderate): {c} PSI={f['psi']}")

    if cur_proba is not None and ref_proba is not None:
        ref_p, cur_p = pd.Series(ref_proba), pd.Series(cur_proba)
        pred = numeric_drift(ref_p, cur_p)
        pred["type"] = "prediction"
        if threshold is not None:
            pred["ref_predicted_churn_rate"] = round(float(apply_threshold(ref_proba, threshold).mean()), 4)
            pred["cur_predicted_churn_rate"] = round(float(apply_threshold(cur_proba, threshold).mean()), 4)
        report["prediction_drift"] = pred
        if pred["status"] == "alert":
            alerts.append(f"prediction drift: PSI={pred['psi']}")
        elif pred["status"] == "warn":
            warnings.append(f"prediction drift (moderate): PSI={pred['psi']}")

    if cur_labels is not None and cur_proba is not None and threshold is not None:
        y = np.asarray(cur_labels)
        perf = compute_metrics(y, cur_proba, threshold)
        report["actual_churn_rate"] = round(float(y.mean()), 4)
        report["performance"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in perf.items()}
        if ref_metrics:
            drops = {
                "roc_auc": ref_metrics["roc_auc"] - perf["roc_auc"],
                "recall": ref_metrics["recall"] - perf["recall"],
                "precision": ref_metrics["precision"] - perf["precision"],
            }
            report["performance_drop_vs_reference"] = {k: round(v, 4) for k, v in drops.items()}
            limits = {
                "roc_auc": cfg.PERF_ROC_AUC_DROP_ALERT,
                "recall": cfg.PERF_RECALL_DROP_ALERT,
                "precision": cfg.PERF_PRECISION_DROP_ALERT,
            }
            alerts += [f"performance drop: {k} -{v:.3f} (limit {limits[k]})" for k, v in drops.items() if v > limits[k]]

    report["alerts"], report["warnings"] = alerts, warnings
    report["status"] = "alert" if alerts else "warn" if warnings else "ok"
    return report
