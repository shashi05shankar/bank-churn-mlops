"""Metrics, threshold selection, cross-validation and fairness slices.

Nothing here hardcodes a number: every metric is computed from y_true and
predicted probabilities.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from . import config as cfg


def apply_threshold(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Class 1 when probability >= threshold. Used by training AND serving."""
    return (np.asarray(proba) >= threshold).astype(int)


def compute_metrics(y_true, proba, threshold: float) -> dict:
    """All headline metrics at one threshold.

    average_precision  = sklearn average_precision_score (step-wise sum, no interpolation)
    pr_auc_trapezoid   = trapezoidal area under the precision-recall curve
    These two are close but NOT the same quantity.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = apply_threshold(proba, threshold)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, proba)
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "prevalence": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "pr_auc_trapezoid": float(auc(recall_curve, precision_curve)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def classification_report_text(y_true, proba, threshold: float) -> str:
    return classification_report(
        y_true, apply_threshold(proba, threshold), target_names=["stay (0)", "churn (1)"], zero_division=0
    )


def threshold_table(y_true, proba, grid: np.ndarray | None = None) -> pd.DataFrame:
    from .data import threshold_grid

    rows = []
    for t in threshold_grid() if grid is None else grid:
        pred = apply_threshold(proba, t)
        rows.append(
            {
                "threshold": float(t),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def select_threshold(y_true, proba, objective: str = "f1") -> tuple[float, pd.DataFrame]:
    """Pick the threshold that maximises `objective` on the supplied probabilities.

    Callers must pass validation / out-of-fold probabilities, never test data.
    Ties go to the lowest threshold.
    """
    table = threshold_table(y_true, proba)
    best = table.loc[table[objective].idxmax()]
    return float(best["threshold"]), table


def cross_validate_pipeline(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: int = cfg.CV_FOLDS,
    seed: int = cfg.RANDOM_SEED,
    fit_fn: Callable | None = None,
) -> dict:
    """Stratified K-fold. Returns per-fold ROC-AUC / AP and out-of-fold probabilities.

    The pipeline is cloned and refit inside every fold, so scaler/encoder statistics
    (and any resampler passed through `fit_fn`) only ever see that fold's training part.
    """
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    fold_auc, fold_ap = [], []
    y_arr = np.asarray(y)
    for train_idx, val_idx in skf.split(X, y_arr):
        model = clone(pipeline)
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        if fit_fn is None:
            model.fit(X_tr, y_arr[train_idx])
        else:
            fit_fn(model, X_tr, y_arr[train_idx])
        proba = model.predict_proba(X_va)[:, 1]
        oof[val_idx] = proba
        fold_auc.append(roc_auc_score(y_arr[val_idx], proba))
        fold_ap.append(average_precision_score(y_arr[val_idx], proba))
    return {
        "cv_roc_auc_mean": float(np.mean(fold_auc)),
        "cv_roc_auc_std": float(np.std(fold_auc)),
        "cv_average_precision_mean": float(np.mean(fold_ap)),
        "cv_average_precision_std": float(np.std(fold_ap)),
        "fold_roc_auc": [float(v) for v in fold_auc],
        "fold_average_precision": [float(v) for v in fold_ap],
        "oof_proba": oof,
    }


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(
        age, bins=[0, 30, 40, 50, 60, 200], labels=["<30", "30-40", "40-50", "50-60", "60+"], right=False
    ).astype(str)


def fairness_report(X: pd.DataFrame, y_true, proba, threshold: float) -> dict:
    """Per-group error rates. Descriptive only: it does not prove or disprove fairness."""
    y_true = np.asarray(y_true)
    pred = apply_threshold(proba, threshold)
    groups = {
        "Gender": X["Gender"].astype(str).to_numpy(),
        "Geography": X["Geography"].astype(str).to_numpy(),
        "AgeBand": age_band(X["Age"]).to_numpy(),
    }
    report: dict = {}
    for name, labels in groups.items():
        rows = []
        for value in sorted(set(labels)):
            mask = labels == value
            yt, yp, pr = y_true[mask], pred[mask], np.asarray(proba)[mask]
            positives, negatives = int((yt == 1).sum()), int((yt == 0).sum())
            rows.append(
                {
                    "group": value,
                    "n": int(mask.sum()),
                    "actual_churn_rate": float(yt.mean()),
                    "predicted_positive_rate": float(yp.mean()),
                    "precision": float(precision_score(yt, yp, zero_division=0)),
                    "recall_tpr": float(recall_score(yt, yp, zero_division=0)) if positives else None,
                    "false_positive_rate": float(((yp == 1) & (yt == 0)).sum() / negatives) if negatives else None,
                    "roc_auc": float(roc_auc_score(yt, pr)) if positives and negatives else None,
                }
            )
        tprs = [r["recall_tpr"] for r in rows if r["recall_tpr"] is not None]
        fprs = [r["false_positive_rate"] for r in rows if r["false_positive_rate"] is not None]
        rates = [r["predicted_positive_rate"] for r in rows]
        report[name] = {
            "groups": rows,
            "max_gap_predicted_positive_rate": float(max(rates) - min(rates)),
            "max_gap_tpr": float(max(tprs) - min(tprs)) if tprs else None,
            "max_gap_fpr": float(max(fprs) - min(fprs)) if fprs else None,
        }
    return report
