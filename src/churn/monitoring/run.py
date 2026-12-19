"""Run monitoring of a batch of customers against the training reference."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import config as cfg
from ..data import load_dataset, split_xy, stratified_split
from ..predictor import ChurnPredictor
from .drift import drift_report


def reference_frame(data_path: Path | str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """The reference distribution = the training split (same seed as training)."""
    X, y = split_xy(load_dataset(data_path))
    X_train, _, y_train, _ = stratified_split(X, y)
    return X_train, y_train


def monitor_batch(
    current: pd.DataFrame,
    predictor: ChurnPredictor,
    *,
    reference: pd.DataFrame | None = None,
    labels=None,
    label: str = "current",
    data_path: Path | str | None = None,
) -> dict:
    ref = reference if reference is not None else reference_frame(data_path)[0]
    ref_proba = predictor.predict_proba(ref)
    try:
        cur_proba = predictor.predict_proba(current)
    except Exception:  # noqa: BLE001  schema/constraint problems: report them, skip prediction drift
        cur_proba = None
    ref_metrics = predictor.metadata.get("metrics", {}).get("oof_at_threshold")  # validation-based reference
    report = drift_report(
        ref,
        current,
        ref_proba=ref_proba,
        cur_proba=cur_proba,
        threshold=predictor.threshold,
        cur_labels=labels,
        ref_metrics=ref_metrics,
        label=label,
    )
    report["model_version"] = predictor.model_version
    return report


def write_report(report: dict, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return out


def summary_line(report: dict) -> str:
    return f"[{report['status'].upper()}] {report['label']}: {len(report.get('alerts', []))} alerts, {len(report.get('warnings', []))} warnings"


__all__ = ["monitor_batch", "reference_frame", "write_report", "summary_line", "cfg"]
