"""Loading, validating and splitting the churn dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as cfg


class DataValidationError(ValueError):
    """Raised when data violates the schema or value constraints."""


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    return pd.read_csv(path or cfg.DATA_PATH)


def dataset_sha256(path: Path | str | None = None) -> str:
    return hashlib.sha256(Path(path or cfg.DATA_PATH).read_bytes()).hexdigest()


def frame_sha256(df: pd.DataFrame) -> str:
    """Content hash of a DataFrame (column names + every cell), independent of file format."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def _feature_problems(df: pd.DataFrame) -> list[str]:
    """Hard errors for the ten model inputs (used for training AND inference data)."""
    problems: list[str] = []
    missing_cols = [c for c in cfg.FEATURES if c not in df.columns]
    if missing_cols:
        return [f"missing columns: {missing_cols}"]
    for col in cfg.FEATURES:
        n_null = int(df[col].isna().sum())
        if n_null:
            problems.append(f"{col}: {n_null} missing values")
    for col, allowed in cfg.CATEGORIES.items():
        bad = sorted(set(df[col].dropna().astype(str)) - set(allowed))
        if bad:
            problems.append(f"{col}: unknown categories {bad}; allowed {list(allowed)}")
    for col in cfg.BINARY_FEATURES:
        bad = sorted(set(df[col].dropna().unique()) - {0, 1})
        if bad:
            problems.append(f"{col}: values must be 0/1, found {bad}")
    for col, (lo, hi) in cfg.NUMERIC_BOUNDS.items():
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().sum() > df[col].isna().sum():
            problems.append(f"{col}: contains non-numeric values")
            continue
        if lo is not None and (series < lo).any():
            problems.append(f"{col}: {int((series < lo).sum())} values below {lo}")
        if hi is not None and (series > hi).any():
            problems.append(f"{col}: {int((series > hi).sum())} values above {hi}")
    return problems


def validate_features_frame(df: pd.DataFrame) -> None:
    """Validate a frame of customers to score. Raises DataValidationError."""
    problems = _feature_problems(df)
    if problems:
        raise DataValidationError("; ".join(problems))


def _iqr_outliers(series: pd.Series) -> int:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())


def validate_training_frame(df: pd.DataFrame) -> dict:
    """Validate the labelled dataset and return a JSON-serialisable report.

    Hard problems raise DataValidationError; duplicates and outliers are reported
    as information because the project deliberately keeps them.
    """
    problems = _feature_problems(df)
    if cfg.TARGET not in df.columns:
        problems.append(f"missing target column {cfg.TARGET}")
    elif df[cfg.TARGET].isna().any():
        problems.append("target has missing values")
    elif set(df[cfg.TARGET].unique()) - {0, 1}:
        problems.append("target must be binary 0/1")
    if problems:
        raise DataValidationError("; ".join(problems))

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df["CustomerId"].duplicated().sum()) if "CustomerId" in df else None,
        "target_counts": {str(k): int(v) for k, v in df[cfg.TARGET].value_counts().sort_index().items()},
        "churn_rate": float(df[cfg.TARGET].mean()),
        "iqr_outliers": {c: _iqr_outliers(df[c]) for c in cfg.NUMERIC_FEATURES},
        "leakage_columns_present_and_excluded": [c for c in cfg.EXCLUDED_COLUMNS if c in df.columns],
        "feature_columns_used": list(cfg.FEATURES),
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in cfg.NUMERIC_FEATURES},
        "categories": {c: sorted(df[c].unique().tolist()) for c in cfg.CATEGORICAL_FEATURES},
    }


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select ONLY the ten input features; identifiers and Complain never enter X."""
    return df[cfg.FEATURES].copy(), df[cfg.TARGET].astype(int)


def stratified_split(X: pd.DataFrame, y: pd.Series, test_size: float = cfg.TEST_SIZE, seed: int = cfg.RANDOM_SEED):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def threshold_grid() -> np.ndarray:
    return np.round(np.arange(cfg.THRESHOLD_GRID_START, cfg.THRESHOLD_GRID_STOP + 1e-9, cfg.THRESHOLD_GRID_STEP), 2)
