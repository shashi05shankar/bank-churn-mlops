"""Train + evaluate one Logistic Regression candidate. No MLflow in this file."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from .data import frame_sha256, split_xy, stratified_split, validate_training_frame
from .evaluation import (
    compute_metrics,
    cross_validate_pipeline,
    fairness_report,
    select_threshold,
    threshold_table,
)
from .features import build_pipeline


@dataclass
class FitResult:
    pipeline: object
    threshold: float
    threshold_strategy: str
    hyperparameters: dict
    validation_report: dict
    cv: dict  # per-fold + mean/std ROC-AUC and AP on the training split
    oof_proba: np.ndarray
    oof_metrics: dict  # out-of-fold metrics at `threshold` (validation data)
    threshold_table: pd.DataFrame
    test_metrics: dict  # held-out split, reported separately from CV
    test_proba: np.ndarray
    fairness: dict
    data_sha256: str = ""
    X_train: pd.DataFrame = field(repr=False, default=None)
    X_test: pd.DataFrame = field(repr=False, default=None)
    y_train: pd.Series = field(repr=False, default=None)
    y_test: pd.Series = field(repr=False, default=None)


def fit_and_evaluate(
    df: pd.DataFrame,
    *,
    threshold: float | None = None,
    objective: str = "f1",
    drop_first: bool = False,
    scale: bool = True,
    classifier_kwargs: dict | None = None,
    seed: int = cfg.RANDOM_SEED,
    test_size: float = cfg.TEST_SIZE,
    folds: int = cfg.CV_FOLDS,
) -> FitResult:
    """Validate -> stratified split -> CV on train -> choose threshold on OOF -> fit -> test.

    * The threshold is chosen from out-of-fold training predictions (validation data).
      Pass `threshold=` to force a fixed value (it is then labelled "fixed").
    * The test split is used once, to report final numbers; it never influences a choice.
    """
    classifier_kwargs = {"random_state": seed, **(classifier_kwargs or {})}
    validation_report = validate_training_frame(df)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=test_size, seed=seed)

    pipeline = build_pipeline(drop_first=drop_first, scale=scale, **classifier_kwargs)
    cv = cross_validate_pipeline(pipeline, X_train, y_train, folds=folds, seed=seed)
    oof_proba = cv.pop("oof_proba")

    if threshold is None:
        chosen, table = select_threshold(y_train, oof_proba, objective)
        strategy = f"max_{objective}_on_out_of_fold_predictions"
    else:
        chosen, table = float(threshold), threshold_table(y_train, oof_proba)
        strategy = "fixed_by_user"
    oof_metrics = compute_metrics(y_train, oof_proba, chosen)

    pipeline.fit(X_train, y_train)
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, chosen)
    fairness = fairness_report(X_test, y_test, test_proba, chosen)

    clf = pipeline.named_steps["classifier"]
    hyper = {
        "model": "LogisticRegression",
        "C": clf.C,
        "penalty": clf.penalty,
        "solver": clf.solver,
        "class_weight": clf.class_weight,
        "max_iter": clf.max_iter,
        "n_iter_used": int(np.max(clf.n_iter_)),
        "scaler": "StandardScaler(numeric columns only)" if scale else "none",
        "encoder": "OneHotEncoder(drop_first)" if drop_first else "OneHotEncoder(all categories)",
        "n_encoded_features": int(len(pipeline.named_steps["preprocess"].get_feature_names_out())),
        "random_state": seed,
    }
    return FitResult(
        pipeline=pipeline,
        threshold=chosen,
        threshold_strategy=strategy,
        hyperparameters=hyper,
        validation_report=validation_report,
        cv=cv,
        oof_proba=oof_proba,
        oof_metrics=oof_metrics,
        threshold_table=table,
        test_metrics=test_metrics,
        test_proba=test_proba,
        fairness=fairness,
        data_sha256=frame_sha256(df[cfg.FEATURES + [cfg.TARGET]]),
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
