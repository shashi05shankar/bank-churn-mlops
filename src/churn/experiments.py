"""Fair comparison of modelling choices.

Protocol (identical for every configuration):
  1. One stratified 80/20 split (seed 42). The 20% test part is NOT used for any choice.
  2. 5-fold stratified CV on the training part. Scalers, encoders and resamplers are
     refit inside each fold (imblearn Pipeline), so no information leaks across folds.
  3. The decision threshold is picked from the out-of-fold probabilities (max F1).
  4. Only after that, the configuration is fit on the full training part and scored
     once on the test part for reporting.
Selection uses CV average precision only. Test numbers are shown for transparency.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as cfg
from .data import split_xy, stratified_split, validate_training_frame
from .evaluation import compute_metrics, cross_validate_pipeline, select_threshold
from .features import build_classifier, build_pipeline, build_preprocessor

SEED = cfg.RANDOM_SEED
PRACTICAL_AP_MARGIN = 0.005  # an AP change smaller than this is not worth a more complex model


def _with_sampler(sampler) -> ImbPipeline:
    return ImbPipeline(
        [
            ("preprocess", build_preprocessor()),
            ("sampler", sampler),
            ("classifier", build_classifier()),
        ]
    )


def _smotenc_pipeline() -> ImbPipeline:
    """SMOTENC needs the categorical columns identified, so: ordinal-encode -> SMOTENC -> one-hot + scale."""
    cats = [list(cfg.CATEGORIES[c]) for c in cfg.CATEGORICAL_FEATURES]
    n_cat = len(cats)
    n_num = len(cfg.NUMERIC_FEATURES)
    first = ColumnTransformer(
        [
            ("ordinal", OrdinalEncoder(categories=cats), cfg.CATEGORICAL_FEATURES),
            ("rest", "passthrough", cfg.NUMERIC_FEATURES + cfg.BINARY_FEATURES),
        ]
    )
    second = ColumnTransformer(
        [
            (
                "onehot",
                OneHotEncoder(categories=[list(np.arange(len(c), dtype=float)) for c in cats]),
                list(range(n_cat)),
            ),
            ("scale", StandardScaler(), list(range(n_cat, n_cat + n_num))),
            ("binary", "passthrough", list(range(n_cat + n_num, n_cat + n_num + len(cfg.BINARY_FEATURES)))),
        ]
    )
    return ImbPipeline(
        [
            ("ordinal", first),
            ("sampler", SMOTENC(categorical_features=list(range(n_cat)), random_state=SEED)),
            ("encode_scale", second),
            ("classifier", build_classifier()),
        ]
    )


def _tree_pipeline(model) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(scale=False)), ("classifier", model)])


def configurations() -> dict:
    """name -> (pipeline, family, notes)"""
    return {
        "LR 13 features, unscaled": (build_pipeline(scale=False), "logreg", "OHE all categories, no scaling"),
        "LR 11 features (drop_first), unscaled": (
            build_pipeline(scale=False, drop_first=True),
            "logreg",
            "drop_first removes redundant dummies",
        ),
        "LR 13 features, scaled (BASELINE)": (build_pipeline(), "logreg", "StandardScaler on 6 continuous columns"),
        "LR 11 features (drop_first), scaled": (build_pipeline(drop_first=True), "logreg", ""),
        "LR scaled, class_weight=balanced": (
            build_pipeline(class_weight="balanced"),
            "logreg",
            "cost-sensitive learning",
        ),
        "LR scaled, RandomOverSampler": (
            _with_sampler(RandomOverSampler(random_state=SEED)),
            "logreg",
            "inside CV folds only",
        ),
        "LR scaled, RandomUnderSampler": (
            _with_sampler(RandomUnderSampler(random_state=SEED)),
            "logreg",
            "inside CV folds only",
        ),
        "LR scaled, SMOTE": (
            _with_sampler(SMOTE(random_state=SEED)),
            "logreg",
            "interpolates one-hot columns too (caveat)",
        ),
        "LR scaled, SMOTENC": (_smotenc_pipeline(), "logreg", "categorical-aware SMOTE"),
        "LR scaled, L1 (C=1)": (build_pipeline(penalty="l1"), "logreg", "liblinear solver"),
        "LR scaled, L2 (C=1)": (build_pipeline(penalty="l2"), "logreg", "same as baseline, explicit"),
        "[optional] RandomForest": (
            _tree_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1)),
            "optional",
            "comparison only",
        ),
        "[optional] HistGradientBoosting": (
            _tree_pipeline(HistGradientBoostingClassifier(random_state=SEED)),
            "optional",
            "comparison only",
        ),
    }


def _n_iter(pipeline) -> int | None:
    clf = pipeline.named_steps.get("classifier")
    n = getattr(clf, "n_iter_", None)
    return None if n is None else int(np.max(n))


def evaluate_configuration(name: str, pipeline, X_train, y_train, X_test, y_test) -> dict:
    t0 = time.time()
    cv = cross_validate_pipeline(pipeline, X_train, y_train)
    oof = cv.pop("oof_proba")
    thr, _ = select_threshold(y_train, oof, "f1")
    oof_m = compute_metrics(y_train, oof, thr)
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    test_m = compute_metrics(y_test, proba, thr)
    row = {
        "configuration": name,
        "cv_roc_auc": cv["cv_roc_auc_mean"],
        "cv_roc_auc_std": cv["cv_roc_auc_std"],
        "cv_ap": cv["cv_average_precision_mean"],
        "cv_ap_std": cv["cv_average_precision_std"],
        "oof_threshold": thr,
        "oof_precision": oof_m["precision"],
        "oof_recall": oof_m["recall"],
        "oof_f1": oof_m["f1"],
        "test_accuracy": test_m["accuracy"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "test_roc_auc": test_m["roc_auc"],
        "test_average_precision": test_m["average_precision"],
        "test_pr_auc_trapezoid": test_m["pr_auc_trapezoid"],
        "n_iter_final_fit": _n_iter(pipeline),
        "seconds": round(time.time() - t0, 1),
    }
    row["_fold_ap"] = cv["fold_average_precision"]
    return row


def run_grid_search(X_train, y_train) -> dict:
    """GridSearchCV on the training part only, scored by average precision."""
    base = build_pipeline()
    grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__penalty": ["l1", "l2"],
        "classifier__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=SEED)
    # liblinear supports both penalties, which keeps the grid uniform
    base.set_params(classifier__solver="liblinear")
    search = GridSearchCV(base, grid, scoring="average_precision", cv=cv, n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best_idx = int(search.best_index_)
    results = pd.DataFrame(search.cv_results_)
    fold_cols = [f"split{i}_test_score" for i in range(cfg.CV_FOLDS)]
    return {
        "search": search,
        "best_params": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
        "best_cv_ap": float(search.best_score_),
        "best_fold_ap": results.loc[best_idx, fold_cols].astype(float).tolist(),
        "results": results[
            [
                "param_classifier__C",
                "param_classifier__penalty",
                "param_classifier__class_weight",
                "mean_test_score",
                "std_test_score",
                "rank_test_score",
            ]
        ],
    }


def run_all(df: pd.DataFrame) -> dict:
    validate_training_frame(df)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    rows = [
        evaluate_configuration(name, pipe, X_train, y_train, X_test, y_test)
        for name, (pipe, _, _) in configurations().items()
    ]

    grid = run_grid_search(X_train, y_train)
    tuned = grid["search"].best_estimator_
    # re-evaluate the tuned configuration with the same protocol (liblinear, refit inside folds)
    tuned_row = evaluate_configuration(
        f"LR scaled, GridSearchCV best {grid['best_params']}", tuned, X_train, y_train, X_test, y_test
    )
    rows.append(tuned_row)

    baseline = next(r for r in rows if "BASELINE" in r["configuration"])
    paired = np.array(tuned_row["_fold_ap"]) - np.array(baseline["_fold_ap"])
    grid_summary = {
        "best_params": grid["best_params"],
        "best_cv_ap_gridsearch": grid["best_cv_ap"],
        "baseline_cv_ap": baseline["cv_ap"],
        "ap_gain_mean": float(paired.mean()),
        "ap_gain_fold_std": float(paired.std(ddof=1)),
        "ap_gain_per_fold": [float(v) for v in paired],
        "baseline_cv_ap_std": baseline["cv_ap_std"],
        "practical_margin": PRACTICAL_AP_MARGIN,
        "interpretation": (
            f"negligible: |mean AP gain| < {PRACTICAL_AP_MARGIN} (and far below the fold-to-fold AP std of the baseline)"
            if abs(paired.mean()) < PRACTICAL_AP_MARGIN
            else "gain is larger than the practical margin; inspect before adopting"
        ),
    }
    # the baseline evaluated at the earlier-notebook threshold 0.25, for the record
    base_pipe = build_pipeline().fit(X_train, y_train)
    fixed_025 = compute_metrics(y_test, base_pipe.predict_proba(X_test)[:, 1], cfg.CANDIDATE_THRESHOLD_NOTE)
    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    return {
        "table": table,
        "grid": grid_summary,
        "grid_results": grid["results"],
        "baseline_at_0.25": fixed_025,
        "rows": rows,
    }
