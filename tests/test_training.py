import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from churn.evaluation import (
    apply_threshold,
    compute_metrics,
    cross_validate_pipeline,
    fairness_report,
    select_threshold,
)
from churn.features import build_pipeline


def test_candidate_reproduces_notebook_results(fit):
    """Scaled LR, 13 features, stratified split seed 42, threshold 0.25 (values reported by the notebook experiments)."""
    m = fit.test_metrics
    assert m["accuracy"] == pytest.approx(0.756, abs=1e-9)
    assert m["precision"] == pytest.approx(0.431271, abs=1e-6)
    assert m["recall"] == pytest.approx(0.615196, abs=1e-6)
    assert m["f1"] == pytest.approx(0.507071, abs=1e-6)
    assert m["roc_auc"] == pytest.approx(0.778845, abs=1e-6)
    assert m["average_precision"] == pytest.approx(0.489634, abs=1e-6)
    assert m["pr_auc_trapezoid"] == pytest.approx(0.488459, abs=1e-6)
    assert [[m["tn"], m["fp"]], [m["fn"], m["tp"]]] == [[1261, 331], [157, 251]]


def test_average_precision_and_trapezoid_pr_auc_are_distinct(fit):
    m = fit.test_metrics
    assert m["average_precision"] != m["pr_auc_trapezoid"]
    assert abs(m["average_precision"] - m["pr_auc_trapezoid"]) < 0.01


def test_scaled_model_converges_fast_unscaled_does_not(df):
    from churn.data import split_xy, stratified_split

    X, y = split_xy(df)
    X_tr, _, y_tr, _ = stratified_split(X, y)
    scaled = build_pipeline().fit(X_tr, y_tr).named_steps["classifier"]
    unscaled = build_pipeline(scale=False).fit(X_tr, y_tr).named_steps["classifier"]
    assert int(scaled.n_iter_[0]) < 50
    assert int(unscaled.n_iter_[0]) == 1000  # hits max_iter without converging


def test_probabilities_are_valid(fit):
    assert fit.test_proba.min() >= 0 and fit.test_proba.max() <= 1
    assert len(fit.test_proba) == 2000 and len(fit.oof_proba) == 8000
    assert np.isfinite(fit.test_proba).all()


def test_threshold_application_semantics():
    p = np.array([0.1, 0.25, 0.2500001, 0.9])
    assert apply_threshold(p, 0.25).tolist() == [0, 1, 1, 1]  # >= threshold
    assert apply_threshold(p, 0.0).tolist() == [1, 1, 1, 1]
    assert apply_threshold(p, 1.0).tolist() == [0, 0, 0, 0]


def test_compute_metrics_matches_sklearn_on_synthetic_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    m = compute_metrics(y, p, 0.5)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["average_precision"] == pytest.approx(average_precision_score(y, p))
    assert m["tp"] + m["fn"] == y.sum() and m["tn"] + m["fp"] == (1 - y).sum()
    assert m["precision"] == pytest.approx(m["tp"] / (m["tp"] + m["fp"]))
    assert m["recall"] == pytest.approx(m["tp"] / (m["tp"] + m["fn"]))


def test_threshold_selected_on_given_probabilities_only():
    """select_threshold has no access to test data: its answer depends only on what it is passed."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 25)
    separable = np.where(y == 1, 0.8, 0.2)
    thr, table = select_threshold(y, separable)
    assert 0.2 < thr <= 0.8
    assert table["f1"].max() == pytest.approx(1.0)


def test_chosen_threshold_comes_from_out_of_fold_not_test(df):
    from churn.training import fit_and_evaluate

    auto = fit_and_evaluate(df)
    assert auto.threshold_strategy == "max_f1_on_out_of_fold_predictions"
    thr_oof, _ = select_threshold(auto.y_train, auto.oof_proba)
    assert auto.threshold == thr_oof
    assert auto.test_metrics["threshold"] == auto.threshold


def test_cv_clones_pipeline_and_does_not_mutate_it(df):
    from churn.data import split_xy

    X, y = split_xy(df.head(2000))
    pipe = build_pipeline()
    res = cross_validate_pipeline(pipe, X, y, folds=3)
    assert not hasattr(pipe.named_steps["classifier"], "coef_")  # original stays unfitted
    assert len(res["fold_roc_auc"]) == 3 and len(res["oof_proba"]) == 2000


def test_cv_and_test_metrics_are_reported_separately(fit):
    assert "cv_roc_auc_mean" in fit.cv and "cv_average_precision_mean" in fit.cv
    assert fit.test_metrics["n"] == 2000 and fit.oof_metrics["n"] == 8000
    assert fit.cv["cv_roc_auc_mean"] != fit.test_metrics["roc_auc"]


def test_fairness_report_structure(fit):
    rep = fairness_report(fit.X_test, fit.y_test, fit.test_proba, fit.threshold)
    assert set(rep) == {"Gender", "Geography", "AgeBand"}
    assert sum(g["n"] for g in rep["Gender"]["groups"]) == 2000
    assert {g["group"] for g in rep["Geography"]["groups"]} == {"France", "Germany", "Spain"}
    assert rep["AgeBand"]["max_gap_tpr"] is not None


def test_coefficient_signs_make_sense(fit):
    coefs = dict(
        zip(
            fit.pipeline.named_steps["preprocess"].get_feature_names_out(),
            fit.pipeline.named_steps["classifier"].coef_[0],
            strict=True,
        )
    )
    assert coefs["Age"] > 0  # older customers churn more
    assert coefs["IsActiveMember"] < 0  # active members churn less
    assert coefs["Geography_Germany"] > coefs["Geography_France"]
    assert isinstance(pd.Series(coefs).abs().idxmax(), str)
