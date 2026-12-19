import json

import numpy as np
import pandas as pd
import pytest

from churn import config as cfg
from churn.data import split_xy, stratified_split
from churn.monitoring import apilog
from churn.monitoring.drift import categorical_drift, drift_report, numeric_drift, psi_from_proportions, psi_numeric
from churn.monitoring.run import monitor_batch
from churn.monitoring.simulation import SCENARIOS
from churn.predictor import ChurnPredictor


@pytest.fixture(scope="module")
def split(df):
    X, y = split_xy(df)
    return stratified_split(X, y)  # X_train, X_test, y_train, y_test


def test_psi_basic_properties():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(a, a) == pytest.approx(0, abs=1e-9)
    assert psi_numeric(a, pd.Series(rng.normal(0, 1, 5000))) < 0.05  # same distribution, new sample
    assert psi_numeric(a, pd.Series(rng.normal(1.0, 1, 5000))) > 0.25  # one full std shift
    assert psi_from_proportions(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == pytest.approx(0, abs=1e-12)


def test_numeric_drift_flags_shift_via_psi_and_ks():
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.normal(50, 10, 3000))
    shifted = numeric_drift(ref, pd.Series(rng.normal(60, 10, 3000)))
    stable = numeric_drift(ref, pd.Series(rng.normal(50, 10, 3000)))
    assert shifted["status"] == "alert" and shifted["ks_significant"] is True
    assert stable["status"] == "ok"


def test_categorical_drift_and_unseen_category():
    ref = pd.Series(["A"] * 700 + ["B"] * 300)
    assert categorical_drift(ref, pd.Series(["A"] * 690 + ["B"] * 310))["status"] == "ok"
    shifted = categorical_drift(ref, pd.Series(["A"] * 300 + ["B"] * 700))
    assert shifted["status"] == "alert" and shifted["chi2_pvalue"] < 0.01
    unseen = categorical_drift(ref, pd.Series(["A"] * 500 + ["Z"] * 500))
    assert unseen["status"] == "alert" and unseen["unseen_categories"] == ["Z"]


def test_clean_holdout_is_not_flagged(split, bundle_dir):
    X_train, X_test, _, y_test = split
    p = ChurnPredictor.from_bundle(bundle_dir)
    rep = monitor_batch(X_test, p, reference=X_train, labels=y_test.to_numpy(), label="holdout")
    assert rep["status"] == "ok", rep["alerts"] + rep["warnings"]
    assert rep["actual_churn_rate"] == pytest.approx(0.204, abs=1e-3)
    assert rep["performance"]["roc_auc"] == pytest.approx(0.778845, abs=5e-5)  # report rounds to 4 dp
    assert rep["prediction_drift"]["cur_predicted_churn_rate"] > 0


@pytest.mark.parametrize(
    ("scenario", "expected"), [("mild_drift", "warn"), ("strong_drift", "alert"), ("schema_break", "alert")]
)
def test_simulated_scenarios_are_detected(split, bundle_dir, scenario, expected):
    X_train, X_test, _, y_test = split
    p = ChurnPredictor.from_bundle(bundle_dir)
    batch = X_test.head(600).assign(**{cfg.TARGET: y_test.head(600)})
    shifted = SCENARIOS[scenario](batch, np.random.default_rng(42)).reset_index(drop=True)
    labels = shifted.pop(cfg.TARGET).to_numpy()
    rep = monitor_batch(shifted, p, reference=X_train, labels=labels, label=scenario)
    assert rep["status"] == expected


def test_schema_break_reports_specific_problems(split, bundle_dir):
    X_train, X_test, _, _ = split
    p = ChurnPredictor.from_bundle(bundle_dir)
    broken = SCENARIOS["schema_break"](X_test.head(500).copy(), np.random.default_rng(0))
    rep = monitor_batch(broken, p, reference=X_train)
    text = " ".join(rep["alerts"])
    assert "missing values: Balance" in text and "Italy" in text and "above 100" in text
    assert "prediction_drift" not in rep  # cannot score invalid rows


def test_missing_column_is_an_alert(split):
    X_train, X_test, _, _ = split
    rep = drift_report(X_train, X_test.drop(columns=["Age"]))
    assert rep["status"] == "alert" and "missing columns" in rep["alerts"][0]


def test_small_batch_warns(split):
    X_train, X_test, _, _ = split
    rep = drift_report(X_train, X_test.head(50))
    assert any("unreliable" in w for w in rep["warnings"])


def test_performance_drop_detected_when_labels_disagree():
    ref = pd.DataFrame({c: np.arange(300) for c in cfg.NUMERIC_FEATURES + cfg.BINARY_FEATURES})
    ref["Geography"], ref["Gender"] = "France", "Male"
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    good = np.where(y == 1, 0.8, 0.1) + rng.random(300) * 0.05
    random_scores = rng.random(300)
    ref_metrics = {"roc_auc": 0.99, "recall": 0.95, "precision": 0.9}
    rep = drift_report(
        ref, ref, ref_proba=good, cur_proba=random_scores, threshold=0.5, cur_labels=y, ref_metrics=ref_metrics
    )
    assert any("performance drop: roc_auc" in a for a in rep["alerts"])
    ok = drift_report(
        ref,
        ref,
        ref_proba=good,
        cur_proba=good,
        threshold=0.5,
        cur_labels=y,
        ref_metrics={"roc_auc": 0.99, "recall": 0.95, "precision": 0.9},
    )
    assert not any("performance drop" in a for a in ok["alerts"])


def test_api_log_summary(tmp_path):
    rows = [
        {
            "path": "/predict",
            "status": 200,
            "latency_ms": 5.0,
            "n_rows": 1,
            "probabilities": [0.2],
            "model_version": "m/v1",
        },
        {
            "path": "/predict-batch",
            "status": 200,
            "latency_ms": 15.0,
            "n_rows": 3,
            "probabilities": [0.1, 0.5, 0.9],
            "model_version": "m/v1",
        },
        {
            "path": "/predict",
            "status": 422,
            "latency_ms": 1.0,
            "n_rows": 0,
            "probabilities": [],
            "model_version": "m/v1",
        },
        {
            "path": "/health",
            "status": 200,
            "latency_ms": 0.5,
            "n_rows": 0,
            "probabilities": [],
            "model_version": "m/v1",
        },
    ]
    f = tmp_path / "log.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n{half written")
    s = apilog.summarise(f)
    assert s["requests_total"] == 4 and s["rows_scored"] == 4
    assert s["errors_4xx"] == 1 and s["errors_5xx"] == 0 and s["error_rate"] == 0.25
    assert s["scored_probability_mean"] == pytest.approx(0.425)
    assert apilog.summarise(tmp_path / "none.jsonl")["requests_total"] == 0
