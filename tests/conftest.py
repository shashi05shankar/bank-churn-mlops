"""Shared fixtures. Heavy objects (training, MLflow) are built once per session."""

from __future__ import annotations

import pytest

from churn import config as cfg
from churn.bundle import base_metadata, write_bundle
from churn.data import load_dataset
from churn.training import fit_and_evaluate


@pytest.fixture(scope="session")
def df():
    return load_dataset()


@pytest.fixture(scope="session")
def fit(df):
    """One real training run with the threshold forced to the earlier-notebook candidate (0.25)."""
    return fit_and_evaluate(df, threshold=0.25)


@pytest.fixture(scope="session")
def bundle_dir(fit, tmp_path_factory):
    meta = base_metadata(
        threshold=fit.threshold,
        threshold_strategy=fit.threshold_strategy,
        model_version="ChurnModel/vTEST",
        metrics={"oof_at_threshold": fit.oof_metrics, "test_at_threshold": fit.test_metrics},
    )
    return write_bundle(fit.pipeline, meta, tmp_path_factory.mktemp("bundle"))


@pytest.fixture(scope="session")
def customer():
    return {
        "Age": 42,
        "CreditScore": 600,
        "Tenure": 3,
        "Balance": 0.0,
        "EstimatedSalary": 50000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "Geography": "France",
        "Gender": "Female",
    }


@pytest.fixture(scope="session")
def mlflow_store(tmp_path_factory):
    """Isolated MLflow store (SQLite + local artifacts) so tests never touch the real registry."""
    root = tmp_path_factory.mktemp("mlflow")
    mp = pytest.MonkeyPatch()
    mp.setattr(cfg, "MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mp.setattr(cfg, "MLFLOW_ARTIFACT_ROOT", (root / "artifacts").as_uri())
    mp.setattr(cfg, "EXPERIMENT_NAME", "pytest-churn")
    mp.setattr(cfg, "REGISTERED_MODEL_NAME", "PytestChurnModel")
    yield root
    mp.undo()


@pytest.fixture(scope="session")
def registered(mlflow_store, fit, df):
    """Two registered versions on the SAME data (v1, v2) and one on DIFFERENT data (v3)."""
    from churn.tracking import log_training_run

    v1 = log_training_run(fit, run_name="pytest-v1")
    v2 = log_training_run(fit, run_name="pytest-v2")
    other = fit_and_evaluate(df.iloc[:9000].copy(), threshold=0.25)
    v3 = log_training_run(other, run_name="pytest-v3-different-data")
    return {"v1": v1["model_version"], "v2": v2["model_version"], "v3": v3["model_version"], "run1": v1["run_id"]}
