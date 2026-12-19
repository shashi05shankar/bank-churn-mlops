"""Training-serving consistency and the command-line entry points."""

import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn import config as cfg
from churn.api import create_app
from churn.data import split_xy
from churn.predictor import ChurnPredictor

ROOT = cfg.ROOT


def test_training_pipeline_predictor_and_api_agree_exactly(fit, bundle_dir, tmp_path, df):
    rows = fit.X_test.head(100)
    training_proba = fit.pipeline.predict_proba(rows)[:, 1]  # what training evaluated
    predictor = ChurnPredictor.from_bundle(bundle_dir)
    direct = predictor.predict_frame(rows)
    with TestClient(create_app(bundle_dir, tmp_path / "l.jsonl")) as client:
        records = rows.to_dict("records")
        api_batch = client.post("/predict-batch", json={"customers": records}).json()["predictions"]
        api_single = [client.post("/predict", json=r).json() for r in records[:10]]
    assert (abs(direct["churn_probability"].to_numpy() - training_proba) < 1e-12).all()
    for i, p in enumerate(api_batch):
        assert p["churn_probability"] == pytest.approx(training_proba[i], abs=1e-12)
        assert p["predicted_class"] == int(training_proba[i] >= 0.25)
    for i, p in enumerate(api_single):
        assert p["churn_probability"] == pytest.approx(api_batch[i]["churn_probability"], abs=1e-12)


def test_batch_script_matches_python_and_ignores_leaky_columns(bundle_dir, df, tmp_path):
    src = df.head(60)  # contains Complain, Exited, ids: must be tolerated and unused
    src.to_csv(tmp_path / "in.csv", index=False)
    out = tmp_path / "out.csv"
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "batch_predict.py"), "--input", str(tmp_path / "in.csv"), "--output", str(out), "--model-dir", str(bundle_dir)],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    scored = pd.read_csv(out)
    expected = ChurnPredictor.from_bundle(bundle_dir).predict_frame(src)
    assert (abs(scored["churn_probability"] - expected["churn_probability"].to_numpy()) < 1e-12).all()
    assert list(scored["predicted_class"]) == list(expected["predicted_class"])
    assert {"Complain", "Exited", "CustomerId"} <= set(scored.columns)  # carried through, not used


def test_batch_script_refuses_invalid_input(bundle_dir, df, tmp_path):
    bad = df.head(5).assign(Geography="Italy")
    bad.to_csv(tmp_path / "bad.csv", index=False)
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "batch_predict.py"), "--input", str(tmp_path / "bad.csv"), "--output", str(tmp_path / "o.csv"), "--model-dir", str(bundle_dir)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 2 and "REFUSED" in run.stderr and not (tmp_path / "o.csv").exists()


@pytest.mark.slow
def test_build_bundle_script_end_to_end(tmp_path):
    """Train -> register -> gate -> promote -> export, in an isolated MLflow dir."""
    import os

    env = {
        **os.environ,
        "CHURN_MLFLOW_DIR": str(tmp_path / "mlflow"),
        "MLFLOW_TRACKING_URI": "",
        "CHURN_MODEL_NAME": "ScriptModel",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }
    env.pop("MLFLOW_TRACKING_URI")
    env.pop("CHURN_MLFLOW_ARTIFACTS", None)
    out = tmp_path / "bundle"
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_bundle.py"), "--approved-by", "pytest", "--out", str(out)],
        capture_output=True, text=True, env=env, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    predictor = ChurnPredictor.from_bundle(out)
    assert predictor.model_version == "ScriptModel/v1"
    assert (out / "model.joblib").exists() and (out / "metadata.json").exists()
    assert (tmp_path / "mlflow" / "mlflow.db").exists()  # persistent registry metadata
    assert any((tmp_path / "mlflow" / "artifacts").rglob("model.pkl")) or any(
        (tmp_path / "mlflow" / "artifacts").rglob("MLmodel")
    )
    X, _ = split_xy(pd.read_csv(cfg.DATA_PATH).head(5))
    assert 0 <= predictor.predict_frame(X)["churn_probability"].min()
