import json
import shutil

import pandas as pd
import pytest

from churn.bundle import ModelVersionMismatch, load_bundle, read_metadata, write_bundle
from churn.data import DataValidationError
from churn.predictor import ChurnPredictor


def test_bundle_artifacts_exist(bundle_dir):
    assert (bundle_dir / "model.joblib").stat().st_size > 0
    meta = read_metadata(bundle_dir)
    assert meta["threshold"] == 0.25
    assert meta["input_schema"]["features"][:2] == ["Age", "CreditScore"]
    assert "scikit-learn" in meta["library_versions"]


def test_load_and_predict(bundle_dir, customer):
    p = ChurnPredictor.from_bundle(bundle_dir)
    out = p.predict_records([customer])[0]
    assert 0 <= out.churn_probability <= 1
    assert out.predicted_class in (0, 1)
    assert out.prediction_label == ("Will Churn" if out.predicted_class else "Will Stay")
    assert out.threshold == 0.25 and out.model_version == "ChurnModel/vTEST"


def test_threshold_is_really_applied(bundle_dir, customer, tmp_path):
    pipe, meta = load_bundle(bundle_dir)
    prob = ChurnPredictor(pipe, meta).predict_records([customer])[0].churn_probability
    below = ChurnPredictor(pipe, {**meta, "threshold": prob - 1e-9}).predict_records([customer])[0]
    above = ChurnPredictor(pipe, {**meta, "threshold": prob + 1e-9}).predict_records([customer])[0]
    assert below.predicted_class == 1 and above.predicted_class == 0
    assert below.churn_probability == above.churn_probability


def test_geography_and_gender_change_the_prediction(bundle_dir, customer):
    """Regression test for the original training-serving skew bug."""
    p = ChurnPredictor.from_bundle(bundle_dir)
    probs = {
        (g, s): p.predict_records([dict(customer, Geography=g, Gender=s)])[0].churn_probability
        for g in ("France", "Germany", "Spain")
        for s in ("Female", "Male")
    }
    assert len(set(probs.values())) == 6  # all six combinations produce different scores
    assert probs[("Germany", "Female")] > probs[("France", "Female")]
    assert probs[("France", "Female")] > probs[("France", "Male")]


def test_extra_columns_are_ignored_and_complain_cannot_leak(bundle_dir, df):
    p = ChurnPredictor.from_bundle(bundle_dir)
    base = df.head(20)
    with_leak = base.assign(Complain=1 - base["Complain"])  # flip the leaking column
    a = p.predict_frame(base)["churn_probability"].to_numpy()
    b = p.predict_frame(with_leak)["churn_probability"].to_numpy()
    assert (a == b).all()


def test_invalid_frames_are_rejected(bundle_dir, customer):
    p = ChurnPredictor.from_bundle(bundle_dir)
    with pytest.raises(DataValidationError):
        p.predict_frame(pd.DataFrame([dict(customer, Geography="Italy")]))
    with pytest.raises(DataValidationError):
        p.predict_frame(pd.DataFrame([{k: v for k, v in customer.items() if k != "Age"}]))


def test_sklearn_version_mismatch_is_refused(bundle_dir, tmp_path):
    copy = tmp_path / "b"
    shutil.copytree(bundle_dir, copy)
    meta = json.loads((copy / "metadata.json").read_text())
    meta["library_versions"]["scikit-learn"] = "0.0.1"
    (copy / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ModelVersionMismatch):
        ChurnPredictor.from_bundle(copy)
    assert ChurnPredictor.from_bundle(copy, allow_version_mismatch=True).threshold == 0.25


def test_missing_bundle_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ChurnPredictor.from_bundle(tmp_path / "nope")


def test_write_bundle_roundtrip(fit, tmp_path):
    write_bundle(fit.pipeline, {"threshold": 0.4, "library_versions": {}}, tmp_path / "x")
    _, meta = load_bundle(tmp_path / "x")
    assert meta["threshold"] == 0.4
