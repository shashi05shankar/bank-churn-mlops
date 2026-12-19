"""Registry, promotion gates, rollback and export. Uses an isolated MLflow store (slow)."""

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

import mlflow
from churn import config as cfg
from churn import registry
from churn.predictor import ChurnPredictor

pytestmark = pytest.mark.slow


def _tags(version):
    return MlflowClient().get_model_version(cfg.REGISTERED_MODEL_NAME, version).tags


def test_training_logs_required_mlflow_content(registered):
    client = MlflowClient()
    run = client.get_run(registered["run1"])
    for metric in ["cv_roc_auc_mean", "cv_average_precision_mean", "oof_recall", "test_accuracy", "test_precision", "test_recall",
                   "test_f1", "test_roc_auc", "test_average_precision", "test_pr_auc_trapezoid"]:  # fmt: skip
        assert metric in run.data.metrics, metric
    for param in ["C", "penalty", "class_weight", "threshold", "threshold_strategy", "random_state"]:
        assert param in run.data.params, param
    files = {f.path for f in client.list_artifacts(run.info.run_id, "evaluation")}
    for name in ["confusion_matrix.png", "roc_curve.png", "pr_curve.png", "classification_report.txt", "metadata.json",
                 "coefficients.csv", "fairness_report.json", "data_validation.json"]:  # fmt: skip
        assert f"evaluation/{name}" in files, name
    exp = client.get_experiment_by_name(cfg.EXPERIMENT_NAME)
    assert exp is not None and exp.name == "pytest-churn"


def test_model_has_signature_and_threshold_tag(registered):
    info = mlflow.models.get_model_info(f"models:/{cfg.REGISTERED_MODEL_NAME}/{registered['v1']}")
    assert info.signature is not None
    assert [c.name for c in info.signature.inputs.inputs] == cfg.FEATURES
    assert float(_tags(registered["v1"])["threshold"]) == 0.25


def test_new_versions_get_candidate_alias_not_champion(registered):
    client = MlflowClient()
    cand = client.get_model_version_by_alias(cfg.REGISTERED_MODEL_NAME, "candidate")
    assert str(cand.version) == registered["v3"]  # latest registration holds the alias
    assert registry.champion_version() is None


def test_gates_pass_for_good_model(registered):
    d = registry.check_promotion(registered["v1"])
    assert d.passed, [c for c in d.checks if not c.passed]
    names = {c.name for c in d.checks}
    assert {"cv_roc_auc", "cv_average_precision", "oof_recall_at_threshold", "registry_inference_reproducible"} <= names


def test_registry_inference_is_reproducible(registered):
    ok, diff = registry.verify_reproducible_inference(registered["v1"])
    assert ok and diff < 1e-9


def test_promotion_requires_named_approver(registered):
    with pytest.raises(registry.PromotionRejected, match="approver"):
        registry.promote(registered["v1"], approved_by="  ")
    assert registry.champion_version() is None


def test_failed_gate_blocks_promotion_and_keeps_champion(registered, monkeypatch):
    registry.promote(registered["v1"], approved_by="pytest")
    assert registry.champion_version() == registered["v1"]
    monkeypatch.setattr(cfg, "PROMOTION_MIN_CV_ROC_AUC", 0.99)  # impossible bar
    with pytest.raises(registry.PromotionRejected, match="cv_roc_auc"):
        registry.promote(registered["v2"], approved_by="pytest")
    assert registry.champion_version() == registered["v1"]  # unchanged


def test_different_training_data_needs_head_to_head_evidence(registered):
    d = registry.check_promotion(registered["v3"])
    check = next(c for c in d.checks if c.name == "head_to_head_vs_champion_on_common_data")
    assert not check.passed and not d.passed
    registry.set_head_to_head(registered["v3"], passed=True, detail="pytest")
    assert registry.check_promotion(registered["v3"]).passed


def test_promote_then_rollback(registered):
    assert registry.champion_version() == registered["v1"]
    registry.promote(registered["v2"], approved_by="pytest")
    assert registry.champion_version() == registered["v2"]
    t = _tags(registered["v2"])
    assert t["promoted_by"] == "pytest" and t["replaced_champion_version"] == registered["v1"]
    with pytest.raises(registry.RegistryError):
        registry.rollback(approved_by="")
    result = registry.rollback(approved_by="pytest")
    assert result == {"rolled_back_from": registered["v2"], "champion_now": registered["v1"]}
    assert registry.champion_version() == registered["v1"]


def test_export_bundle_matches_registry_model(registered, tmp_path, df):
    out = registry.export_bundle("champion", tmp_path / "champ")
    predictor = ChurnPredictor.from_bundle(out)
    assert predictor.model_version == f"{cfg.REGISTERED_MODEL_NAME}/v{registered['v1']}"
    assert predictor.threshold == float(_tags(registered["v1"])["threshold"])
    rows = df.head(30)
    from_registry = mlflow.sklearn.load_model(f"models:/{cfg.REGISTERED_MODEL_NAME}@champion")
    expected = from_registry.predict_proba(rows[cfg.FEATURES])[:, 1]
    got = predictor.predict_frame(rows)["churn_probability"].to_numpy()
    assert (abs(got - expected) < 1e-12).all()
    meta = pd.Series(predictor.metadata)
    assert meta["registry_version"] == registered["v1"]


def test_unknown_alias_raises(registered):
    with pytest.raises(registry.RegistryError):
        registry.resolve_version("no-such-alias")
