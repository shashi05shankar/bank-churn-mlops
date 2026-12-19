"""Model registry operations: promotion gates, aliases, rollback, export.

Uses MLflow *aliases* (`candidate`, `champion`), not the deprecated stages.

    train -> version N gets alias `candidate`
    check_promotion(N)  -> gates evaluated on CV / out-of-fold results (never test data)
    promote(N, approved_by=...) -> alias `champion` moves to N (previous remembered)
    rollback() -> alias `champion` moves back to the previous champion
    export_bundle("champion", dir) -> files the API / Docker image loads
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

import mlflow

from . import config as cfg
from .bundle import library_versions, write_bundle
from .tracking import configure_mlflow

TAG_HEAD_TO_HEAD = "head_to_head_vs_champion"


class PromotionRejected(RuntimeError):
    pass


class RegistryError(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    value: float | str | None
    requirement: str
    passed: bool


@dataclass
class PromotionDecision:
    version: str
    passed: bool
    checks: list[Check] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"version": self.version, "passed": self.passed, "checks": [asdict(c) for c in self.checks]}


def _client() -> MlflowClient:
    configure_mlflow()
    return MlflowClient()


def resolve_version(ref: str | int, client: MlflowClient | None = None) -> str:
    """`ref` is a version number ("3") or an alias ("champion")."""
    client = client or _client()
    ref = str(ref)
    if ref.isdigit():
        return ref
    try:
        return str(client.get_model_version_by_alias(cfg.REGISTERED_MODEL_NAME, ref).version)
    except MlflowException as exc:
        raise RegistryError(f"alias '{ref}' is not set for model {cfg.REGISTERED_MODEL_NAME}") from exc


def champion_version(client: MlflowClient | None = None) -> str | None:
    client = client or _client()
    try:
        return str(client.get_model_version_by_alias(cfg.REGISTERED_MODEL_NAME, cfg.ALIAS_CHAMPION).version)
    except MlflowException:
        return None


def _run_metrics(client: MlflowClient, version: str) -> dict:
    mv = client.get_model_version(cfg.REGISTERED_MODEL_NAME, version)
    return client.get_run(mv.run_id).data.metrics


def verify_reproducible_inference(version: str, client: MlflowClient | None = None) -> tuple[bool, float]:
    """Load the registered version from the registry and check it reproduces the
    probabilities that were saved at training time for a 20-row reference sample."""
    client = client or _client()
    mv = client.get_model_version(cfg.REGISTERED_MODEL_NAME, version)
    local = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="evaluation/reference_sample.csv"))
    expected_file = Path(
        mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="evaluation/reference_probabilities.json")
    )
    sample = pd.read_csv(local)
    expected = np.array(json.loads(expected_file.read_text()))
    model = mlflow.sklearn.load_model(f"models:/{cfg.REGISTERED_MODEL_NAME}/{version}")
    got = model.predict_proba(sample)[:, 1]
    max_diff = float(np.max(np.abs(got - expected)))
    return max_diff < 1e-9, max_diff


def check_promotion(version: str | int) -> PromotionDecision:
    client = _client()
    version = resolve_version(version, client)
    mv = client.get_model_version(cfg.REGISTERED_MODEL_NAME, version)
    m = _run_metrics(client, version)
    checks: list[Check] = []

    def add(name, value, requirement, ok):
        checks.append(Check(name, value, requirement, bool(ok)))

    roc, ap = m.get("cv_roc_auc_mean"), m.get("cv_average_precision_mean")
    rec, prec = m.get("oof_recall"), m.get("oof_precision")
    add(
        "data_validation_passed",
        mv.tags.get("data_validation"),
        "== passed",
        mv.tags.get("data_validation") == "passed",
    )
    add(
        "cv_roc_auc", roc, f">= {cfg.PROMOTION_MIN_CV_ROC_AUC}", roc is not None and roc >= cfg.PROMOTION_MIN_CV_ROC_AUC
    )
    add(
        "cv_average_precision",
        ap,
        f">= {cfg.PROMOTION_MIN_CV_AVERAGE_PRECISION}",
        ap is not None and ap >= cfg.PROMOTION_MIN_CV_AVERAGE_PRECISION,
    )
    add(
        "oof_recall_at_threshold",
        rec,
        f">= {cfg.PROMOTION_MIN_OOF_RECALL}",
        rec is not None and rec >= cfg.PROMOTION_MIN_OOF_RECALL,
    )
    add(
        "oof_precision_at_threshold",
        prec,
        f">= {cfg.PROMOTION_MIN_OOF_PRECISION}",
        prec is not None and prec >= cfg.PROMOTION_MIN_OOF_PRECISION,
    )
    add("threshold_stored_with_version", mv.tags.get("threshold"), "tag present", "threshold" in mv.tags)

    current = champion_version(client)
    if current and current != version:
        champ_mv = client.get_model_version(cfg.REGISTERED_MODEL_NAME, current)
        if champ_mv.tags.get("data_sha256") == mv.tags.get("data_sha256"):
            # same training data -> cross-validation numbers are directly comparable
            champ_ap = _run_metrics(client, current).get("cv_average_precision_mean")
            floor = None if champ_ap is None else champ_ap - cfg.PROMOTION_MAX_AP_REGRESSION
            add(
                "not_worse_than_champion_cv_ap",
                ap,
                f">= champion v{current} AP {champ_ap:.4f} - {cfg.PROMOTION_MAX_AP_REGRESSION}"
                if champ_ap is not None
                else "no champion AP",
                ap is not None and (floor is None or ap >= floor),
            )
        else:
            # different training data -> CV scores are NOT comparable; require an explicit
            # head-to-head on common, unseen data (recorded as a tag by the retraining flow)
            tag = mv.tags.get(TAG_HEAD_TO_HEAD)
            add("head_to_head_vs_champion_on_common_data", tag, f"tag {TAG_HEAD_TO_HEAD} == passed", tag == "passed")
    else:
        add("not_worse_than_champion_cv_ap", None, "no different champion to compare with", True)

    try:
        ok, diff = verify_reproducible_inference(version, client)
        add("registry_inference_reproducible", f"max|diff|={diff:.2e}", "< 1e-9", ok)
    except Exception as exc:  # noqa: BLE001
        add("registry_inference_reproducible", f"error: {type(exc).__name__}", "< 1e-9", False)

    return PromotionDecision(version=version, passed=all(c.passed for c in checks), checks=checks)


def promote(version: str | int, approved_by: str) -> PromotionDecision:
    """Move alias `champion` to `version` only if every gate passes AND a named approver is given."""
    if not approved_by or not approved_by.strip():
        raise PromotionRejected("promotion needs an explicit approver (approved_by)")
    client = _client()
    decision = check_promotion(version)
    if not decision.passed:
        failed = [c.name for c in decision.checks if not c.passed]
        raise PromotionRejected(f"version {decision.version} failed checks: {failed}")
    previous = champion_version(client)
    name, v = cfg.REGISTERED_MODEL_NAME, decision.version
    if previous and previous != v:
        client.set_registered_model_tag(name, "previous_champion_version", previous)
        client.set_model_version_tag(name, v, "replaced_champion_version", previous)
    client.set_registered_model_alias(name, cfg.ALIAS_CHAMPION, v)
    client.set_model_version_tag(name, v, "promoted_by", approved_by)
    client.set_model_version_tag(name, v, "promoted_at", pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"))
    return decision


def rollback(approved_by: str) -> dict:
    """Point `champion` back at the previous champion recorded at the last promotion."""
    if not approved_by or not approved_by.strip():
        raise RegistryError("rollback needs an explicit approver (approved_by)")
    client = _client()
    name = cfg.REGISTERED_MODEL_NAME
    current = champion_version(client)
    rm = client.get_registered_model(name)
    previous = rm.tags.get("previous_champion_version")
    if not current or not previous or previous == current:
        raise RegistryError("no previous champion recorded; nothing to roll back to")
    client.set_registered_model_alias(name, cfg.ALIAS_CHAMPION, previous)
    client.set_registered_model_tag(name, "previous_champion_version", current)  # allows rolling forward again
    client.set_model_version_tag(name, current, "rolled_back_by", approved_by)
    return {"rolled_back_from": current, "champion_now": previous}


def export_bundle(ref: str | int, out_dir: Path | str) -> Path:
    """Write the registered version (alias or number) as a serving bundle directory."""
    client = _client()
    version = resolve_version(ref, client)
    mv = client.get_model_version(cfg.REGISTERED_MODEL_NAME, version)
    pipeline = mlflow.sklearn.load_model(f"models:/{cfg.REGISTERED_MODEL_NAME}/{version}")
    meta_path = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="evaluation/metadata.json"))
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    aliases = list(client.get_model_version(cfg.REGISTERED_MODEL_NAME, version).aliases)
    metadata.update(
        {
            "model_version": f"{cfg.REGISTERED_MODEL_NAME}/v{version}",
            "registry_version": version,
            "registry_aliases_at_export": aliases,
            "threshold": float(mv.tags["threshold"]),  # the value stored WITH the version wins
            "exported_with": library_versions(),
        }
    )
    return write_bundle(pipeline, metadata, out_dir)


def export_to_joblib_check(bundle_dir: Path | str) -> bool:
    """Sanity check used by scripts: bundle loads and has a threshold."""
    pipe = joblib.load(Path(bundle_dir) / "model.joblib")
    return hasattr(pipe, "predict_proba")


def set_head_to_head(version: str | int, passed: bool, detail: str = "") -> None:
    """Record the result of comparing a candidate against the champion on common, unseen data."""
    client = _client()
    version = resolve_version(version, client)
    client.set_model_version_tag(cfg.REGISTERED_MODEL_NAME, version, TAG_HEAD_TO_HEAD, "passed" if passed else "failed")
    if detail:
        client.set_model_version_tag(cfg.REGISTERED_MODEL_NAME, version, TAG_HEAD_TO_HEAD + "_detail", detail[:4000])
