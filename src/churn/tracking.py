"""MLflow experiment tracking and model registration for one training run."""

from __future__ import annotations

import json
import subprocess
import tempfile
from importlib import metadata as importlib_metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay  # noqa: E402

import mlflow  # noqa: E402

from . import config as cfg  # noqa: E402
from .bundle import base_metadata  # noqa: E402
from .evaluation import apply_threshold, classification_report_text  # noqa: E402
from .features import encoded_feature_names  # noqa: E402
from .training import FitResult  # noqa: E402

REFERENCE_ROWS = 20


def configure_mlflow(tracking_uri: str | None = None, artifact_root: str | None = None, experiment: str | None = None):
    """Point MLflow at persistent storage and make sure the experiment exists."""
    uri = tracking_uri or cfg.MLFLOW_TRACKING_URI
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    name = experiment or cfg.EXPERIMENT_NAME
    existing = client.get_experiment_by_name(name)
    if existing is None:
        root = artifact_root or cfg.MLFLOW_ARTIFACT_ROOT
        if root.startswith("file:"):
            from urllib.parse import unquote, urlparse

            Path(unquote(urlparse(root).path.lstrip("/") if ":" in urlparse(root).path else urlparse(root).path)).mkdir(
                parents=True, exist_ok=True
            )
        client.create_experiment(name, artifact_location=root)
    mlflow.set_experiment(name)
    return client


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=cfg.ROOT,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _pip_requirements() -> list[str]:
    pins = []
    for name in ("scikit-learn", "pandas", "numpy", "scipy", "cloudpickle"):
        try:
            pins.append(f"{name}=={importlib_metadata.version(name)}")
        except importlib_metadata.PackageNotFoundError:
            pass
    return pins


def _save_plots(result: FitResult, out: Path) -> None:
    y, p, thr = result.y_test, result.test_proba, result.threshold
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, apply_threshold(p, thr), display_labels=["stay", "churn"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Test confusion matrix (threshold {thr:.2f})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    RocCurveDisplay.from_predictions(y, p, ax=ax, name="Logistic Regression")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("Test ROC curve")
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    PrecisionRecallDisplay.from_predictions(y, p, ax=ax, name="Logistic Regression")
    ax.axhline(float(np.mean(y)), color="k", ls="--", lw=1, label="no-skill (prevalence)")
    ax.legend()
    ax.set_title("Test precision-recall curve")
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=120)
    plt.close(fig)

    table = result.threshold_table
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for col in ("precision", "recall", "f1"):
        ax.plot(table["threshold"], table[col], label=col)
    ax.axvline(thr, color="k", ls=":", label=f"chosen {thr:.2f}")
    ax.set_xlabel("threshold (out-of-fold, training data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "threshold_curve.png", dpi=120)
    plt.close(fig)


def log_training_run(
    result: FitResult,
    *,
    run_name: str,
    register: bool = True,
    extra_tags: dict | None = None,
) -> dict:
    """Log params, metrics, artifacts and the model; optionally register a new version.

    Returns {"run_id", "model_version" (str|None)}. The new version gets the `candidate`
    alias. It is NOT promoted: promotion is a separate, gated step (registry.promote).
    """
    configure_mlflow()
    client = MlflowClient()
    pipeline = result.pipeline
    sample = result.X_train.head(REFERENCE_ROWS)
    reference_proba = pipeline.predict_proba(sample)[:, 1]
    signature = infer_signature(result.X_train.head(100), pipeline.predict_proba(result.X_train.head(100))[:, 1])
    data_hash = result.data_sha256

    with mlflow.start_run(run_name=run_name) as run, tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # ---- parameters
        mlflow.log_params({k: str(v) for k, v in result.hyperparameters.items()})
        mlflow.log_params(
            {
                "threshold": result.threshold,
                "threshold_strategy": result.threshold_strategy,
                "test_size": cfg.TEST_SIZE,
                "cv_folds": cfg.CV_FOLDS,
                "split": "stratified",
                "input_features": ",".join(cfg.FEATURES),
                "excluded_columns": ",".join(cfg.EXCLUDED_COLUMNS),
                "data_sha256": data_hash[:16],
            }
        )
        # ---- metrics (cv_* = training-split cross-validation, oof_* = validation at threshold, test_* = held-out split)
        metrics = {k: v for k, v in result.cv.items() if isinstance(v, float)}
        metrics.update({f"oof_{k}": v for k, v in result.oof_metrics.items() if isinstance(v, (int, float))})
        metrics.update({f"test_{k}": v for k, v in result.test_metrics.items() if isinstance(v, (int, float))})
        mlflow.log_metrics(metrics)

        # ---- artifacts
        _save_plots(result, tmp_dir)
        (tmp_dir / "confusion_matrix.json").write_text(
            json.dumps({k: result.test_metrics[k] for k in ("tn", "fp", "fn", "tp")}, indent=2)
        )
        (tmp_dir / "classification_report.txt").write_text(
            classification_report_text(result.y_test, result.test_proba, result.threshold)
        )
        (tmp_dir / "data_validation.json").write_text(json.dumps(result.validation_report, indent=2))
        (tmp_dir / "cv_results.json").write_text(json.dumps(result.cv, indent=2))
        (tmp_dir / "fairness_report.json").write_text(json.dumps(result.fairness, indent=2))
        result.threshold_table.to_csv(tmp_dir / "threshold_table.csv", index=False)
        clf = pipeline.named_steps["classifier"]
        pd.DataFrame(
            {
                "feature": encoded_feature_names(pipeline),
                "coefficient": clf.coef_[0],
                "odds_ratio": np.exp(clf.coef_[0]),
            }
        ).to_csv(tmp_dir / "coefficients.csv", index=False)
        sample.to_csv(tmp_dir / "reference_sample.csv", index=False)
        (tmp_dir / "reference_probabilities.json").write_text(json.dumps([float(v) for v in reference_proba]))
        metadata = base_metadata(
            run_id=run.info.run_id,
            threshold=result.threshold,
            threshold_strategy=result.threshold_strategy,
            hyperparameters=result.hyperparameters,
            git_commit=_git_commit(),
            data_sha256=data_hash,
            n_training_rows=int(len(result.X_train)),
            metrics={
                "cv": {k: v for k, v in result.cv.items() if isinstance(v, float)},
                "oof_at_threshold": result.oof_metrics,
                "test_at_threshold": result.test_metrics,
            },
            feature_names_out=encoded_feature_names(pipeline),
        )
        (tmp_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
        mlflow.log_artifacts(str(tmp_dir), artifact_path="evaluation")

        # ---- model (+ signature, input example, explicit pip requirements => no slow auto-inference)
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=result.X_train.head(5),
            pip_requirements=_pip_requirements(),
        )
        mlflow.set_tags(
            {
                "git_commit": _git_commit(),
                "model_family": "logistic_regression",
                "threshold": str(result.threshold),
                **(extra_tags or {}),
            }
        )
        version = None
        if register:
            mv = mlflow.register_model(model_info.model_uri, cfg.REGISTERED_MODEL_NAME)
            version = str(mv.version)
            for key, value in {
                "threshold": result.threshold,
                "threshold_strategy": result.threshold_strategy,
                "run_id": run.info.run_id,
                "data_sha256": data_hash,
                "scikit_learn": metadata["library_versions"]["scikit-learn"],
                "data_validation": "passed",
            }.items():
                client.set_model_version_tag(cfg.REGISTERED_MODEL_NAME, version, key, str(value))
            client.set_registered_model_alias(cfg.REGISTERED_MODEL_NAME, cfg.ALIAS_CANDIDATE, version)
        return {"run_id": run.info.run_id, "model_version": version}
