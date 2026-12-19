"""Prefect orchestration of the churn lifecycle.

    python flows/pipeline.py training                       # validate -> train -> log/register candidate -> gate -> batch -> monitor
    python flows/pipeline.py monitoring --csv new.csv       # drift report for a batch of customers
    python flows/pipeline.py retraining --scenario strong_drift [--auto-promote --approved-by NAME]

Tasks call Python functions directly (no subprocess, so the active interpreter and venv are
always used) and resolve every path from churn.config (no dependence on the working directory).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prefect import flow, get_run_logger, task  # noqa: E402

from churn import config as cfg  # noqa: E402
from churn import registry  # noqa: E402
from churn.bundle import base_metadata  # noqa: E402
from churn.data import load_dataset, split_xy, stratified_split, validate_training_frame  # noqa: E402
from churn.evaluation import compute_metrics  # noqa: E402
from churn.monitoring.apilog import summarise  # noqa: E402
from churn.monitoring.run import monitor_batch, write_report  # noqa: E402
from churn.monitoring.simulation import SCENARIOS  # noqa: E402
from churn.predictor import ChurnPredictor  # noqa: E402
from churn.tracking import log_training_run  # noqa: E402
from churn.training import fit_and_evaluate  # noqa: E402

REPORTS = cfg.ROOT / "reports" / "flows"


# ------------------------------------------------------------------ tasks
@task(name="validate-data")
def validate_data(data_path: str | None) -> dict:
    return validate_training_frame(load_dataset(data_path))


@task(name="train-evaluate")
def train_evaluate(data_path: str | None, threshold: float | None, df: pd.DataFrame | None = None):
    """Stratified split, preprocessing fitted on train only, CV, threshold from OOF, test metrics."""
    return fit_and_evaluate(load_dataset(data_path) if df is None else df, threshold=threshold)


@task(name="log-and-register-candidate")
def log_and_register(result, run_name: str, tags: dict | None = None) -> dict:
    return log_training_run(result, run_name=run_name, register=True, extra_tags=tags)


@task(name="promotion-gate")
def promotion_gate(version: str) -> dict:
    return registry.check_promotion(version).to_dict()


@task(name="batch-inference")
def batch_inference(result, out_path: Path) -> dict:
    """Score the held-out split with the freshly trained pipeline using the shared ChurnPredictor."""
    predictor = ChurnPredictor(
        result.pipeline, base_metadata(threshold=result.threshold, model_version="in-memory-candidate")
    )
    scored = predictor.predict_frame(result.X_test)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([result.X_test, scored], axis=1).to_csv(out_path, index=False)
    return {
        "rows": int(len(scored)),
        "predicted_churn_rate": float(scored["predicted_class"].mean()),
        "path": str(out_path),
    }


@task(name="monitor")
def monitor(result, label: str) -> dict:
    predictor = ChurnPredictor(
        result.pipeline, base_metadata(threshold=result.threshold, model_version="in-memory-candidate")
    )
    rep = monitor_batch(
        result.X_test, predictor, reference=result.X_train, labels=result.y_test.to_numpy(), label=label
    )
    write_report(rep, REPORTS / f"monitor_{label}.json")
    return {"status": rep["status"], "alerts": rep["alerts"], "warnings": rep["warnings"]}


# ------------------------------------------------------------------ flows
@flow(name="churn-training", log_prints=True)
def training_flow(data_path: str | None = None, threshold: float | None = None) -> dict:
    report = validate_data(data_path)
    print(f"data validated: {report['n_rows']} rows, churn rate {report['churn_rate']:.4f}")
    result = train_evaluate(data_path, threshold)
    info = log_and_register(result, run_name="Prefect-training")
    gate = promotion_gate(info["model_version"])
    batch = batch_inference(result, REPORTS / "batch_predictions.csv")
    mon = monitor(result, "training_holdout")
    summary = {
        "model_version": info["model_version"],
        "run_id": info["run_id"],
        "threshold": result.threshold,
        "test_metrics": {k: round(v, 4) for k, v in result.test_metrics.items() if isinstance(v, float)},
        "promotion_gate_passed": gate["passed"],
        "batch": batch,
        "monitoring": mon,
        "note": "version has alias 'candidate'; promotion to 'champion' is a separate approved step",
    }
    print(json.dumps(summary, indent=2))
    return summary


@flow(name="churn-monitoring", log_prints=True)
def monitoring_flow(current_csv: str, api_log: str | None = None, model_dir: str | None = None) -> dict:
    predictor = ChurnPredictor.from_bundle(model_dir)
    current = pd.read_csv(current_csv)
    labels = current[cfg.TARGET].to_numpy() if cfg.TARGET in current else None
    rep = monitor_batch(current, predictor, labels=labels, label=Path(current_csv).stem)
    if api_log:
        rep["api"] = summarise(api_log)
    write_report(rep, REPORTS / f"monitor_{Path(current_csv).stem}.json")
    print(f"status={rep['status']} alerts={rep['alerts']}")
    return rep


@flow(name="churn-retraining", log_prints=True)
def retraining_flow(
    scenario: str = "strong_drift",
    current_csv: str | None = None,
    auto_promote: bool = False,
    approved_by: str | None = None,
    model_dir: str | None = None,
) -> dict:
    """monitor -> alert? -> train candidate -> evaluate vs champion on unseen post-drift data -> register -> gate -> (approved) promote.

    Drift alone never deploys anything. The champion stays unless every gate passes and a named
    approver is supplied.
    """
    log = get_run_logger()
    predictor = ChurnPredictor.from_bundle(model_dir)
    df = load_dataset()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y)

    if current_csv:  # real labelled batch supplied by the operator
        current = pd.read_csv(current_csv)
        source = f"file:{current_csv}"
    else:  # SIMULATED shift of held-out customers; labels travel with the rows
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        batch = X_test.sample(n=1000, random_state=cfg.RANDOM_SEED)
        current = SCENARIOS[scenario](batch.assign(**{cfg.TARGET: y_test.loc[batch.index]}), rng).reset_index(drop=True)
        source = f"SIMULATED:{scenario}"
    labels = current[cfg.TARGET].to_numpy() if cfg.TARGET in current else None
    mon = monitor_batch(
        current.drop(columns=[cfg.TARGET], errors="ignore"), predictor, reference=X_train, labels=labels, label=source
    )
    write_report(mon, REPORTS / "retraining_trigger_monitoring.json")
    decision: dict = {
        "data_source": source,
        "monitoring_status": mon["status"],
        "alerts": mon["alerts"],
        "champion_before": registry.champion_version(),
    }

    schema_alert = any(a.startswith(("schema", "missing values")) for a in mon["alerts"])
    if schema_alert:
        decision.update(action="NO RETRAIN: data-quality/schema problem; fix the upstream data first", promoted=False)
        log.warning(decision["action"])
        return decision
    if mon["status"] != "alert":
        decision.update(action="no retraining needed", promoted=False)
        return decision
    if labels is None:
        decision.update(action="drift alert but no labels available: cannot retrain; investigate", promoted=False)
        return decision

    # ---- candidate training: original TRAIN rows + half of the labelled new batch; the other half is held out
    new = current.sample(frac=1.0, random_state=cfg.RANDOM_SEED).reset_index(drop=True)
    retrain_part, eval_part = new.iloc[: len(new) // 2], new.iloc[len(new) // 2 :]
    train_rows = df.loc[X_train.index]
    combined = pd.concat(
        [train_rows[cfg.FEATURES + [cfg.TARGET]], retrain_part[cfg.FEATURES + [cfg.TARGET]]], ignore_index=True
    )
    result = train_evaluate(None, None, df=combined)
    info = log_and_register(result, "Retraining-after-drift", tags={"trigger": "drift_alert", "data_source": source})
    version = info["model_version"]
    decision["candidate_version"] = version

    # ---- compare champion and candidate on post-drift data neither model has seen
    cand_pred = ChurnPredictor(
        result.pipeline, base_metadata(threshold=result.threshold, model_version=f"candidate-v{version}")
    )
    y_eval = eval_part[cfg.TARGET].to_numpy()
    champ_m = compute_metrics(y_eval, predictor.predict_proba(eval_part), predictor.threshold)
    cand_m = compute_metrics(y_eval, cand_pred.predict_proba(eval_part), cand_pred.threshold)
    post_drift_ok = cand_m["average_precision"] >= champ_m["average_precision"] - cfg.PROMOTION_MAX_AP_REGRESSION
    decision["post_drift_eval"] = {
        "n": len(eval_part),
        "champion": {k: round(champ_m[k], 4) for k in ("average_precision", "roc_auc", "precision", "recall", "f1")},
        "candidate": {k: round(cand_m[k], 4) for k in ("average_precision", "roc_auc", "precision", "recall", "f1")},
        "candidate_not_worse": bool(post_drift_ok),
    }
    registry.set_head_to_head(version, passed=bool(post_drift_ok), detail=json.dumps(decision["post_drift_eval"]))
    gate = promotion_gate(version)
    decision["registry_gate"] = {
        "passed": gate["passed"],
        "failed_checks": [c["name"] for c in gate["checks"] if not c["passed"]],
    }

    eligible = bool(post_drift_ok and gate["passed"])
    decision["eligible_for_promotion"] = eligible
    promoted = False
    if eligible and auto_promote and approved_by:
        registry.promote(version, approved_by=approved_by)
        promoted = True
    decision["promoted"] = promoted
    decision["champion_after"] = registry.champion_version()
    decision["action"] = (
        "candidate promoted to champion (approved)"
        if promoted
        else "candidate eligible; waiting for human approval (champion unchanged)"
        if eligible
        else "candidate REJECTED by validation criteria; champion retained"
    )
    write_report(decision, REPORTS / "retraining_decision.json")
    print(json.dumps(decision, indent=2))
    return decision


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="flow", required=True)
    sub.add_parser("training")
    m = sub.add_parser("monitoring")
    m.add_argument("--csv", required=True)
    m.add_argument("--api-log")
    r = sub.add_parser("retraining")
    r.add_argument("--scenario", default="strong_drift", choices=list(SCENARIOS))
    r.add_argument("--csv")
    r.add_argument("--auto-promote", action="store_true")
    r.add_argument("--approved-by")
    a = ap.parse_args()
    if a.flow == "training":
        training_flow()
    elif a.flow == "monitoring":
        monitoring_flow(a.csv, a.api_log)
    else:
        retraining_flow(scenario=a.scenario, current_csv=a.csv, auto_promote=a.auto_promote, approved_by=a.approved_by)
