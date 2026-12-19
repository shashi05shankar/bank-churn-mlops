# Architecture

Diagrams are Mermaid (rendered by GitHub and most Markdown viewers).

## 1. System overview

```mermaid
flowchart LR
    CSV[(Customer-Churn-Records.csv)] --> V[validate_training_frame]
    V --> T[fit_and_evaluate<br/>split, CV, threshold, fit, test]
    T --> L[log_training_run]
    L --> ML[(MLflow<br/>SQLite + artifacts)]
    ML --> R{registry<br/>check_promotion}
    R -- all gates pass + named approver --> C[alias: champion]
    R -- any gate fails --> X[candidate stays; champion unchanged]
    C --> E[export_bundle]
    E --> B[[models/champion<br/>model.joblib + metadata.json]]
    B --> API[FastAPI service]
    B --> BATCH[batch_predict.py]
    B --> MON[monitoring + drift]
    API --> LOG[(api_requests.jsonl<br/>no customer data)]
    LOG --> MON
    MON -- alert --> RT[retraining flow] --> L
```

## 2. Folder structure

```
src/churn/       the library (no script logic)
  config.py      paths, feature lists, categories, bounds, thresholds, promotion gates
  data.py        load, validate, stratified split, frame hash
  features.py    build_pipeline()  <- the only preprocessing definition
  evaluation.py  metrics, threshold selection, CV with OOF, fairness slices
  training.py    fit_and_evaluate()  (no MLflow)
  tracking.py    log_training_run()  (MLflow: params, metrics, artifacts, model, register)
  registry.py    aliases, promotion gates, rollback, export
  bundle.py      write/read serving bundle, version check
  predictor.py   ChurnPredictor: validation + pipeline + threshold
  api.py         FastAPI app factory
  experiments.py comparison study
  monitoring/    drift.py, apilog.py, run.py, simulation.py
flows/           Prefect flows
scripts/         command-line entry points
tests/           pytest
reports/         generated evidence
```

## 3. Data flow

`CSV` -> validation report (counts, missing, duplicates, IQR outliers, ranges, categories, leakage columns present) ->
`split_xy` selects only the ten input columns -> stratified 80/20 split -> training rows only are used to fit
encoder, scaler and classifier -> test rows are transformed with the *training* statistics.

## 4. Training pipeline

```mermaid
flowchart TD
    D[DataFrame] --> VAL[validate: schema, nulls, categories, bounds, binary, target]
    VAL --> SPL[stratified split seed 42]
    SPL --> TR[8000 train rows]
    SPL --> TE[2000 test rows]
    TR --> CV[5-fold stratified CV<br/>pipeline cloned and refit in every fold]
    CV --> OOF[out-of-fold probabilities]
    OOF --> THR[threshold = argmax F1 on OOF]
    TR --> FIT[fit Pipeline on all train rows]
    FIT --> TEST[score test rows once at the chosen threshold]
    TE --> TEST
    THR --> TEST
```

The Pipeline (`features.build_pipeline`):

```
ColumnTransformer
  OneHotEncoder(categories fixed: Geography[France,Germany,Spain], Gender[Female,Male], handle_unknown="error")
  StandardScaler on Age, CreditScore, Tenure, Balance, EstimatedSalary, NumOfProducts
  passthrough HasCrCard, IsActiveMember
-> LogisticRegression(C=1.0, penalty=l2, solver=lbfgs, max_iter=1000)
```

## 5. Inference pipeline

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI (pydantic)
    participant P as ChurnPredictor
    participant M as sklearn Pipeline
    Client->>API: POST /predict (10 raw features)
    API->>API: validate types, ranges, categories (422 if invalid)
    API->>P: predict_records
    P->>P: validate_features_frame
    P->>M: predict_proba(raw columns)  (encode + scale inside)
    M-->>P: probability
    P->>P: class = probability >= threshold
    P-->>API: probability, class, label, threshold, model_version
    API-->>Client: JSON
    API->>API: append log line (ids, timings, probability; no features)
```

The model bundle is loaded once at startup. `/ready` returns 503 until a bundle with a matching scikit-learn version is loaded.
The batch script and the Lambda handler call the same `ChurnPredictor`.

## 6. MLflow architecture

- Tracking store: SQLite `mlflow/mlflow.db`; artifacts: `mlflow/artifacts/` (both configurable: `MLFLOW_TRACKING_URI`, `CHURN_MLFLOW_DIR`). Persistent, local, single user.
- Experiment `Bank-Customer-Churn` (training runs) and `Bank-Customer-Churn-Experiments` (comparison study).
- Each run logs: hyperparameters, `cv_*`, `oof_*` and `test_*` metrics, confusion matrix, ROC and PR curves, threshold curve, classification report,
  coefficients, fairness report, data-validation report, `metadata.json`, a 20-row reference sample with its probabilities, and the model with signature and input example.
- Registered model `ChurnModel`. Aliases: `candidate` (latest registration), `champion` (approved). Version tags: threshold, threshold strategy, data hash,
  scikit-learn version, validation status, promoted_by, promoted_at, replaced_champion_version. Registered-model tag `previous_champion_version` supports rollback.
- Reproducible inference: `verify_reproducible_inference` reloads `models:/ChurnModel/<v>` and checks it reproduces the stored probabilities (max difference < 1e-9).
- Not deployed: an MLflow server. `Dockerfile.mlflow` and the compose `mlflow` profile exist but are unverified.

## 7. Prefect orchestration

| Flow | Steps |
|---|---|
| `churn-training` | validate-data -> train-evaluate -> log-and-register-candidate -> promotion-gate -> batch-inference -> monitor |
| `churn-monitoring` | load champion bundle -> drift report on a CSV (+ API log summary) -> JSON report |
| `churn-retraining` | monitor -> (alert?) -> train candidate on original train rows + half the labelled new batch -> head-to-head on the unseen other half -> register -> gate -> promote only with `--auto-promote --approved-by` |

Tasks call Python functions in-process (no subprocess), so the interpreter and paths are those of the environment running the flow.
`flows/serve_flows.py` schedules the monitoring flow (daily 06:00 by default) via Prefect's `flow.serve`. It needs a running process; none is deployed.

## 8. Docker architecture

`python:3.14-slim` -> `pip install -r requirements.txt` (serving libraries only, no MLflow, matplotlib or Prefect) -> non-root user ->
copy `src/churn` and `models/champion` only (the `.dockerignore` is an allow-list) -> health check on `/ready` -> `uvicorn churn.api:app`.
`docker-compose.yml`: API on `127.0.0.1:${API_PORT}`, read-only root filesystem, `no-new-privileges`, a named volume for request logs; optional `mlflow` profile with its own volume.
Status: **not built here** (no Docker). An equivalent clean-venv run was done instead.

## 9. CI/CD

```mermaid
flowchart LR
    push[push / PR] --> CI
    subgraph CI [ci.yml]
      L[ruff] --> TB[build_bundle.py<br/>train + gates + export] --> PT[pytest] --> DR[drift simulation]
    end
    CI --> IMG[docker build churn-api:SHA<br/>run container, smoke_test.py]
    IMG --> ART[(artifacts: model bundle, reports, image tar)]
    ART -. manual, approval .-> CD
    subgraph CD [cd.yml]
      V[verify CI run succeeded] --> S[scp image + compose] --> LD[docker load, deploy_server.sh SHA]
      LD --> H{healthy?}
      H -- no --> RB[restore previous tag]
      H -- yes --> SM[smoke test through SSH tunnel]
    end
```

CI never deploys. CD does not build or train; it deploys the exact image CI smoke-tested, tagged with the commit SHA, and needs
(1) a successful CI run id, (2) reviewer approval on the `production-server` environment, (3) SSH key and known-hosts secrets.
**Neither workflow has been executed.**

## 10. Monitoring and retraining lifecycle

```mermaid
flowchart TD
    A[new customer batch / API log] --> B[schema, missing values, PSI, KS, chi-square,<br/>prediction drift, performance if labels]
    B -->|ok / warn| W[record report]
    B -->|schema or missing-value alert| Q[stop: fix upstream data, do NOT retrain]
    B -->|drift or performance alert + labels| C[train candidate]
    C --> D[register as candidate]
    D --> E[head-to-head vs champion on unseen post-drift rows]
    E --> F{all gates pass?}
    F -- no --> G[champion retained]
    F -- yes --> H[eligible; waits for named human approval]
    H -- approved --> I[alias champion moves; bundle exported; redeploy via CD]
    I -. problem .-> J[rollback: alias moves back; redeploy previous tag]
```

Details, thresholds and limitations: [MONITORING.md](MONITORING.md).
