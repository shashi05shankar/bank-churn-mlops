# Bank Customer Churn: End-to-End MLOps

A churn-prediction system for a bank, built around one reusable scikit-learn pipeline and a full model lifecycle:
leakage-free training, experiment tracking, a model registry with gated promotion and rollback, a FastAPI service,
drift monitoring and Prefect orchestration.

## Highlights

- **Single pipeline for training and serving.** One `ColumnTransformer` + model pipeline accepts the ten raw customer
  fields, so training and inference cannot diverge.
- **Leakage control.** `Complain` is excluded (near-perfect proxy for the label). Preprocessing, feature engineering and
  tuning happen inside cross-validation folds.
- **Registry with guard rails.** MLflow aliases (`candidate`, `champion`), automated promotion gates, a named approver
  for every promotion, one-command rollback, and an exported serving bundle with the decision threshold stored per version.
- **Serving.** FastAPI with strict input validation, health/readiness endpoints, batch scoring and
  privacy-preserving request logs.
- **Monitoring.** PSI, KS and chi-square drift tests, missing-value and schema checks, prediction drift; Prefect flows for
  training, monitoring and gated retraining.
- **Model comparison.** Seven model families, weighted and unweighted, with nested cross-validation, calibration,
  per-segment evaluation and SHAP/permutation importance.
- 96 automated tests; CI runs lint, format check, tests and a model build.

## Results

Stratified 80/20 split (seed 42): 8,000 training rows, 2,000 test rows. Primary metric: average precision (AP);
secondary: ROC-AUC. Thresholds come from out-of-fold predictions. The test split was inspected during development,
so test numbers are a **retrospective evaluation, not independent validation**.

| Model (unweighted) | CV AP | CV ROC-AUC | Train - validation AP gap |
|---|---|---|---|
| CatBoost | **0.710** | 0.868 | 0.029 |
| Random Forest | 0.689 | 0.859 | 0.174 |
| XGBoost | 0.684 | 0.854 | 0.012 |
| Logistic Regression + categorical products + Age x Inactive | 0.652 | 0.838 | 0.002 |
| Decision Tree | 0.643 | 0.833 | 0.091 |
| Logistic Regression + categorical products | 0.616 | 0.828 | 0.003 |
| Logistic Regression (scaled; current champion) | 0.464 | 0.763 | 0.000 |

Most of the gain over the current champion comes from encoding `NumOfProducts` as categories (its effect is non-monotonic),
not from model complexity. Class weighting did not improve AP and worsened calibration. Details, segment results and
limitations: [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md).

The champion in the registry is the scaled Logistic Regression (threshold 0.25, test AP 0.490, ROC-AUC 0.779). It
stays the champion until a candidate passes the promotion gates and is approved by a named person.

## Quick start

Requires Python 3.14 (versions are pinned and were tested on 3.14.4).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts/build_bundle.py --approved-by "your-name"     # train, gate, promote, export models/champion
python -m pytest
$env:PYTHONPATH = "src"
python -m uvicorn churn.api:app --port 8000                  # docs at http://127.0.0.1:8000/docs
```

```bash
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements-dev.txt
export PYTHONPATH=src
python scripts/build_bundle.py --approved-by "your-name"
python -m pytest
python -m uvicorn churn.api:app --port 8000
```

Smoke test the running service: `python scripts/smoke_test.py --base-url http://127.0.0.1:8000`

## API

```bash
curl -s http://127.0.0.1:8000/predict -H "content-type: application/json" -d '{
  "Age": 42, "CreditScore": 600, "Tenure": 3, "Balance": 0.0, "EstimatedSalary": 50000.0,
  "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1, "Geography": "France", "Gender": "Female"}'
```

```json
{"churn_probability": 0.12, "predicted_class": 0, "prediction_label": "Will Stay", "threshold": 0.25, "model_version": "ChurnModel/v1"}
```

Endpoints: `/`, `/health`, `/ready`, `/model-info`, `/predict`, `/predict-batch` (1 to 1,000 customers), `/stats`.
Invalid input is rejected with a validation error that does not echo the submitted values.

## Common tasks

| Task | Command |
|---|---|
| Train a candidate and register it | `python scripts/train.py` |
| Show registry versions and aliases | `python scripts/registry_cli.py status` |
| Check promotion gates | `python scripts/registry_cli.py check 2` |
| Promote (named approver required) | `python scripts/registry_cli.py promote 2 --approved-by your-name` |
| Roll back | `python scripts/registry_cli.py rollback --approved-by your-name` |
| Export the champion for serving | `python scripts/registry_cli.py export champion --out models/champion` |
| Score a CSV | `python scripts/batch_predict.py --input customers.csv --output scored.csv` |
| Model comparison (needs `requirements-experiments.txt`) | `python scripts/model_comparison.py` |
| Customer segmentation analysis | `python scripts/kmeans_segments.py`, `python scripts/segment_evaluation.py` |
| Simulated drift experiment | `python scripts/simulate_drift.py` |
| Prefect flows | `python flows/pipeline.py training` / `monitoring --csv x.csv` / `retraining --scenario strong_drift` |
| Full lifecycle demo | `python scripts/demo_lifecycle.py --approver your-name --reset` |
| MLflow UI | `mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db` |

## Repository layout

```
src/churn/     config, data validation and splits, features (the pipeline), evaluation, training,
               MLflow tracking, registry (aliases, gates, rollback), serving bundle, FastAPI app, monitoring/
flows/         Prefect flows: training, monitoring, retraining
scripts/       command-line entry points, experiments and analyses
tests/         pytest suite
docs/          architecture, deployment, monitoring, model card, experiment write-ups
reports/       generated evidence (experiments, comparison, segments, drift simulation, lifecycle demo)
EDA/           exploratory notebook
data/          Customer-Churn-Records.csv (public bank churn dataset)
Dockerfile, docker-compose.yml, .github/workflows/{ci,cd}.yml
```

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Model card](docs/MODEL_CARD.md) · [Model comparison](docs/MODEL_COMPARISON.md) ·
[Experiment results](docs/EXPERIMENT_RESULTS.md) · [Clustering analysis](docs/CLUSTERING_IMPROVEMENT.md) ·
[Monitoring](docs/MONITORING.md) · [Deployment](docs/DEPLOYMENT.md) · [Changelog](CHANGELOG.md)

## Status and limitations

- Verified locally: training, registry lifecycle (promote, rollback, gate refusal), API with restart, batch scoring,
  Prefect training and retraining flows, 96 tests.
- Not yet verified: Docker image build, GitHub Actions runs, server deployment and AWS Lambda. Drift results come
  from simulated shifts, not production data.
- The dataset has no timestamps and no definition of "active" or of the churn horizon.
- The model uses Age, Gender and Geography; error rates differ across these groups (see the model card). Fairness has
  not been re-evaluated for the newer candidate models.
- Customer clusters from K-Means are weak (silhouette 0.10 to 0.14) and are used for description only; see
  [docs/CLUSTERING_IMPROVEMENT.md](docs/CLUSTERING_IMPROVEMENT.md).
