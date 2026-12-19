# Changelog

## 1.0.0

### Fixed
- API ignored Geography and Gender (all one-hot columns forced to 0); preprocessing was duplicated in four places. Now a single scikit-learn Pipeline accepts the ten raw features.
- Unscaled Logistic Regression hit `max_iter=1000` without converging; inputs are now standardised (converges in 10 iterations).
- Train/test split was not stratified; now stratified, seed 42.
- Monitoring looked for a column `Churn` that does not exist (`Exited`).
- Prefect pipeline called bare `python` through `subprocess` (wrong interpreter); flows now call functions directly.
- GitHub workflows were in `.github/` instead of `.github/workflows/`, referenced missing files, and deployed regardless of the promotion check.
- Dockerfile referenced a non-existent `requirements.txt`.
- EDA notebook data path.
- Retraining gate compared cross-validation scores of models trained on different data; it now compares like with like, or requires a head-to-head result on unseen common data.
- Drift simulation paired resampled rows with the wrong labels (produced a false performance alert); labels now travel with rows.

### Added
- `src/churn` package, 96 tests, MLflow tracking + registry with aliases, gated promotion, rollback, threshold stored per version and applied at inference.
- FastAPI endpoints `/`, `/health`, `/ready`, `/model-info`, `/predict`, `/predict-batch`, `/stats` with strict validation and privacy-preserving request logs.
- Experiments: scaling, drop_first, class weights, over/under-sampling, SMOTE, SMOTENC, L1/L2, GridSearchCV, optional tree models; fair protocol.
- Drift monitoring (PSI, KS, chi-square, missing values, schema, prediction drift, performance) and a simulated-drift experiment.
- Prefect training, monitoring and retraining flows; controlled retraining with human approval.
- Dockerfile, compose, `.dockerignore`, `.env.example`, CI and CD workflows (never executed), `smoke_test.py`, `deploy_server.sh`.
- Documentation set under `docs/`.

### Changed
- scikit-learn pinned to 1.7.2 (1.10 removed `penalty`/`C` from `LogisticRegression`); results are identical.

### Not done / not verified
- Docker build and run, GitHub Actions runs, server deployment, AWS deployment, real (non-simulated) drift.
