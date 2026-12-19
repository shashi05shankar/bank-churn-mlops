# Monitoring, drift detection and retraining

## What is monitored

| Signal | How | Where |
|---|---|---|
| Input schema | missing columns, unknown categories, out-of-range values, non-0/1 flags | `monitoring.drift.schema_report` (same rules as API validation) |
| Missing values | fraction per feature; alert above 1% | `drift_report` |
| Numerical feature drift | PSI on reference deciles + two-sample KS test | `numeric_drift` |
| Categorical feature drift | PSI on category shares + chi-square test + unseen categories | `categorical_drift` |
| Prediction drift | PSI and KS of predicted probabilities; predicted churn rate, reference vs current | `drift_report` |
| Actual churn rate | when labels are supplied | `drift_report` |
| Accuracy, precision, recall, F1, ROC-AUC | when labels are supplied; compared with the champion's out-of-fold metrics | `drift_report` |
| API latency, request counts, error rate | in-process `/stats` and the JSONL request log summary | `api.Stats`, `monitoring.apilog` |

Reference distribution = the training split (same seed as training). Run it with `python flows/pipeline.py monitoring --csv batch.csv [--api-log logs/api_requests.jsonl]`.

## Thresholds (in `src/churn/config.py`) and where they come from

| Rule | Value | Source / reasoning |
|---|---|---|
| PSI warn / alert | 0.10 / 0.25 | common credit-risk convention (stable / moderate / major). A convention, not a theorem |
| KS test | p < 0.01 raises a warning if PSI is still low | with thousands of rows, KS flags tiny differences, so it only warns |
| Chi-square | p < 0.01 raises a warning | same caution |
| Unseen category | alert | the encoder would fail on it; this is a data problem |
| Missing values | alert above 1% per feature | model cannot score nulls; chosen as a practical limit |
| ROC-AUC drop | alert above 0.03 | about 4x the CV standard deviation (0.0069) |
| Recall / precision drop | alert above 0.10 | chosen so that sampling noise on a few hundred rows rarely triggers it |
| Minimum rows | 200 | below that the report warns that statistics are unreliable |

None of these were tuned on production data. They are starting points that should be calibrated against real batch-to-batch variation.

## Limitations

- PSI depends on the binning (deciles of the reference) and the batch size; small batches inflate it.
- Statistical drift is not performance loss: a shift in who the customers are can leave accuracy unchanged (see the simulation below), and performance can drop with no feature drift (concept drift).
- Performance monitoring needs labels, and churn labels arrive late; the dataset does not even say over what horizon churn is defined.
- Drift checks are per feature and ignore interactions.
- The monitoring flow is not scheduled anywhere; `flows/serve_flows.py` would do it but needs a running process.

## Simulated drift experiment (NOT production data)

The dataset has no timestamps, so real drift cannot be observed. `python scripts/simulate_drift.py` takes 4 x 500 held-out customers and injects a shift into three of them.
Labels travel with the rows and are unchanged, so these are **covariate-shift simulations only**. Output: `reports/drift_simulation/`.

| Scenario | What was injected | Status | Alerts / warnings (actual output) |
|---|---|---|---|
| no_drift | nothing | ok | none; prediction PSI 0.0068 |
| mild_drift | Age +3, Balance x1.10 | warn | warnings: Age PSI 0.116, Balance PSI 0.142, prediction PSI 0.085; no alerts |
| strong_drift | Age +10, Balance x1.30, Germany raised to 50% of rows, 30% of members set inactive | alert | alerts: Age PSI 1.69, Balance PSI 0.93, Geography PSI 0.27, prediction PSI 1.26; warning: IsActiveMember PSI 0.13. ROC-AUC on this batch 0.84 (no performance alert) |
| schema_break | 5% null Balance, 10% "Italy" Geography, 5 ages of 250 | alert | schema violations listed, Balance 5.0% missing, Geography unseen category "Italy"; no scoring attempted |

Reading it: the strong shift is detected by every feature statistic and by prediction drift, while the model's ROC-AUC on that batch actually rose (older customers are easier to classify).
That is the point of the exercise: **drift alerts say "look", not "the model is wrong"**.

## Retraining workflow

`python flows/pipeline.py retraining --scenario strong_drift` (simulated batch) or `--csv labelled_batch.csv` (a real labelled batch).

1. Monitor the batch against the reference.
2. Schema or missing-value alerts: stop and report. Retraining cannot fix broken upstream data.
3. Feature/prediction/performance alert and labels available: train a candidate on the original training rows plus half of the new batch, register it as `candidate`.
4. Compare champion and candidate on the *other half* of the new batch, which neither has seen. Record the result as a version tag.
5. Registry gates (CV floors, reproducibility, the head-to-head tag because the training data differs).
6. If everything passes, the candidate is only **eligible**. Promotion needs `--auto-promote --approved-by NAME` or `scripts/registry_cli.py promote`. Then export the bundle and redeploy through the CD workflow.
7. If anything fails, the champion is retained.

Actual run on the simulated strong-drift batch (`reports/flows_retraining_output.txt`): champion v1, candidate v5; on 500 unseen post-drift rows
champion AP 0.3902 / ROC-AUC 0.7292, candidate AP 0.3991 / ROC-AUC 0.7320; all gates passed; **promoted: false**, champion unchanged, action "candidate eligible; waiting for human approval".
(An earlier run of the same flow, before the gate was fixed to compare like with like, rejected the candidate; see CHANGELOG.)
The improvement (+0.009 AP) is small: covariate shift with an unchanged labelling relationship gives retraining little to learn.

## CI vs CD vs CT, and Prefect vs GitHub Actions

- **Continuous integration (CI)**: every change is linted, the model is rebuilt and gated, tests run, the container is built and smoke-tested. Answers "is this change safe to merge?" (`ci.yml`).
- **Continuous delivery/deployment (CD)**: a tested artifact is released to an environment. Here it is manual, approved and reversible (`cd.yml`, `deploy_server.sh`).
- **Continuous training (CT)**: the model is retrained automatically when data or performance says so. Here CT is semi-automatic: monitoring raises the alert, retraining and validation run automatically, **promotion needs a human**.
- **Prefect vs GitHub Actions**: GitHub Actions reacts to *code* events (push, pull request, manual button) and runs short, stateless jobs on GitHub's machines.
  Prefect orchestrates *data/ML work* that you run where the data and model live: scheduling, retries, task state, parameters. They complement each other: Actions ship code, Prefect runs the pipeline.
