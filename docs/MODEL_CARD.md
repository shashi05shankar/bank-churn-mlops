# Model card: Bank customer churn, Logistic Regression

## Model

| | |
|---|---|
| Task | Binary classification: will a customer have `Exited = 1`? |
| Algorithm | scikit-learn `LogisticRegression` (L2, C=1.0, lbfgs, max_iter=1000), inside a `Pipeline` |
| Inputs (10) | Age, CreditScore, Tenure, Balance, EstimatedSalary, NumOfProducts, HasCrCard, IsActiveMember, Geography, Gender |
| Encoded features (13) | Geography x3 and Gender x2 (one-hot, all categories kept), six continuous columns standardised, two binary flags passed through |
| Output | probability, class (probability >= threshold), label, threshold, model version |
| Threshold | 0.25, stored in the registry version tag and in the bundle's `metadata.json`; applied in `ChurnPredictor` |
| Training data | `Customer-Churn-Records.csv`, 10,000 customers, 20.38% churn; stratified 80/20 split, seed 42 |
| Libraries | Python 3.14.4, scikit-learn 1.7.2, pandas 3.1.2, numpy 2.5.5 (recorded in the bundle; the API refuses a different scikit-learn) |

## Intended and out-of-scope use

Intended: ranking customers by churn risk to study retention ideas and to demonstrate an MLOps workflow.
Not validated for: automated decisions about customers, pricing, credit, account closure, or any use with customers outside France, Germany and Spain.

## What is not known

The dataset documentation available in this project does not define how "active member" is determined, what exactly counts as `Exited`,
or over what period churn was observed. There are no timestamps. **No prediction horizon is claimed** and the definition of an active customer is not invented here.
The origin of the data (real or synthetic) is not documented in the project.

## Features deliberately excluded

| Column | Reason |
|---|---|
| RowNumber, CustomerId, Surname | identifiers / personal data |
| Complain | **target leakage**: correlation with `Exited` is 0.996 (99.5% of complainers churned, 0.1% of non-complainers did); it is most plausibly recorded as part of the departure process (the dataset does not say) |
| Satisfaction Score, Card Type, Point Earned | not among the ten agreed inputs. Satisfaction Score may be recorded alongside complaints, but the dataset does not document when it is collected, so it is excluded as a precaution |

## Performance (threshold 0.25; produced by this repository, see reports/ and docs/EXPERIMENT_RESULTS.md)

Reported separately. The test split was examined during earlier notebook work, so it is **not** an untouched holdout.

| | Test split (2000) | Cross-validation / out-of-fold (8000) |
|---|---|---|
| ROC-AUC | 0.7788 | 0.7633 (sd 0.0069) |
| Average precision | 0.4896 | 0.4642 (sd 0.0202) |
| PR-AUC trapezoid | 0.4885 | 0.4584 (OOF) |
| Precision | 0.4313 | 0.4206 |
| Recall | 0.6152 | 0.5933 |
| F1 | 0.5071 | 0.4922 |
| Accuracy | 0.756 | 0.7506 |

Baselines: predicting "stays" for everyone gives accuracy 0.796, recall 0. Random scoring gives AP about 0.204 (the churn rate).
The model finds 251 of 408 churners in the test split at the cost of 331 false alarms (precision 43%).
Optional tree models score CV AP about 0.69, so this model leaves much predictive power unused.

Learned effects (standardised coefficients; log-odds per standard deviation): Age +0.739 (older = more churn), IsActiveMember -1.008,
Gender_Male -0.525 vs Gender_Female +0.004, Geography Germany +0.357 vs France -0.464 and Spain -0.413, Balance +0.162. Because all dummies are kept,
compare coefficients inside a group, not against zero. NumOfProducts has a U-shaped relationship with churn that a linear term cannot capture.

## Fairness evaluation (test split, threshold 0.25; descriptive, not a legal or complete fairness assessment)

| Group | n | Actual churn | Predicted positive | Precision | Recall (TPR) | False positive rate |
|---|---|---|---|---|---|---|
| Female | 932 | 25.0% | 40.7% | 0.441 | 0.717 | 0.303 |
| Male | 1068 | 16.4% | 19.0% | 0.414 | 0.480 | 0.133 |
| France | 1011 | 17.3% | 19.3% | 0.441 | 0.491 | 0.130 |
| Germany | 499 | 30.1% | 58.1% | 0.428 | 0.827 | 0.476 |
| Spain | 490 | 16.9% | 19.8% | 0.423 | 0.494 | 0.138 |
| Age <30 | 322 | 6.5% | 3.7% | 0.083 | 0.048 | 0.037 |
| Age 30-40 | 851 | 10.1% | 12.7% | 0.222 | 0.279 | 0.110 |
| Age 40-50 | 559 | 31.7% | 46.0% | 0.463 | 0.672 | 0.361 |
| Age 50-60 | 172 | 57.6% | 69.2% | 0.697 | 0.838 | 0.493 |
| Age 60+ | 96 | 26.0% | 89.6% | 0.279 | 0.960 | 0.873 |

Findings, stated plainly:
- Real churn rates differ a lot between groups (women 25% vs men 16%, Germany 30% vs 17%), and the model flags groups at very different rates.
- Women are flagged 2.1x as often as men with a false-positive rate of 30% vs 13%; Germans have a 48% false-positive rate vs 13-14% elsewhere.
- Customers aged 60+ receive an 87% false-positive rate (small group, n=96); customers under 30 are almost never flagged (recall 4.8%).
- Gender, Age and Geography are model inputs. If this model drove customer treatment, these gaps would need review (and possibly legal review) first.
  Removing the inputs would not automatically remove the gaps because other features correlate with them. ROC-AUC per group is similar for Gender and Geography (0.76 to 0.78) and lower for the youngest group (0.60).

## Limitations

- Linear model on non-linear data; recall is traded against precision by the threshold (0.25: recall 0.62, precision 0.43).
- Single split, one dataset, no external validation; CV standard deviation of AP is 0.02, so small differences between variants are noise.
- Probabilities were not checked for calibration, and the threshold has no business-cost justification in the project.
- Drift behaviour was only simulated (see MONITORING.md).
- Pickle/joblib model files must only be loaded from trusted sources.
- Training takes about 5 seconds; the registry and CI machinery is much larger than the model, which is deliberate for this learning project.

## Lifecycle

Candidates are registered with alias `candidate`. Only `scripts/registry_cli.py promote` (or the retraining flow with `--auto-promote --approved-by`) can set `champion`, and only if every gate passes:
data validation, CV ROC-AUC >= 0.74, CV AP >= 0.44, out-of-fold recall >= 0.50 and precision >= 0.35 at the stored threshold, threshold stored with the version, reproducible inference from the registry,
and either not worse than the current champion (same data) or an explicit head-to-head pass on common unseen data (different data). Test metrics are never used to approve a model.
