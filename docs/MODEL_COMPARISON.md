# Model comparison experiment

Script: `scripts/model_comparison.py`. Raw numbers: `reports/model_comparison/` (`model_summary.csv`, `model_comparison_raw_results.md`, `segment_results.csv`, `segment_ap_difference_vs_baseline.csv`, `segment_ap_difference_vs_lr_interaction.csv`, importance CSVs, `plots/`).
MLflow experiment: `Bank-Customer-Churn-Model-Comparison` (14 model runs + one SUMMARY run). Nothing was registered, promoted or deployed. The champion is still `ChurnModel` v1 at threshold 0.25.

**Test-split numbers below are retrospective evaluation.** That split was examined in earlier notebook work and the segment analysis, so it is not an independent final validation. Decisions should rest on the cross-validated and out-of-fold numbers.

## How the comparison was made

- Inputs: the same ten features as the production model. `Complain` and all identifier/other columns are excluded.
- Same stratified 80/20 split (seed 42) and the same 5 outer cross-validation folds for all 14 configurations (7 models x unweighted/class-weighted).
- Tuning (small grids, scored by average precision) happens inside every outer training fold with 3 inner folds, so validation folds never influence hyper-parameters (nested CV). Preprocessing is inside each pipeline. XGBoost's class weight is computed from each training fold.
- Preprocessing per algorithm: Logistic Regression uses one-hot + standardisation; Decision Tree, Random Forest and XGBoost get one-hot only (no scaling); CatBoost gets the raw frame and treats Geography and Gender as categorical natively.
- Primary selection metric: mean fold average precision (AP). Secondary: ROC-AUC. Each model's threshold = maximum F1 on its own out-of-fold predictions.
- The LR variants' feature engineering: `NumOfProducts` as categories 1-4; `AgeXInactive = max(Age-40, 0) x (1-IsActiveMember)`. The form of that interaction was suggested by looking at the training rows in the segment analysis and the cut-off 40 was hand-picked, so treat its gain as slightly optimistic.
- Hyper-parameter grids are small (3 to 6 combinations); better tuning could change the ranking of close models. The baseline here tunes C (it chose 10), so it differs very slightly from the production C=1.

## Results (5-fold CV on the 8000 training rows, mean of fold validation scores)

| Model (unweighted) | CV AP | CV ROC-AUC | Train AP | Train minus validation AP | Fit time |
|---|---|---|---|---|---|
| CatBoost | **0.7101** | 0.8683 | 0.739 | 0.029 | 345 s |
| Random Forest | 0.6892 | 0.8591 | 0.864 | **0.174** | 46 s |
| XGBoost | 0.6837 | 0.8536 | 0.695 | 0.012 | 17 s |
| LR + categorical products + Age x Inactive | 0.6516 | 0.8377 | 0.653 | 0.002 | 1.4 s |
| Decision Tree | 0.6430 | 0.8325 | 0.734 | 0.091 | 2 s |
| LR + categorical products | 0.6156 | 0.8283 | 0.618 | 0.003 | 1.2 s |
| **Current scaled LR** | 0.4643 | 0.7632 | 0.464 | 0.000 | 8 s |

Class-weighted versions: CatBoost 0.7067, XGBoost 0.6813, Random Forest 0.6727, LR+interaction 0.6495, Decision Tree 0.6250, LR+products 0.6098, scaled LR 0.4543. Weighting never improved CV AP (differences of -0.002 to -0.018).

Fold-by-fold, CatBoost beat Random Forest in 5/5 folds (mean +0.021), XGBoost in 5/5 (+0.026) and the best Logistic Regression in 5/5 (+0.059). The fold sd of AP is about 0.017, so CatBoost's lead over Random Forest and XGBoost is consistent but small; it is not a large effect.

Out-of-fold metrics at each model's own threshold (8000 rows):

| Model (unweighted) | Threshold | Accuracy | Precision | Recall | F1 | Brier | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|
| CatBoost | 0.30 | 0.850 | 0.628 | 0.644 | 0.636 | 0.101 | 5748 / 622 / 580 / 1050 |
| Random Forest | 0.32 | 0.849 | 0.632 | 0.617 | 0.624 | 0.105 | 5785 / 585 / 625 / 1005 |
| XGBoost | 0.31 | 0.848 | 0.635 | 0.604 | 0.619 | 0.107 | 5804 / 566 / 646 / 984 |
| LR + products + interaction | 0.27 | 0.823 | 0.559 | 0.624 | 0.590 | 0.110 | 5569 / 801 / 613 / 1017 |
| Decision Tree | 0.36 | 0.839 | 0.608 | 0.589 | 0.599 | 0.111 | 5752 / 618 / 670 / 960 |
| LR + products | 0.33 | 0.824 | 0.569 | 0.568 | 0.569 | 0.117 | 5669 / 701 / 704 / 926 |
| Scaled LR (current) | 0.25 | 0.751 | 0.421 | 0.594 | 0.493 | 0.137 | 5040 / 1330 / 662 / 968 |

Retrospective test results (2000 customers, same thresholds): CatBoost AP 0.737, ROC-AUC 0.884, precision 0.623, recall 0.684, F1 0.652, Brier 0.096; Random Forest AP 0.709; XGBoost AP 0.702; LR+interaction AP 0.682; Decision Tree AP 0.656; LR+products AP 0.639; scaled LR AP 0.490. Every test AP was within 0.04 of its CV AP (higher in all cases), and the ranking of the unweighted models is the same as in CV. Full confusion matrices for all 14 configurations are in `model_comparison_raw_results.md`.

## Overfitting

- **Random Forest overfits clearly**: training AP 0.864 against validation 0.689 (gap 0.174; the weighted version 0.205). Its trees are deep (depth 10, 5 samples per leaf) and memorise training rows. Its validation score is still good, so it is "overfit but still useful".
- **Decision Tree**: gap 0.091. A single deep tree (depth 8) fits noise.
- **CatBoost** (gap 0.029), **XGBoost** (0.012) and all Logistic Regression variants (about 0.00 to 0.003) generalise almost as well as they fit.
- The selected CatBoost/XGBoost settings are the shallowest and slowest-learning in their grids (depth 4, learning rate 0.03; depth 2, learning rate 0.03), i.e. cross-validation preferred simple models. If grids had allowed even simpler models they might have been chosen.

## Segments (same K=4 K-Means segments as the segment analysis)

Average precision per segment, out-of-fold on the 8000 training rows (more customers per cell than the test split):

| Model (unweighted) | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---|---|---|---|
| Scaled LR (current) | 0.479 | 0.280 | 0.395 | 0.568 |
| LR + products | 0.480 | 0.547 | 0.723 | 0.636 |
| LR + products + interaction | 0.494 | 0.541 | 0.734 | 0.761 |
| Decision Tree | 0.481 | 0.487 | 0.709 | 0.796 |
| Random Forest | 0.526 | 0.545 | 0.753 | 0.842 |
| XGBoost | 0.514 | 0.529 | 0.752 | 0.835 |
| CatBoost | 0.540 | 0.574 | 0.769 | 0.852 |

ROC-AUC per segment (OOF), scaled LR vs CatBoost: cluster 1 0.709 vs 0.870, cluster 2 0.696 vs 0.867, cluster 3 0.633 vs 0.884.

**Do the complex models improve Clusters 1, 2 and 3?**

- **Versus the current scaled LR: yes, a lot, with 95% paired-bootstrap intervals that exclude zero in every case** (OOF, e.g. AP gain for CatBoost +0.29 / +0.37 / +0.29 in clusters 1 / 2 / 3). Most of that gain comes from the *representation* of `NumOfProducts`, not from algorithm complexity: plain LR with products as categories already reaches 0.547 / 0.723 in clusters 1 and 2.
- **Versus the best Logistic Regression (products categorical + interaction)** (`segment_ap_difference_vs_lr_interaction.csv`), CatBoost's extra OOF AP is: cluster 0 +0.046 [+0.03, +0.06], cluster 1 +0.032 [+0.01, +0.05], cluster 2 +0.035 [+0.02, +0.05], cluster 3 +0.091 [+0.06, +0.12]. Cluster 3 benefits most. Random Forest adds +0.081 in cluster 3 but only +0.004 in cluster 1 (interval includes zero); XGBoost adds +0.074 in cluster 3 and is no better than the LR in cluster 1 (-0.012, interval includes zero).
- On the retrospective test split the CatBoost extra gain is +0.020 (cluster 1, interval includes zero), +0.051 (cluster 2) and +0.075 (cluster 3); test segments have only 650, 398 and 238 customers, so intervals are wide.
- The interaction term matters mostly in cluster 3 (older customers): LR AP 0.636 without it, 0.761 with it. This matches the earlier finding that inactive older customers churn at about 83%.

## Feature importance

Permutation importance (drop in test AP when one feature is shuffled; test split, retrospective; `plots/permutation_importance.png`):
for CatBoost the largest drops are NumOfProducts 0.290, Age 0.265, IsActiveMember 0.097, Balance 0.053, Geography 0.044. For XGBoost: NumOfProducts 0.265, Age 0.255, IsActiveMember 0.085, Geography 0.022. For Random Forest: Age 0.272, NumOfProducts 0.241, IsActiveMember 0.096, Balance 0.037. Credit score, salary, tenure and card ownership are about 0 for every model. For the *scaled* Logistic Regression NumOfProducts is only 0.003, which confirms that a single linear term cannot use that feature; Age 0.201 and IsActiveMember 0.116 are what it relies on.

SHAP (TreeExplainer; CatBoost's native SHAP; 1000 test customers; `shap_mean_abs_test_retrospective.csv`, `plots/shap_beeswarm_xgboost.png`) ranks the same features at the top: Age, NumOfProducts, IsActiveMember, then Germany. SHAP values for CatBoost and XGBoost are in log-odds units and for Random Forest and Decision Tree in probability units, so compare rankings, not magnitudes, across models. SHAP was not computed for Logistic Regression (its coefficients are the explanation).
Both methods describe what each model *uses*, not causes of churn, and correlated features (for example Balance, Geography and NumOfProducts) share credit.

## Why each model performs as it does (evidence vs. interpretation)

| Model | What the numbers show | Plain-language explanation (interpretation) |
|---|---|---|
| Scaled LR | AP 0.464; NumOfProducts importance about 0 | Treats "number of products" as a straight line, but churn is 8% with 2 products and 28% with 1, 83% with 3 and 100% with 4. A straight line cannot represent a dip then a spike. |
| LR + categorical products | AP 0.616 (+0.15) | Giving each product count its own weight fixes the main flaw. Still linear in everything else. |
| LR + products + interaction | AP 0.652 (+0.036 more) | Lets the age effect apply mainly to inactive customers, which helps older customers (cluster 3). Hand-designed, so it needed prior insight. |
| Decision Tree | AP 0.643, train/val gap 0.09 | Finds non-linear splits automatically but one tree is unstable and memorises noise. |
| Random Forest | AP 0.689, gap 0.17 | Averages many trees so it is stable and strong, but individual trees are deep and fit the training rows closely. |
| XGBoost | AP 0.684, gap 0.012 | Builds many small trees, each fixing the last one's errors. Shallow trees plus a low learning rate kept it from overfitting. Slightly behind CatBoost here. |
| CatBoost | AP 0.710, gap 0.029 | Same boosting idea with ordered training that reduces overfitting on small tabular data, plus native handling of Geography/Gender. Best on every segment, but slowest (about 345 s for nested tuning vs 17 s for XGBoost). The reason it beats XGBoost here is a hypothesis; it was not isolated. |
| Class weighting | CV AP lower by 0.003 to 0.018; Brier worse (0.14-0.20 vs 0.10-0.14); thresholds move to about 0.5-0.67 | Weighting pretends the classes are balanced, which inflates predicted probabilities. Ranking quality (AP) does not improve, so it adds nothing when the threshold is tuned. Use unweighted models if you need honest probabilities. |

## Calibration

Unweighted models have the lowest Brier scores (CatBoost 0.101 OOF / 0.096 test; scaled LR 0.137 / 0.134). Class-weighted models are visibly less calibrated (CatBoost weighted Brier 0.141, LR weighted 0.196). See `plots/curves_oof.png` and `plots/curves_test_retro.png`. No post-hoc calibration was applied.

## Limitations

- The test split is retrospective; no independent validation set exists. The data have no timestamps, so a time-based validation is impossible.
- With 14 configurations compared, the best CV score is slightly optimistic. The gaps between CatBoost, Random Forest and XGBoost (0.02 to 0.03 AP) are about one fold standard deviation; the gap to Logistic Regression (about 0.06) and to scaled LR (about 0.25) is much larger and consistent across folds.
- Small grids and a single random seed. Random-forest, XGBoost and CatBoost results could move a little with other seeds or wider grids.
- Segment results rest on K-Means clusters fitted on training rows and have wide intervals on the test split (238 to 714 customers per cluster).
- Gains from gradient boosting come at a cost: CatBoost is 40 to 250 times slower to tune than the logistic models, harder to explain to customers or regulators, and brings three more libraries (XGBoost, CatBoost, SHAP: `requirements-experiments.txt`, not in the serving image).
- Fairness was not re-evaluated for the new models; the gaps found for the scaled LR (Germany, gender, age 60+) may differ or be larger. This must be checked before any of them is considered.
- Nothing here changes the champion. Promotion would require the existing registry gates, a named approver, and retraining a bundle with the chosen pipeline.
