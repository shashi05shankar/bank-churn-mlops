# Experiment results

Everything below was produced by `python scripts/run_experiments.py --mlflow` and is stored in
`reports/experiments/` (`experiment_results.csv`, `gridsearch_results.csv`, `summary.json`)
and, with `--mlflow`, in the MLflow experiment `Bank-Customer-Churn-Experiments`.

## Protocol (same for every configuration)

1. One stratified 80/20 split, seed 42: 8000 training rows (1645 churners), 2000 test rows (408 churners).
2. Five-fold stratified CV on the training rows only. Scalers, encoders and resamplers are refit inside every fold
   (an `imblearn` Pipeline for the resampling variants), so nothing leaks across folds.
3. The classification threshold is chosen from the **out-of-fold** probabilities (maximum F1 over 0.05 to 0.90 in
   steps of 0.01). Test data plays no part.
4. Only then is the configuration fit on all training rows and scored once on the test rows for reporting.
5. Selection uses CV average precision. Test numbers are shown for transparency and are not used to choose.

**Caveat:** the test split was already looked at during the notebook experiments that preceded this work (including
the choice of threshold 0.25). It is therefore not a pristine holdout. CV and test numbers are reported separately for that reason.

## Results

CV columns come from the training rows. "OOF F1" is at the OOF-chosen threshold. Test columns are at that same threshold.

| Configuration | CV ROC-AUC | CV AP (sd) | OOF threshold | OOF F1 | Test precision | Test recall | Test F1 | Test ROC-AUC | Test AP | Iterations (final fit) |
|---|---|---|---|---|---|---|---|---|---|---|
| LR, 13 features, unscaled | 0.7535 | 0.4655 (0.026) | 0.29 | 0.4791 | 0.4465 | 0.5417 | 0.4895 | 0.7656 | 0.4852 | **1000 (not converged)** |
| LR, 11 features (drop_first), unscaled | 0.7513 | 0.4651 (0.028) | 0.26 | 0.4845 | 0.4196 | 0.5760 | 0.4855 | 0.7624 | 0.4790 | 1000 (not converged) |
| **LR, 13 features, scaled (baseline)** | 0.7633 | 0.4642 (0.020) | **0.25** | 0.4922 | 0.4313 | 0.6152 | 0.5071 | 0.7788 | 0.4896 | **10** |
| LR, 11 features (drop_first), scaled | 0.7633 | 0.4643 (0.020) | 0.25 | 0.4910 | 0.4313 | 0.6152 | 0.5071 | 0.7788 | 0.4897 | 14 |
| LR scaled, class_weight=balanced | 0.7668 | 0.4542 (0.018) | 0.54 | 0.5007 | 0.4130 | 0.6520 | 0.5057 | 0.7805 | 0.4779 | 10 |
| LR scaled, RandomOverSampler | 0.7668 | 0.4523 (0.017) | 0.53 | 0.4998 | 0.4027 | 0.6642 | 0.5014 | 0.7792 | 0.4753 | 10 |
| LR scaled, RandomUnderSampler | 0.7665 | 0.4528 (0.018) | 0.53 | 0.4994 | 0.4060 | 0.6618 | 0.5033 | 0.7771 | 0.4676 | 12 |
| LR scaled, SMOTE | 0.7651 | 0.4559 (0.018) | 0.56 | 0.4987 | 0.4220 | 0.6299 | 0.5054 | 0.7813 | 0.4850 | 11 |
| LR scaled, SMOTENC | 0.7632 | 0.4537 (0.022) | 0.50 | 0.4983 | 0.3905 | 0.6863 | 0.4978 | 0.7736 | 0.4764 | 11 |
| LR scaled, L1 (C=1) | 0.7632 | 0.4643 (0.020) | 0.25 | 0.4929 | 0.4298 | 0.6152 | 0.5060 | 0.7789 | 0.4899 | 16 |
| LR scaled, L2 (C=1) | 0.7633 | 0.4642 (0.020) | 0.25 | 0.4922 | 0.4313 | 0.6152 | 0.5071 | 0.7788 | 0.4896 | 10 |
| LR scaled, GridSearchCV best (C=10, L1, no class weight) | 0.7632 | 0.4644 (0.020) | 0.25 | 0.4921 | 0.4313 | 0.6152 | 0.5071 | 0.7788 | 0.4898 | 29 |
| *[optional]* RandomForest | 0.8584 | 0.6892 (0.017) | 0.30 | 0.6247 | 0.5931 | 0.6716 | 0.6299 | 0.8650 | 0.7075 | n/a |
| *[optional]* HistGradientBoosting | 0.8555 | 0.6883 (0.013) | 0.26 | 0.6126 | 0.5580 | 0.6961 | 0.6194 | 0.8677 | 0.7042 | 100 |

## Reproducing the earlier notebook results

Scaled Logistic Regression, threshold 0.25, stratified split, seed 42, `StandardScaler` on the six continuous columns only
(binary flags and one-hot columns pass through). The unified Pipeline gives:

| Metric | Reported earlier | Reproduced here |
|---|---|---|
| Accuracy | 0.756 | 0.756 |
| Precision | 0.431271 | 0.431271 |
| Recall | 0.615196 | 0.615196 |
| F1 | 0.507071 | 0.507071 |
| ROC-AUC | 0.778845 | 0.778845 |
| Average precision | 0.489634 | 0.489634 |
| Trapezoidal PR-AUC | 0.488459 | 0.488459 |
| Confusion matrix | [[1261, 331], [157, 251]] | [[1261, 331], [157, 251]] |
| Iterations | unscaled 1000, scaled 10 | unscaled 1000, scaled 10 |
| Example row: probability 0.22025360487544593, class 0, actual 0 | | first row of the test split reproduces the probability to every digit (see `reports/flows/batch_predictions.csv` after running the training flow) |

No differences needed explaining. Two things were learned while reproducing:

- Scaling *all* columns (including one-hot and binary flags) gives slightly different numbers (precision 0.431507,
  recall 0.617647, 252 true positives). The earlier result corresponds to scaling the continuous columns only, so that is what the pipeline does.
- A non-stratified split with the same seed gives a different test set (393 churners instead of 408), average precision 0.4655 instead of 0.4896.
  Stratification matters for comparing results.

The notebook, MLflow experiment `Bank-Customer-Churn` and run `Scaled-LR-Threshold-025` from the earlier Jupyter session
**were not found on this machine** (searched the project, `D:\Projects`, Downloads, Desktop and Documents).
The experiments were therefore re-implemented and re-run; they were not copied from that notebook. The run name
`Scaled-LR-Threshold-025` and experiment name `Bank-Customer-Churn` are used in the project's registry demo.

## GridSearchCV

Grid: C in {0.01, 0.1, 1, 10, 100}, penalty in {l1, l2}, class_weight in {None, balanced}; scoring = average precision;
the same 5 stratified folds as the baseline; training rows only.

- Best here: C=10, L1, no class weight, CV AP 0.46441. Earlier notebook: C=100, L1, no class weight. In this grid C=100/L1 is ranked **second**
  with CV AP 0.46439. The two differ by 0.00002, so which one "wins" depends on solver details and the exact grid, not on any real difference.
- Gain over the scaled baseline (CV AP 0.46417): **+0.00024** on average (per fold: +0.00028, +0.00006, +0.00020, +0.00018, +0.00047). The baseline's fold-to-fold standard deviation is 0.020, about 85 times larger.
  The gain is consistent in sign but far below any practical margin (0.005 was fixed in advance). **Conclusion: tuning gave a negligible improvement.**
- Why so little? With a scaled, low-dimensional problem and plenty of rows, regularisation barely matters (C from 1 to 100 changes AP in the fifth decimal).
  The limit comes from the model family (a linear model cannot represent the non-linear age and product effects), not from the hyperparameters.

## What the comparison shows

1. **Scaling** fixes convergence (10 iterations instead of 1000) and raises CV ROC-AUC from 0.7535 to 0.7633. It does not change CV AP.
2. **`drop_first` (11 features)** changes nothing in predictive performance. It only removes redundant columns.
3. **Imbalance handling does not beat threshold tuning on average precision.** Class weights, random over/undersampling, SMOTE and SMOTENC all
   have *lower* CV AP (0.452 to 0.456 vs 0.464) and similar OOF F1 (0.498 to 0.501 vs 0.492). They mostly move the probability scale, so the optimal threshold moves from 0.25 to 0.5 to 0.56. F1 differences of 0.006 to 0.009 are within noise (fold sd of AP is 0.02).
4. **L1 vs L2** gives identical results at C=1.
5. **Tree models are much better** (CV AP 0.69 vs 0.46, ROC-AUC 0.86 vs 0.76), so the data has strong non-linear structure (for example churn is 7.6% with two products but 27.7% with one, 82.7% with three, and 100% with four).

## Final selection and justification

Selection rule (fixed before looking at test numbers): among Logistic Regression variants, keep those whose CV AP is within 0.005 of the best; pick the simplest.
Seven variants qualify (CV AP 0.4642 to 0.4655, the four unscaled/scaled/drop_first pairs, L1/L2 at C=1 and the grid-search winner). The five class-weight and resampling variants fall outside it (CV AP 0.4523 to 0.4559, i.e. 0.009 to 0.013 lower). The 13-feature scaled model with default
L2 regularisation is chosen because it converges in 10 iterations (the 0.4655 unscaled variant does not converge), has no extra tuning parameters, and the tuned
variants add nothing measurable.

Threshold: chosen automatically as the maximum-F1 point on out-of-fold training predictions, which gives **0.25**, the same value found earlier in the notebook.
So 0.25 is supported by validation data, not only by test inspection. It is a recall-oriented choice (recall 0.59 OOF, precision 0.42 OOF); the right threshold ultimately depends on the cost of a missed churner versus a wasted retention offer, which is not documented anywhere in this project.

Optional models were **not** adopted, to keep Logistic Regression as the primary model as requested. If predictive quality is the goal, that decision should be revisited.
