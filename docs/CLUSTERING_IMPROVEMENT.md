# Can we get better clusters? (K=4, fitted on the train split only)

Script: `scripts/clustering_improvement.py` · outputs: `reports/clustering/improvement/`

## Result in one paragraph
Changing the representation (fewer columns, NumOfProducts as categories, Balance as zero-flag + log) and the algorithm
(Gaussian mixture, Ward) gives **higher silhouette (0.38-0.41 vs 0.13) and much more stable clusters** (bootstrap ARI 0.90-0.995
vs 0.70). But the **shuffled-column null test shows most of that gain is an artefact**: in the engineered space, K-Means on
data whose columns were shuffled independently (no real relationships) already scores 0.34, against 0.38 for the real
data. In the baseline space it is 0.106 (null) vs 0.132 (real). So the data has **no strong natural clusters**; the groups
that appear are the discrete combinations of NumOfProducts x zero-balance, plus Age. On continuous columns only (Age,
CreditScore, Tenure, Salary) every unsupervised method scores about 0 (-0.02 to +0.02): no cluster structure there.

## Numbers (train fit; churn spread measured on TEST)
| Method | Silhouette (common space) | Bootstrap stability ARI | Churn range between clusters (test) | Smallest cluster |
|---|---|---|---|---|
| A baseline K-Means, 13 cols | 0.324 | 0.70 | 0.31 | 11.9% |
| B K-Means, 4 behavioural cols | 0.250 | 0.73 | 0.24 | 10.2% |
| C K-Means, engineered | 0.383 | 0.995 | 0.85 | **0.4%** |
| D Gaussian mixture | 0.410 | 0.90 | 0.40 | 10.6% |
| E Ward | 0.405 | 0.996 | 0.71 | 3.1% |
| F Gower + average linkage | 0.042 | n/a | 0.19 | 14.6% |
| G supervised tree (uses churn, not clustering) | 0.040 | n/a | 0.60 | 9.2% |

Caveats: silhouette is only comparable inside one space, so "common space" is the engineered space, which favours C/D/E by
construction. Cluster C's 0.4% cluster is just the 4-product customers (a dummy variable), not a discovery. The Hopkins
statistic (0.97-0.998) is unreliable on dummy columns and should be ignored.

## What is genuinely useful
* **D (Gaussian mixture)** gives four interpretable, reasonably stable groups on test: no balance + 1.2 products (churn 43%,
  n=213), balance + 1 product (25%), balance + 2 products (22%), no balance + 2 products (**3%**, n=518).
* **G (supervised tree, 4 leaves)** separates churn best (11% to 71%) with simple rules: Age above about 42 and inactive
  (71% churn); Age above about 42 and active (38%); 2 products with Age above 42 (18%); younger (11%). It is not clustering
  because it uses Exited, so it should be described as "risk segments", not "customer types".

## Recommendation
Say "the data has no strong natural clusters; segments are descriptive". If segments are wanted for reporting, use the
rule-based risk segments (G) or the Gaussian-mixture groups (D), with the caveats above. Nothing here changes the model,
champion or threshold.
