"""Can we get *better* clusters than the baseline K-Means? Honest comparison of alternatives.

    python scripts/clustering_improvement.py

Everything is fitted on the TRAIN split only; the TEST split is used to check that clusters
generalise (assignment agreement + churn separation). Exited is never used to build the unsupervised
clusters. A supervised "churn segment" tree is included separately and is clearly labelled as such.

Method families (all scikit-learn, no new dependencies):
  A  baseline        K-Means, all 13 preprocessed columns (what we had)
  B  behavioural     K-Means, only Age / Balance / NumOfProducts / IsActiveMember (drop noise columns)
  C  engineered      K-Means, B with NumOfProducts as categories, Balance as zero-flag + log
  D  gmm             Gaussian mixture on C-style features
  E  ward            Hierarchical (Ward) on C-style features
  F  gower           Gower distance + average-linkage hierarchical (handles mixed types natively)
  G  tree segments   SUPERVISED shallow decision tree leaves (uses Exited) -- not clustering

Measures (an unsupervised cluster is "good" only if all of these hold):
  * silhouette in a COMMON space (so methods are comparable), plus in own space
  * bootstrap stability (adjusted Rand index between re-fits on resamples)
  * generalisation: train-fitted model's test assignment vs a test-refit
  * usefulness: spread of churn rate between clusters on TEST (not used to build them)
  * Hopkins statistic: is there cluster tendency at all?
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from sklearn.cluster import AgglomerativeClustering, KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churn import config as cfg  # noqa: E402
from churn.data import load_dataset, split_xy, stratified_split  # noqa: E402
from churn.features import build_preprocessor  # noqa: E402

OUT = ROOT / "reports" / "clustering" / "improvement"
SEED = cfg.RANDOM_SEED
K = 4
BEHAV = ["Age", "Balance", "NumOfProducts", "IsActiveMember"]


# ------------------------------------------------------------------ feature spaces
def space_all(fit: pd.DataFrame, apply: pd.DataFrame):
    pre = build_preprocessor().fit(fit)
    return np.asarray(pre.transform(fit)), np.asarray(pre.transform(apply))


def _behav(df: pd.DataFrame) -> pd.DataFrame:
    return df[BEHAV].astype(float)


def space_behav(fit, apply):
    sc = StandardScaler().fit(_behav(fit))
    return sc.transform(_behav(fit)), sc.transform(_behav(apply))


def _eng(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["Age"] = df.Age.astype(float)
    out["Active"] = df.IsActiveMember.astype(float)
    out["BalZero"] = (df.Balance == 0).astype(float)
    out["LogBal"] = np.where(df.Balance > 0, np.log1p(df.Balance), 0.0)
    for n in (1, 2, 3):
        out[f"P{n}"] = (df.NumOfProducts == n).astype(float)
    out["P4"] = (df.NumOfProducts >= 4).astype(float)
    out["Germany"] = (df.Geography == "Germany").astype(float)
    return out


def space_eng(fit, apply):
    a, b = _eng(fit), _eng(apply)
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)


# ------------------------------------------------------------------ Gower distance
def gower_matrix(df: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Gower dissimilarity between rows of df and rows of ref (ranges taken from ref)."""
    num = ["Age", "Balance", "NumOfProducts", "Tenure", "CreditScore"]
    cat = ["IsActiveMember", "Geography", "Gender", "HasCrCard"]
    d = np.zeros((len(df), len(ref)), dtype=np.float32)
    for c in num:
        rng = float(ref[c].max() - ref[c].min()) or 1.0
        d += np.abs(df[c].to_numpy(float)[:, None] - ref[c].to_numpy(float)[None, :]) / rng
    for c in cat:
        d += (df[c].to_numpy()[:, None] != ref[c].to_numpy()[None, :]).astype(np.float32)
    return d / (len(num) + len(cat))


# ------------------------------------------------------------------ helpers
def hopkins(Z: np.ndarray, m: int = 500, seed: int = SEED) -> float:
    """~0.5 = no cluster tendency (uniform/random), -> 1.0 = strongly clustered."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(m, len(Z) - 1), replace=False)
    nn = NearestNeighbors(n_neighbors=2).fit(Z)
    w = nn.kneighbors(Z[idx], return_distance=True)[0][:, 1]
    uni = rng.uniform(Z.min(0), Z.max(0), size=(len(idx), Z.shape[1]))
    u = nn.kneighbors(uni, n_neighbors=1)[0][:, 0]
    return float(u.sum() / (u.sum() + w.sum()))


def churn_spread(labels: np.ndarray, y: np.ndarray) -> dict:
    df = pd.DataFrame({"c": labels, "y": y})
    g = df.groupby("c").y.agg(["mean", "size"])
    return dict(
        churn_min=float(g["mean"].min()),
        churn_max=float(g["mean"].max()),
        churn_range=float(g["mean"].max() - g["mean"].min()),
        smallest_share=float(g["size"].min() / len(df)),
    )


class Method:
    """fit(train) -> labels on train; predict(test) -> labels on test."""

    name: str
    family: str

    def __init__(self, name, family, space, algo):
        self.name, self.family, self.space, self.algo = name, family, space, algo

    def fit_predict(self, tr: pd.DataFrame, te: pd.DataFrame, seed: int):
        Ztr, Zte = self.space(tr, te)
        if self.algo == "kmeans":
            m = KMeans(K, n_init=10, random_state=seed).fit(Ztr)
            return m.labels_, m.predict(Zte), Ztr
        if self.algo == "gmm":
            m = GaussianMixture(K, covariance_type="full", n_init=5, random_state=seed).fit(Ztr)
            return m.predict(Ztr), m.predict(Zte), Ztr
        if self.algo == "ward":
            lab = AgglomerativeClustering(K, linkage="ward").fit_predict(Ztr)
            cent = np.vstack([Ztr[lab == c].mean(0) for c in range(K)])
            nn = NearestNeighbors(n_neighbors=1).fit(cent)
            return lab, nn.kneighbors(Zte, return_distance=False)[:, 0], Ztr
        raise ValueError(self.algo)


def common_space_sil(Zc: np.ndarray, labels: np.ndarray, seed=SEED) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(Zc, labels, sample_size=min(4000, len(Zc)), random_state=seed))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    X, y = split_xy(df)
    Xtr, Xte, ytr, yte = stratified_split(X, y)
    Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
    ytr, yte = ytr.to_numpy(), yte.to_numpy()

    # common space used to compare silhouettes fairly across methods
    Zc_tr, Zc_te = space_eng(Xtr, Xte)

    methods = [
        Method("A baseline K-Means (13 cols)", "A", space_all, "kmeans"),
        Method("B K-Means behavioural (4 cols)", "B", space_behav, "kmeans"),
        Method("C K-Means engineered", "C", space_eng, "kmeans"),
        Method("D Gaussian mixture", "D", space_eng, "gmm"),
        Method("E Ward hierarchical", "E", space_eng, "ward"),
    ]

    rows, labels_store = [], {}
    rng = np.random.default_rng(SEED)
    for m in methods:
        ltr, lte, Ztr = m.fit_predict(Xtr, Xte, SEED)
        # test-refit agreement (do the train clusters re-appear on new data?)
        lte_refit, _, _ = m.fit_predict(Xte, Xte, SEED)
        # bootstrap stability: refit on resamples, compare on the full train set via nearest-centroid
        aris = []
        for b in range(8):
            idx = rng.choice(len(Xtr), len(Xtr), replace=True)
            sub = Xtr.iloc[idx].reset_index(drop=True)
            _, lfull, _ = m.fit_predict(sub, Xtr, SEED + b + 1)
            aris.append(adjusted_rand_score(ltr, lfull))
        row = dict(
            method=m.name,
            sil_own_space=float(silhouette_score(Ztr, ltr, sample_size=4000, random_state=SEED)),
            sil_common_space=common_space_sil(Zc_tr, ltr),
            hopkins=hopkins(Ztr),
            stability_ari_mean=float(np.mean(aris)),
            stability_ari_min=float(np.min(aris)),
            test_vs_refit_ari=float(adjusted_rand_score(lte, lte_refit)),
            **{f"test_{k}": v for k, v in churn_spread(lte, yte).items()},
            **{f"train_{k}": v for k, v in churn_spread(ltr, ytr).items() if k == "churn_range"},
        )
        rows.append(row)
        labels_store[m.name] = (ltr, lte)

    # ---- F: Gower + average linkage (sample for tractability; assign test by nearest-sample medoid)
    samp = rng.choice(len(Xtr), 3500, replace=False)
    S = Xtr.iloc[samp].reset_index(drop=True)
    D = gower_matrix(S, S)
    np.fill_diagonal(D, 0)
    Dc = squareform(D.astype(np.float64), checks=False)
    link = linkage(Dc, method="average")
    lab_s = fcluster(link, t=K, criterion="maxclust") - 1
    # test assignment: mean Gower distance to each sampled cluster
    Dt = gower_matrix(Xte, S)
    lte_g = np.vstack([Dt[:, lab_s == c].mean(1) for c in range(K)]).argmin(0)
    Dtr_all = gower_matrix(Xtr, S)
    ltr_g = np.vstack([Dtr_all[:, lab_s == c].mean(1) for c in range(K)]).argmin(0)
    sil_g = float(silhouette_score(D, lab_s, metric="precomputed")) if len(set(lab_s)) > 1 else float("nan")
    rows.append(
        dict(
            method="F Gower + average-linkage",
            sil_own_space=sil_g,
            sil_common_space=common_space_sil(Zc_tr, ltr_g),
            hopkins=float("nan"),
            stability_ari_mean=float("nan"),
            stability_ari_min=float("nan"),
            test_vs_refit_ari=float("nan"),
            **{f"test_{k}": v for k, v in churn_spread(lte_g, yte).items()},
            **{f"train_{k}": v for k, v in churn_spread(ltr_g, ytr).items() if k == "churn_range"},
        )
    )
    labels_store["F Gower + average-linkage"] = (ltr_g, lte_g)

    # ---- G: SUPERVISED tree segments (uses Exited!) -- 4 leaves
    sup = DecisionTreeClassifier(max_leaf_nodes=K, min_samples_leaf=200, random_state=SEED)
    Etr, Ete = space_eng(Xtr, Xte)
    sup.fit(Etr, ytr)
    ltr_t, lte_t = sup.apply(Etr), sup.apply(Ete)
    ltr_t = pd.factorize(ltr_t)[0]
    lte_t = pd.Series(sup.apply(Ete)).map({v: i for i, v in enumerate(pd.unique(sup.apply(Etr)))}).to_numpy()
    rows.append(
        dict(
            method="G SUPERVISED tree segments (uses churn)",
            sil_own_space=float("nan"),
            sil_common_space=common_space_sil(Zc_tr, ltr_t),
            hopkins=float("nan"),
            stability_ari_mean=float("nan"),
            stability_ari_min=float("nan"),
            test_vs_refit_ari=float("nan"),
            **{f"test_{k}": v for k, v in churn_spread(lte_t, yte).items()},
            **{f"train_{k}": v for k, v in churn_spread(ltr_t, ytr).items() if k == "churn_range"},
        )
    )
    labels_store["G SUPERVISED tree segments (uses churn)"] = (ltr_t, lte_t)

    res = pd.DataFrame(rows)
    res.round(3).to_csv(OUT / "method_comparison.csv", index=False)

    # ---- sanity checks: is a higher silhouette real structure, or an artefact of the feature space?
    # (1) NULL: shuffle every column independently (keeps each column's distribution, destroys the
    #     relationships between columns) and cluster again. If the real silhouette is not clearly above
    #     this null, the "clusters" are just the marginal shapes of the columns (e.g. dummy variables).
    null_rows = []
    for name, space in (("A all 13 cols", space_all), ("C engineered", space_eng)):
        vals = []
        for r in range(5):
            r_rng = np.random.default_rng(100 + r)
            shuf = Xtr.apply(lambda col, g=r_rng: pd.Series(g.permutation(col.to_numpy()), index=col.index))
            Zs, _ = space(shuf, shuf)
            lab = KMeans(K, n_init=5, random_state=SEED).fit_predict(Zs)
            vals.append(silhouette_score(Zs, lab, sample_size=4000, random_state=SEED))
        real_Z, _ = space(Xtr, Xtr)
        real = silhouette_score(
            real_Z, KMeans(K, n_init=10, random_state=SEED).fit_predict(real_Z), sample_size=4000, random_state=SEED
        )
        null_rows.append(
            dict(space=name, real=float(real), null_mean=float(np.mean(vals)), null_max=float(np.max(vals)))
        )
    null_df = pd.DataFrame(null_rows)
    null_df.round(3).to_csv(OUT / "null_silhouette.csv", index=False)

    # (2) CONTINUOUS-ONLY: silhouette of each method's labels using only continuous, non-structural columns
    cont = ["Age", "CreditScore", "Tenure", "EstimatedSalary"]
    Zcont = StandardScaler().fit_transform(Xtr[cont])
    cont_rows = []
    for name, (ltr_m, _) in labels_store.items():
        if len(set(ltr_m)) > 1:
            cont_rows.append(
                dict(
                    method=name,
                    sil_continuous_only=float(silhouette_score(Zcont, ltr_m, sample_size=4000, random_state=SEED)),
                )
            )
    cont_df = pd.DataFrame(cont_rows)
    cont_df.round(3).to_csv(OUT / "continuous_only_silhouette.csv", index=False)

    # ---- how many K does the best unsupervised space support? (silhouette by K for C)
    krows = []
    Ztr_c, _ = space_eng(Xtr, Xte)
    for k in range(2, 9):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(Ztr_c)
        krows.append(dict(k=k, silhouette=float(silhouette_score(Ztr_c, lab, sample_size=4000, random_state=SEED))))
    kdf = pd.DataFrame(krows)
    kdf.round(3).to_csv(OUT / "k_selection_engineered.csv", index=False)

    # ---- profile of the best-looking unsupervised method (chosen by common-space silhouette among A-F)
    cand = res[~res.method.str.startswith("G")]
    best = cand.loc[cand.sil_common_space.idxmax(), "method"]
    ltr_b, lte_b = labels_store[best]
    prof = (
        Xte.assign(cluster=lte_b, Exited=yte)
        .groupby("cluster")
        .agg(
            n=("Age", "size"),
            churn=("Exited", "mean"),
            age=("Age", "mean"),
            balance=("Balance", "mean"),
            products=("NumOfProducts", "mean"),
            active=("IsActiveMember", "mean"),
            germany=("Geography", lambda s: (s == "Germany").mean()),
        )
    )
    prof.round(3).to_csv(OUT / "best_method_profile_test.csv")
    prof_g = (
        Xte.assign(cluster=lte_t, Exited=yte)
        .groupby("cluster")
        .agg(
            n=("Age", "size"),
            churn=("Exited", "mean"),
            age=("Age", "mean"),
            balance=("Balance", "mean"),
            products=("NumOfProducts", "mean"),
            active=("IsActiveMember", "mean"),
        )
    )
    prof_g.round(3).to_csv(OUT / "supervised_tree_profile_test.csv")
    rules = __import__("sklearn.tree", fromlist=["export_text"]).export_text(sup, feature_names=list(_eng(Xtr).columns))
    (OUT / "supervised_tree_rules.txt").write_text(rules)

    # ---- plot
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    short = [m.split(" ")[0] for m in res.method]
    ax[0].bar(short, res.sil_common_space, color="#4c78a8")
    ax[0].axhline(0.25, ls="--", c="grey")
    ax[0].axhline(0.5, ls="--", c="k")
    ax[0].set(title="Silhouette in a common space\n(dashed: 0.25 weak / 0.5 good)", ylabel="silhouette")
    ax[1].bar(short, res.test_churn_range, color="#f58518")
    ax[1].set(title="Churn-rate spread between clusters (TEST)", ylabel="max - min churn rate")
    ax[2].bar(short, res.stability_ari_mean, color="#54a24b")
    ax[2].set(title="Bootstrap stability (ARI; 1 = identical)", ylabel="ARI", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(OUT / "clustering_methods.png", dpi=130)

    summary = dict(
        best_unsupervised_by_common_silhouette=best,
        best_common_silhouette=float(cand.sil_common_space.max()),
        best_own_space_silhouette=float(cand.sil_own_space.max()),
    )
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.round(3).T.to_string())
    print("\nNULL silhouette (columns shuffled independently):\n", null_df.round(3).to_string(index=False))
    print(
        "\nSilhouette on continuous columns only (Age, CreditScore, Tenure, Salary):\n",
        cont_df.round(3).to_string(index=False),
    )
    print("\nSilhouette by K (engineered space):\n", kdf.round(3).to_string(index=False))
    print("\nBest unsupervised:", best, "\n", prof.round(3).to_string())
    print("\nSupervised tree segments (TEST):\n", prof_g.round(3).to_string())
    print("\nTree rules:\n", rules)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
