"""Exploratory K-Means customer segmentation (unsupervised; NOT part of the churn model).

    python scripts/kmeans_segments.py [--k 4]

Features: the same ten model inputs, preprocessed with the project's own ColumnTransformer
(one-hot + standardisation). Exited is NOT used for clustering; it is only used afterwards
to describe each segment. Output: reports/clustering/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churn import config as cfg  # noqa: E402
from churn.data import load_dataset, split_xy  # noqa: E402
from churn.features import build_preprocessor  # noqa: E402

OUT = ROOT / "reports" / "clustering"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None, help="force k (default: best silhouette in 2..8)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X, y = split_xy(df)
    Z = build_preprocessor().fit_transform(X)  # unsupervised: fitting on all rows leaks no label
    Z = np.asarray(Z)

    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=cfg.RANDOM_SEED).fit(Z)
        rows.append(
            dict(
                k=k,
                inertia=km.inertia_,
                silhouette=silhouette_score(Z, km.labels_, sample_size=5000, random_state=cfg.RANDOM_SEED),
                calinski_harabasz=calinski_harabasz_score(Z, km.labels_),
                davies_bouldin=davies_bouldin_score(Z, km.labels_),
            )
        )
    sel = pd.DataFrame(rows)
    sel.to_csv(OUT / "k_selection.csv", index=False)
    k = a.k or int(sel.loc[sel.silhouette.idxmax(), "k"])

    km = KMeans(n_clusters=k, n_init=10, random_state=cfg.RANDOM_SEED).fit(Z)
    labels = km.labels_
    # stability: re-run with other seeds, compare partitions
    ari = [
        adjusted_rand_score(labels, KMeans(n_clusters=k, n_init=10, random_state=s).fit(Z).labels_)
        for s in (1, 2, 3, 4)
    ]

    prof = X.assign(cluster=labels, Exited=y.to_numpy())
    summary = prof.groupby("cluster").agg(
        n=("Age", "size"),
        churn_rate=("Exited", "mean"),
        age=("Age", "mean"),
        balance=("Balance", "mean"),
        products=("NumOfProducts", "mean"),
        credit=("CreditScore", "mean"),
        tenure=("Tenure", "mean"),
        salary=("EstimatedSalary", "mean"),
        active=("IsActiveMember", "mean"),
        card=("HasCrCard", "mean"),
        germany=("Geography", lambda s: (s == "Germany").mean()),
        spain=("Geography", lambda s: (s == "Spain").mean()),
        female=("Gender", lambda s: (s == "Female").mean()),
    )
    summary["share"] = summary.n / len(prof)
    summary.round(3).to_csv(OUT / "cluster_profiles.csv")

    p = PCA(2, random_state=cfg.RANDOM_SEED).fit(Z)
    P = p.transform(Z)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(sel.k, sel.inertia, "o-")
    ax[0].set(xlabel="k", ylabel="inertia", title="Elbow")
    ax2 = ax[0].twinx()
    ax2.plot(sel.k, sel.silhouette, "s--", color="tab:orange")
    ax2.set_ylabel("silhouette", color="tab:orange")
    sc = ax[1].scatter(P[:, 0], P[:, 1], c=labels, s=4, cmap="tab10")
    ax[1].set(
        title=f"k={k} clusters in PCA space ({p.explained_variance_ratio_.sum():.0%} of variance)",
        xlabel="PC1",
        ylabel="PC2",
    )
    ax[1].legend(*sc.legend_elements(), title="cluster", loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "kmeans.png", dpi=130)

    result = dict(
        chosen_k=k,
        silhouette_at_k=float(sel.loc[sel.k == k, "silhouette"].iloc[0]),
        seed_stability_ari_min=float(min(ari)),
        base_churn_rate=float(y.mean()),
    )
    json.dump(result, open(OUT / "summary.json", "w"), indent=2)
    pd.set_option("display.width", 220)
    print(sel.round(3).to_string(index=False))
    print("\n", result, "\n")
    print(summary.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
