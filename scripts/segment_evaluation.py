"""Segment-wise evaluation of the churn Logistic Regression (descriptive; selects nothing).

    python scripts/segment_evaluation.py

Protocol
- Same stratified 80/20 split (seed 42) as the model; the SAME 2000 test customers for every model.
- Clustering preprocessing (encoder + scaler) and K-Means are fitted on the 8000 TRAIN rows only;
  test customers are assigned with transform + predict. Exited is never used for clustering.
- Thresholds 0.5 and 0.25 are both reported for description. Nothing is tuned on test data.
- "Original" = the original project's modelling choice (unscaled Logistic Regression, default threshold 0.5)
  refit on this stratified split. The original project's own split was not stratified, so its numbers differ.
- Cluster-as-feature test: K-Means is refit INSIDE every CV fold (training part only); same folds for all variants.
Outputs: reports/segments/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churn import config as cfg  # noqa: E402
from churn.data import load_dataset, split_xy, stratified_split  # noqa: E402
from churn.features import build_pipeline, build_preprocessor  # noqa: E402

OUT = ROOT / "reports" / "segments"
THRESHOLDS = (0.5, 0.25)
SEED = cfg.RANDOM_SEED
N_BOOT = 1000


# ----------------------------------------------------------------------------- metrics
def safe_metrics(y, p, thr: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = len(y)
    div = lambda a, b: float(a / b) if b else np.nan  # noqa: E731
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) and (prec + rec) else np.nan
    both = len(np.unique(y)) == 2
    return dict(
        n=n, actual_churn=int(y.sum()), actual_rate=y.mean(), pred_churn=int(pred.sum()), pred_rate=pred.mean(),
        accuracy=div(tp + tn, n), precision=prec, recall=rec, f1=f1,
        roc_auc=roc_auc_score(y, p) if both else np.nan,
        avg_precision=average_precision_score(y, p) if both else np.nan,
        TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
    )  # fmt: skip


def boot_ci(y, p, fn, n_boot=N_BOOT, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(fn(y[i], p[i]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


# ----------------------------------------------------------------------------- clustering
class Segmenter:
    """Encoder+scaler (project preprocessor) + K-Means, fitted on training rows only."""

    def __init__(self, k: int):
        self.k = k
        self.pre = build_preprocessor()
        self.km = KMeans(n_clusters=k, n_init=10, random_state=SEED)

    def fit(self, X):
        self.km.fit(self.pre.fit_transform(X))
        return self

    def predict(self, X):
        return self.km.predict(self.pre.transform(X))


def relabel_by_age(train_labels, X_train):
    """Cluster ids are arbitrary; rename so id 0..k-1 are ordered by mean training Age (stable, readable)."""
    order = X_train.assign(c=train_labels).groupby("c").Age.mean().sort_values().index
    return {old: new for new, old in enumerate(order)}


class ClusterAdder(BaseEstimator, TransformerMixin):
    """Append one-hot K-Means membership (K-Means fitted on the training part of each fold)."""

    def __init__(self, k=4):
        self.k = k

    def fit(self, Z, y=None):
        self.km_ = KMeans(n_clusters=self.k, n_init=10, random_state=SEED).fit(Z)
        return self

    def transform(self, Z):
        return np.hstack([Z, np.eye(self.k)[self.km_.predict(Z)]])


def cv_variants():
    base = build_pipeline()
    out = {"baseline (no cluster feature)": base}
    for k in (2, 4):
        out[f"+ cluster membership, K={k}"] = Pipeline(
            [("preprocess", build_preprocessor()), ("cluster", ClusterAdder(k)), ("classifier", clone(base.named_steps["classifier"]))]
        )  # fmt: skip
    return out


def fmt(df: pd.DataFrame, nd=3) -> str:
    return "```\n" + df.round(nd).to_string() + "\n```"  # plain text, no extra dependency


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    X, y = split_xy(df)
    Xtr, Xte, ytr, yte = stratified_split(X, y)
    report: dict = {"n_train": len(Xtr), "n_test": len(Xte), "test_churn_rate": float(yte.mean())}
    md: list[str] = []

    # --- models (all scored on the same Xte) -----------------------------------
    scaled = build_pipeline().fit(Xtr, ytr)
    unscaled = build_pipeline(scale=False).fit(Xtr, ytr)
    models = {"original-style (unscaled LR)": unscaled, "current pipeline (scaled LR)": scaled}
    proba = {name: m.predict_proba(Xte)[:, 1] for name, m in models.items()}
    ps = proba["current pipeline (scaled LR)"]

    # --- overall comparison ----------------------------------------------------
    rows = []
    for name, p in proba.items():
        for thr in THRESHOLDS:
            m = safe_metrics(yte, p, thr)
            rows.append({"model": name, "threshold": thr, **m})
    overall = pd.DataFrame(rows).set_index(["model", "threshold"])
    overall.to_csv(OUT / "overall_model_comparison.csv")
    md += ["## 1. Overall, same 2000 test customers\n", fmt(overall.drop(columns=["n"])), "\n"]

    # --- clusters --------------------------------------------------------------
    profile_cols = {"age": "Age", "balance": "Balance", "tenure": "Tenure", "active_rate": "IsActiveMember"}
    seg_tables, assign = {}, {}
    for k in (4, 2):
        seg = Segmenter(k).fit(Xtr)
        tr_lab, te_lab = seg.predict(Xtr), seg.predict(Xte)
        remap = relabel_by_age(tr_lab, Xtr)
        tr_lab, te_lab = np.vectorize(remap.get)(tr_lab), np.vectorize(remap.get)(te_lab)
        assign[k] = te_lab
        train_prof = Xtr.assign(c=tr_lab, y=ytr.to_numpy()).groupby("c").agg(
            n_train=("Age", "size"), train_churn=("y", "mean"), age=("Age", "mean"), balance=("Balance", "mean"),
            tenure=("Tenure", "mean"), active=("IsActiveMember", "mean"), products=("NumOfProducts", "mean"),
            germany=("Geography", lambda s: (s == "Germany").mean()),
        )  # fmt: skip
        report[f"k{k}_train_profile"] = train_prof.round(4).to_dict("index")
        md += [
            f"## 2.{'a' if k == 4 else 'b'} K={k}: cluster profile (TRAIN rows, where K-Means was fitted)\n",
            fmt(train_prof),
            "\n",
        ]

        for name, p in proba.items():
            for thr in THRESHOLDS:
                recs = []
                for c in range(k):
                    m = te_lab == c
                    xs = Xte[m]
                    r = {"cluster": c, **safe_metrics(yte[m], p[m], thr)}
                    for out_name, col in profile_cols.items():
                        r[f"avg_{out_name}"] = xs[col].mean()
                    lo, hi = boot_ci(yte[m], p[m], roc_auc_score)
                    r["roc_auc_ci95"] = f"{lo:.2f}-{hi:.2f}"
                    lo, hi = boot_ci(yte[m], p[m], average_precision_score)
                    r["ap_ci95"] = f"{lo:.2f}-{hi:.2f}"
                    recs.append(r)
                t = pd.DataFrame(recs).set_index("cluster")
                seg_tables[(k, name, thr)] = t
                t.to_csv(
                    OUT
                    / f"segments_k{k}_{'scaled' if 'scaled LR' in name and 'un' not in name else 'unscaled'}_thr{thr}.csv"
                )

    # print main tables for the current model
    cols = ["n", "avg_age", "avg_balance", "avg_tenure", "avg_active_rate", "actual_churn", "actual_rate", "pred_churn",
            "pred_rate", "accuracy", "precision", "recall", "f1", "roc_auc", "roc_auc_ci95", "avg_precision", "ap_ci95",
            "TP", "TN", "FP", "FN"]  # fmt: skip
    for k in (4, 2):
        for thr in THRESHOLDS:
            t = seg_tables[(k, "current pipeline (scaled LR)", thr)]
            md += [f"## 3. K={k}, current pipeline (scaled LR), threshold {thr}, TEST customers\n", fmt(t[cols]), "\n"]
    for k in (4, 2):
        for thr in THRESHOLDS:
            a = seg_tables[(k, "original-style (unscaled LR)", thr)]
            b = seg_tables[(k, "current pipeline (scaled LR)", thr)]
            cmp = pd.DataFrame(
                {
                    "n": b.n,
                    "orig_recall": a.recall, "curr_recall": b.recall,
                    "orig_precision": a.precision, "curr_precision": b.precision,
                    "orig_f1": a.f1, "curr_f1": b.f1,
                    "orig_roc_auc": a.roc_auc, "curr_roc_auc": b.roc_auc,
                    "orig_AP": a.avg_precision, "curr_AP": b.avg_precision,
                }
            )  # fmt: skip
            md += [f"## 4. K={k}, original-style vs current model, threshold {thr}\n", fmt(cmp), "\n"]

    # --- active vs inactive within cluster (K=4 and K=2) ------------------------
    act_rows = []
    for k in (4, 2):
        for c in range(k):
            for a in (1, 0):
                m = (assign[k] == c) & (Xte.IsActiveMember.to_numpy() == a)
                r = {"K": k, "cluster": c, "active": a}
                for thr in THRESHOLDS:
                    mm = safe_metrics(yte[m], ps[m], thr)
                    r.update(n=mm["n"], actual_churn=mm["actual_churn"], actual_rate=mm["actual_rate"])
                    r[f"pred_rate@{thr}"] = mm["pred_rate"]
                    r[f"recall@{thr}"] = mm["recall"]
                    r[f"precision@{thr}"] = mm["precision"]
                act_rows.append(r)
    act = pd.DataFrame(act_rows).set_index(["K", "cluster", "active"])
    act.to_csv(OUT / "active_vs_inactive_by_cluster.csv")
    md += ["## 5. Active (1) vs inactive (0) members inside each cluster (TEST; current model)\n", fmt(act), "\n"]
    # TRAIN-set churn rate by cluster x activity (larger n, descriptive truth about the data)
    seg4 = Segmenter(4).fit(Xtr)
    lab4 = np.vectorize(relabel_by_age(seg4.predict(Xtr), Xtr).get)(seg4.predict(Xtr))
    tr_act = Xtr.assign(c=lab4, y=ytr.to_numpy()).groupby(["c", "IsActiveMember"]).y.agg(n="size", churn_rate="mean")
    tr_act.to_csv(OUT / "train_churn_by_cluster_and_activity_k4.csv")
    md += ["## 5b. Same, TRAIN rows, K=4 (more customers per cell)\n", fmt(tr_act), "\n"]

    # --- cluster as a feature: cross-validation on train rows ------------------
    skf = StratifiedKFold(cfg.CV_FOLDS, shuffle=True, random_state=SEED)
    variants = cv_variants()
    fold_rows = []
    for name, est in variants.items():
        for f, (a, b) in enumerate(skf.split(Xtr, ytr)):
            e = clone(est).fit(Xtr.iloc[a], ytr.iloc[a])
            p = e.predict_proba(Xtr.iloc[b])[:, 1]
            fold_rows.append(
                dict(
                    variant=name,
                    fold=f,
                    roc_auc=roc_auc_score(ytr.iloc[b], p),
                    ap=average_precision_score(ytr.iloc[b], p),
                )
            )
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "cv_cluster_feature_folds.csv", index=False)
    summ = folds.groupby("variant").agg(
        roc_auc=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"), ap=("ap", "mean"), ap_sd=("ap", "std")
    )
    base = folds[folds.variant.str.startswith("baseline")].set_index("fold")
    diffs = []
    for name in variants:
        if name.startswith("baseline"):
            continue
        v = folds[folds.variant == name].set_index("fold")
        d_ap, d_auc = (v.ap - base.ap), (v.roc_auc - base.roc_auc)
        diffs.append({
            "variant": name, "mean_dAP": d_ap.mean(), "dAP_per_fold": ", ".join(f"{x:+.4f}" for x in d_ap),
            "mean_dROC_AUC": d_auc.mean(), "folds_improved_AP": f"{(d_ap > 0).sum()}/5",
            "paired_t_p_AP": stats.ttest_rel(v.ap, base.ap).pvalue,
        })  # fmt: skip
    diffs = pd.DataFrame(diffs).set_index("variant")
    summ.to_csv(OUT / "cv_cluster_feature_summary.csv")
    diffs.to_csv(OUT / "cv_cluster_feature_paired_differences.csv")
    md += ["## 6. Does adding cluster membership help? 5-fold stratified CV on the 8000 TRAIN rows (K-Means refit inside every fold)\n",
           fmt(summ, 4), "\n", fmt(diffs, 4), "\n"]  # fmt: skip
    # descriptive test-set check of the same variants (not used for any decision)
    trows = []
    for name, est in variants.items():
        e = clone(est).fit(Xtr, ytr)
        p = e.predict_proba(Xte)[:, 1]
        trows.append(dict(variant=name, test_roc_auc=roc_auc_score(yte, p), test_ap=average_precision_score(yte, p)))
    md += [
        "Descriptive test-split check of the same variants (not used to decide anything):\n",
        fmt(pd.DataFrame(trows).set_index("variant"), 4),
        "\n",
    ]

    (OUT / "segment_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    json.dump(report, open(OUT / "summary.json", "w"), indent=2, default=float)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)  # noqa: E702
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
