"""Follow-up checks for segment_evaluation.py: what explains the cluster-feature gain and the weak segments?

Hypotheses tested (descriptive; nothing here selects a model or threshold):
 H1  the K=2 gain is just a 'Balance == 0' indicator (K-Means K=2 splits zero vs positive balance)
 H2  segment 3 is hard for LR because Age barely varies inside it and the IsActive effect is non-linear / interacts
 H3  segments are weak because the relationship is non-linear (a tree model does better inside them)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from segment_evaluation import Segmenter, relabel_by_age  # noqa: E402

from churn import config as cfg  # noqa: E402
from churn.data import load_dataset, split_xy, stratified_split  # noqa: E402
from churn.features import build_classifier, build_pipeline, build_preprocessor  # noqa: E402

OUT = ROOT / "reports" / "segments"


class AddFlags(BaseEstimator, TransformerMixin):
    """Raw-frame transformer: add Balance==0 flag (and optionally Age x IsActive)."""

    def __init__(self, zero_balance=True, age_x_active=False):
        self.zero_balance, self.age_x_active = zero_balance, age_x_active

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.zero_balance:
            X["BalanceIsZero"] = (X.Balance == 0).astype(int)
        if self.age_x_active:
            X["AgeXInactive"] = (X.Age - 40).clip(lower=0) * (1 - X.IsActiveMember)
        return X


def with_flags(**kw):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cats = [cfg.CATEGORIES[c] for c in cfg.CATEGORICAL_FEATURES]
    num = cfg.NUMERIC_FEATURES + [c for c, on in (("AgeXInactive", kw.get("age_x_active")),) if on]
    pre = ColumnTransformer(
        [
            ("onehot", OneHotEncoder(categories=cats, handle_unknown="error"), cfg.CATEGORICAL_FEATURES),
            ("scale", StandardScaler(), num),
            ("pass", "passthrough", cfg.BINARY_FEATURES + (["BalanceIsZero"] if kw.get("zero_balance") else [])),
        ]
    )
    return Pipeline([("flags", AddFlags(**kw)), ("preprocess", pre), ("classifier", build_classifier())])


def main() -> None:
    df = load_dataset()
    X, y = split_xy(df)
    Xtr, Xte, ytr, yte = stratified_split(X, y)
    lines = []

    # H1 / interaction, same folds as segment_evaluation (5-fold, seed 42), train rows only
    skf = StratifiedKFold(cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
    variants = {
        "baseline": build_pipeline(),
        "+ BalanceIsZero flag": with_flags(zero_balance=True),
        "+ Age x Inactive term": with_flags(zero_balance=False, age_x_active=True),
        "+ both": with_flags(zero_balance=True, age_x_active=True),
    }
    rows = []
    for name, est in variants.items():
        for f, (a, b) in enumerate(skf.split(Xtr, ytr)):
            p = clone(est).fit(Xtr.iloc[a], ytr.iloc[a]).predict_proba(Xtr.iloc[b])[:, 1]
            rows.append(
                dict(
                    variant=name,
                    fold=f,
                    roc_auc=roc_auc_score(ytr.iloc[b], p),
                    ap=average_precision_score(ytr.iloc[b], p),
                )
            )
    r = pd.DataFrame(rows)
    base = r[r.variant == "baseline"].set_index("fold")
    s = r.groupby("variant", sort=False).agg(roc_auc=("roc_auc", "mean"), ap=("ap", "mean"))
    s["dAP_vs_base"] = [(r[r.variant == v].set_index("fold").ap - base.ap).mean() for v in s.index]
    s["folds_better"] = [f"{((r[r.variant == v].set_index('fold').ap - base.ap) > 0).sum()}/5" for v in s.index]
    lines += [
        "H1/H2: hand-made features, 5-fold CV on TRAIN (same folds as the cluster test)",
        s.round(4).to_string(),
        "",
    ]

    # balance==0 vs K=2 cluster overlap
    seg2 = Segmenter(2).fit(Xtr)
    lab2 = seg2.predict(Xtr)
    lines += [
        "K=2 cluster vs Balance==0 (TRAIN rows)",
        pd.crosstab(lab2, Xtr.Balance.eq(0).to_numpy(), rownames=["cluster"], colnames=["Balance==0"]).to_string(),
        "",
    ]
    lines += [
        "Churn rate by Balance==0 (TRAIN)",
        ytr.groupby(Xtr.Balance.eq(0)).agg(["size", "mean"]).round(3).to_string(),
        "",
    ]

    # H2 / H3: within K=4 segments (test), spread of Age and LR vs tree model AUC
    seg4 = Segmenter(4).fit(Xtr)
    remap = relabel_by_age(seg4.predict(Xtr), Xtr)
    te_lab = np.vectorize(remap.get)(seg4.predict(Xte))
    lr = build_pipeline().fit(Xtr, ytr)
    gb = Pipeline(
        [("pre", build_preprocessor()), ("m", HistGradientBoostingClassifier(random_state=cfg.RANDOM_SEED))]
    ).fit(Xtr, ytr)
    p_lr, p_gb = lr.predict_proba(Xte)[:, 1], gb.predict_proba(Xte)[:, 1]
    rows = []
    for c in range(4):
        m = te_lab == c
        rows.append(
            dict(
                cluster=c, n=int(m.sum()), age_sd=Xte.Age[m].std(), age_churn_corr=np.corrcoef(Xte.Age[m], yte[m])[0, 1],
                lr_auc=roc_auc_score(yte[m], p_lr[m]), gb_auc=roc_auc_score(yte[m], p_gb[m]),
                lr_ap=average_precision_score(yte[m], p_lr[m]), gb_ap=average_precision_score(yte[m], p_gb[m]),
            )
        )  # fmt: skip
    lines += [
        "H2/H3: per-segment (TEST) Age spread and Logistic Regression vs HistGradientBoosting (descriptive only)",
        pd.DataFrame(rows).set_index("cluster").round(3).to_string(),
        "",
    ]
    overall = dict(lr_auc=roc_auc_score(yte, p_lr), gb_auc=roc_auc_score(yte, p_gb))
    lines.append(f"overall TEST ROC-AUC: {overall}")
    txt = "\n".join(lines)
    (OUT / "followup.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
