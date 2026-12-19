"""Model comparison experiment: Logistic Regression variants vs Decision Tree, Random Forest, XGBoost, CatBoost.

    python scripts/model_comparison.py              # full run (resumes from reports/model_comparison/cache)
    python scripts/model_comparison.py --fresh      # ignore the cache
    python scripts/model_comparison.py --only xgboost   # only configurations whose name contains the text

This is an EXPERIMENT. It does not register, promote, export or deploy anything, does not touch the champion
alias, models/champion or the production threshold, and logs only to its own MLflow experiment.

Protocol
--------
* Data: the ten model inputs only. Complain, Satisfaction Score, Card Type, Point Earned and identifiers are
  excluded (churn.config.FEATURES / split_xy). The same stratified 80/20 split (seed 42) as the production model.
* Cross-validation: the same 5 stratified folds (shuffle, seed 42) for every model, on the 8000 training rows.
* Tuning: small grids, scored by average precision, inside every outer training fold with 3 inner folds (nested CV).
  Preprocessing and the (deterministic, row-wise) feature engineering are inside each sklearn Pipeline, so they are
  fitted on training folds only. The class-imbalance weight of XGBoost is computed from each training fold.
* Primary selection metric: mean fold-validation average precision. Secondary: ROC-AUC.
* Threshold of every configuration: maximum F1 on its own out-of-fold predictions (never test data).
* Test split: ALREADY EXAMINED in earlier notebook work and segment analysis. Its results are labelled
  "retrospective evaluation", not independent final validation.
* Segments: the same K=4 K-Means segments as scripts/segment_evaluation.py (fitted on training rows only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostClassifier, Pool  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from segment_evaluation import Segmenter, relabel_by_age  # noqa: E402

from churn import config as cfg  # noqa: E402
from churn.data import load_dataset, split_xy, stratified_split  # noqa: E402
from churn.evaluation import compute_metrics, select_threshold  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "model_comparison"
CACHE = OUT / "cache"
SEED = cfg.RANDOM_SEED
EXPERIMENT = "Bank-Customer-Churn-Model-Comparison"
N_BOOT = 500
BASELINE = "lr_scaled | unweighted"
CATS = [cfg.CATEGORIES[c] for c in cfg.CATEGORICAL_FEATURES]
RETRO = "RETROSPECTIVE (test split already examined; not independent validation)"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ estimators
class AddInteraction(BaseEstimator, TransformerMixin):
    """Deterministic, row-wise feature: AgeXInactive = max(Age - 40, 0) * (1 - IsActiveMember).

    Nothing is learned from data here (so there is nothing to leak across folds). NOTE: the form of this term was
    suggested by looking at the TRAINING rows in the segment analysis (inactive older customers churn ~83%); the
    cut-off 40 is a hand-picked value, not tuned.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["AgeXInactive"] = (X["Age"] - 40).clip(lower=0) * (1 - X["IsActiveMember"])
        return X


class XGBWrapper(ClassifierMixin, BaseEstimator):
    """XGBClassifier whose positive-class weight is computed from the training fold it is fitted on."""

    def __init__(self, max_depth=3, learning_rate=0.1, n_estimators=200, min_child_weight=5, weighted=False):
        self.max_depth, self.learning_rate, self.n_estimators = max_depth, learning_rate, n_estimators
        self.min_child_weight, self.weighted = min_child_weight, weighted

    def fit(self, X, y):
        y = np.asarray(y)
        spw = float((y == 0).sum() / max((y == 1).sum(), 1)) if self.weighted else 1.0
        self.model_ = XGBClassifier(
            max_depth=self.max_depth, learning_rate=self.learning_rate, n_estimators=self.n_estimators,
            min_child_weight=self.min_child_weight, scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", n_jobs=1, random_state=SEED, eval_metric="logloss",
        )  # fmt: skip
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class CatBoostWrapper(ClassifierMixin, BaseEstimator):
    """CatBoost on the raw frame; Geography and Gender are handled natively as categorical features."""

    def __init__(self, depth=4, learning_rate=0.05, iterations=300, weighted=False):
        self.depth, self.learning_rate, self.iterations, self.weighted = depth, learning_rate, iterations, weighted

    def fit(self, X, y):
        self.model_ = CatBoostClassifier(
            depth=self.depth, learning_rate=self.learning_rate, iterations=self.iterations,
            auto_class_weights="Balanced" if self.weighted else None, random_seed=SEED, thread_count=1, verbose=0,
            allow_writing_files=False,
        )  # fmt: skip
        self.model_.fit(Pool(X, np.asarray(y), cat_features=cfg.CATEGORICAL_FEATURES))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(Pool(X, cat_features=cfg.CATEGORICAL_FEATURES))


def onehot():
    return OneHotEncoder(categories=CATS, handle_unknown="error", sparse_output=False)


def lr_pre(products_categorical: bool, interaction: bool):
    num = [c for c in cfg.NUMERIC_FEATURES if not (products_categorical and c == "NumOfProducts")]
    if interaction:
        num = num + ["AgeXInactive"]
    steps = [
        ("cat", onehot(), cfg.CATEGORICAL_FEATURES),
        ("num", StandardScaler(), num),
        ("bin", "passthrough", cfg.BINARY_FEATURES),
    ]
    if products_categorical:
        steps.insert(
            1,
            (
                "prod",
                OneHotEncoder(categories=[[1, 2, 3, 4]], handle_unknown="ignore", sparse_output=False),
                ["NumOfProducts"],
            ),
        )
    return ColumnTransformer(steps)


def tree_pre():
    """Trees: one-hot for the two categoricals, everything else untouched (NO scaling)."""
    return ColumnTransformer(
        [
            ("cat", onehot(), cfg.CATEGORICAL_FEATURES),
            ("rest", "passthrough", cfg.NUMERIC_FEATURES + cfg.BINARY_FEATURES),
        ]
    )


def make_specs() -> list[dict]:
    specs = []
    for weighted in (False, True):
        w = "weighted" if weighted else "unweighted"
        cw = "balanced" if weighted else None
        lr_grid = {"clf__C": [0.1, 1.0, 10.0]}

        def lr(c=cw):
            return LogisticRegression(class_weight=c, max_iter=2000, random_state=SEED)

        specs += [
            dict(family="lr_scaled", name=f"lr_scaled | {w}", grid=lr_grid, scaled=True,
                 build=lambda lr=lr: Pipeline([("pre", lr_pre(False, False)), ("clf", lr())])),
            dict(family="lr_products_cat", name=f"lr_products_cat | {w}", grid=lr_grid, scaled=True,
                 build=lambda lr=lr: Pipeline([("pre", lr_pre(True, False)), ("clf", lr())])),
            dict(family="lr_products_cat_interaction", name=f"lr_products_cat_interaction | {w}", grid=lr_grid, scaled=True,
                 build=lambda lr=lr: Pipeline([("fe", AddInteraction()), ("pre", lr_pre(True, True)), ("clf", lr())])),
            dict(family="decision_tree", name=f"decision_tree | {w}",
                 grid={"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [20, 50]}, scaled=False,
                 build=lambda cw=cw: Pipeline([("pre", tree_pre()), ("clf", DecisionTreeClassifier(class_weight=cw, random_state=SEED))])),
            dict(family="random_forest", name=f"random_forest | {w}",
                 grid={"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [5, 20]}, scaled=False,
                 build=lambda cw=cw: Pipeline([("pre", tree_pre()), ("clf", RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=1, random_state=SEED))])),
            dict(family="xgboost", name=f"xgboost | {w}",
                 grid={"clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1]}, scaled=False,
                 build=lambda weighted=weighted: Pipeline([("pre", tree_pre()), ("clf", XGBWrapper(weighted=weighted))])),
            dict(family="catboost", name=f"catboost | {w}",
                 grid={"clf__depth": [4, 6], "clf__learning_rate": [0.03, 0.1]}, scaled=False,
                 build=lambda weighted=weighted: Pipeline([("clf", CatBoostWrapper(weighted=weighted))])),
        ]  # fmt: skip
    return specs


# ============================================================================ evaluation helpers
def full_metrics(y, p, thr: float) -> dict:
    m = compute_metrics(y, p, thr)
    m["brier"] = float(brier_score_loss(y, p))
    return m


def tuned(spec: dict) -> GridSearchCV:
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    return GridSearchCV(spec["build"](), spec["grid"], scoring="average_precision", cv=inner, n_jobs=8, refit=True)


def run_config(spec: dict, Xtr: pd.DataFrame, ytr: pd.Series, Xte: pd.DataFrame, outer: list) -> dict:
    """Nested CV (tuning inside each outer training fold) + final tuned fit on all training rows."""
    t0 = time.time()
    oof = np.zeros(len(ytr))
    folds = []
    for f, (a, b) in enumerate(outer):
        gs = tuned(spec).fit(Xtr.iloc[a], ytr.iloc[a])
        pv = gs.predict_proba(Xtr.iloc[b])[:, 1]
        pt = gs.predict_proba(Xtr.iloc[a])[:, 1]  # in-sample (training part of this fold)
        oof[b] = pv
        folds.append(dict(
            fold=f, val_ap=average_precision_score(ytr.iloc[b], pv), val_roc=roc_auc_score(ytr.iloc[b], pv),
            train_ap=average_precision_score(ytr.iloc[a], pt), train_roc=roc_auc_score(ytr.iloc[a], pt),
            best_params={k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
        ))  # fmt: skip
    gs = tuned(spec).fit(Xtr, ytr)
    res = dict(
        name=spec["name"], family=spec["family"], oof=oof, folds=folds,
        final_params={k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
        test_proba=gs.predict_proba(Xte)[:, 1], train_proba=gs.predict_proba(Xtr)[:, 1],
        seconds=time.time() - t0,
    )  # fmt: skip
    return res, gs.best_estimator_


def load_or_run(spec, Xtr, ytr, Xte, outer, fresh):
    tag = spec["name"].replace(" | ", "__").replace(" ", "_")
    rp, mp = CACHE / f"{tag}.joblib", CACHE / f"{tag}.model.joblib"
    if rp.exists() and mp.exists() and not fresh:
        log(f"cached  {spec['name']}")
        return joblib.load(rp), joblib.load(mp)
    log(f"running {spec['name']} ...")
    res, model = run_config(spec, Xtr, ytr, Xte, outer)
    joblib.dump(res, rp)
    joblib.dump(model, mp)
    log(f"  done in {res['seconds']:.0f}s  CV AP {np.mean([f['val_ap'] for f in res['folds']]):.4f}")
    return res, model


def paired_boot_ap(y, p_a, p_b, n=N_BOOT, seed=SEED):
    """AP(model a) - AP(model b) on the same resampled customers: (diff, lo, hi)."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(average_precision_score(y[i], p_a[i]) - average_precision_score(y[i], p_b[i]))
    point = average_precision_score(y, p_a) - average_precision_score(y, p_b)
    return point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def seg_metrics(y, p, thr):
    y, p = np.asarray(y), np.asarray(p)
    m = full_metrics(y, p, thr)
    return dict(n=len(y), churn_rate=y.mean(), ap=m["average_precision"], roc_auc=m["roc_auc"], precision=m["precision"], recall=m["recall"], f1=m["f1"], brier=m["brier"])  # fmt: skip


# ============================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--skip-importance", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT / "plots").mkdir(exist_ok=True)

    df = load_dataset()
    X, y = split_xy(df)  # ten inputs only: no Complain, no identifiers, no other leaky columns
    assert "Complain" not in X.columns and list(X.columns) == list(cfg.FEATURES)
    Xtr, Xte, ytr, yte = stratified_split(X, y)
    outer = list(StratifiedKFold(cfg.CV_FOLDS, shuffle=True, random_state=SEED).split(Xtr, ytr))
    log(
        f"train {len(Xtr)} (churn {ytr.mean():.4f}), test {len(Xte)} (churn {yte.mean():.4f}); features: {list(X.columns)}"
    )

    # ---- K=4 segments, fitted on training rows only (same procedure as segment_evaluation.py)
    seg = Segmenter(4).fit(Xtr)
    remap = relabel_by_age(seg.predict(Xtr), Xtr)
    lab_tr = np.vectorize(remap.get)(seg.predict(Xtr))
    lab_te = np.vectorize(remap.get)(seg.predict(Xte))
    log(f"test segment sizes {np.bincount(lab_te).tolist()} (segment_evaluation.py had [714, 650, 398, 238])")

    specs = [s for s in make_specs() if a.only is None or a.only in s["name"]]
    results, models = {}, {}
    for s in specs:
        results[s["name"]], models[s["name"]] = load_or_run(s, Xtr, ytr, Xte, outer, a.fresh)

    # ---- tables ---------------------------------------------------------------------------------------
    rows, fold_rows, seg_rows, thr_of = [], [], [], {}
    for name, r in results.items():
        thr, _ = select_threshold(ytr, r["oof"], "f1")
        thr_of[name] = thr
        fd = pd.DataFrame(r["folds"])
        om, tm = full_metrics(ytr, r["oof"], thr), full_metrics(yte, r["test_proba"], thr)
        trm = full_metrics(ytr, r["train_proba"], thr)
        row = dict(
            model=name, family=r["family"], weighted="| weighted" in name,
            cv_ap_mean=fd.val_ap.mean(), cv_ap_sd=fd.val_ap.std(), cv_roc_mean=fd.val_roc.mean(), cv_roc_sd=fd.val_roc.std(),
            train_ap_mean=fd.train_ap.mean(), train_roc_mean=fd.train_roc.mean(),
            ap_gap_train_minus_val=fd.train_ap.mean() - fd.val_ap.mean(), roc_gap_train_minus_val=fd.train_roc.mean() - fd.val_roc.mean(),
            oof_threshold=thr, final_params=json.dumps(r["final_params"]), fit_seconds=r["seconds"],
        )  # fmt: skip
        for k in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
            "brier",
            "tn",
            "fp",
            "fn",
            "tp",
        ):
            row[f"oof_{k}"] = om[k]
            row[f"test_retro_{k}"] = tm[k]
        row["final_insample_ap"] = trm["average_precision"]
        row["final_insample_roc"] = trm["roc_auc"]
        row["test_retro_ap_minus_cv_ap"] = tm["average_precision"] - fd.val_ap.mean()
        rows.append(row)
        for _, f in fd.iterrows():
            fold_rows.append(
                dict(
                    model=name,
                    **{k: f[k] for k in ("fold", "val_ap", "val_roc", "train_ap", "train_roc")},
                    best_params=json.dumps(f["best_params"]),
                )
            )
        for c in range(4):
            mt, me = lab_tr == c, lab_te == c
            seg_rows.append(
                dict(
                    model=name, cluster=c, source="OOF (8000 training rows)", **seg_metrics(ytr[mt], r["oof"][mt], thr)
                )
            )
            seg_rows.append(
                dict(
                    model=name,
                    cluster=c,
                    source="TEST (retrospective)",
                    **seg_metrics(yte[me], r["test_proba"][me], thr),
                )
            )
    summary = pd.DataFrame(rows).set_index("model").sort_values("cv_ap_mean", ascending=False)
    summary.to_csv(OUT / "model_summary.csv")
    pd.DataFrame(fold_rows).to_csv(OUT / "fold_results.csv", index=False)
    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv(OUT / "segment_results.csv", index=False)

    # paired bootstrap vs the baseline, per cluster
    diff_rows = []
    if BASELINE in results:
        for name, r in results.items():
            if name == BASELINE:
                continue
            for src, yy, pp, pb, lab in (
                ("OOF (8000 training rows)", ytr.to_numpy(), r["oof"], results[BASELINE]["oof"], lab_tr),
                ("TEST (retrospective)", yte.to_numpy(), r["test_proba"], results[BASELINE]["test_proba"], lab_te),
            ):
                for c in range(-1, 4):
                    m = np.ones(len(yy), bool) if c == -1 else lab == c
                    d, lo, hi = paired_boot_ap(yy[m], pp[m], pb[m])
                    diff_rows.append(dict(model=name, cluster="all" if c == -1 else c, source=src, n=int(m.sum()), ap_diff_vs_baseline=d, ci_lo=lo, ci_hi=hi, ci_excludes_zero=bool(lo > 0 or hi < 0)))  # fmt: skip
    diffs = pd.DataFrame(diff_rows)
    diffs.to_csv(OUT / "segment_ap_difference_vs_baseline.csv", index=False)

    # ---- feature importance (best variant per family by CV AP) ------------------------------------------
    best_per_family = (
        summary.reset_index().sort_values("cv_ap_mean", ascending=False).drop_duplicates("family").model.tolist()
    )
    perm_rows, shap_rows = [], []
    if not a.skip_importance:
        for name in best_per_family:
            log(f"permutation importance: {name}")
            pi = permutation_importance(
                models[name], Xte, yte, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=1
            )
            for i, f in enumerate(Xte.columns):
                perm_rows.append(
                    dict(model=name, feature=f, ap_drop_mean=pi.importances_mean[i], ap_drop_sd=pi.importances_std[i])
                )
        pd.DataFrame(perm_rows).to_csv(OUT / "permutation_importance_test_retrospective.csv", index=False)
        shap_rows = shap_importance(best_per_family, models, Xte)
        if shap_rows:
            pd.DataFrame(shap_rows).to_csv(OUT / "shap_mean_abs_test_retrospective.csv", index=False)

    # ---- plots ----------------------------------------------------------------------------------------
    make_plots(summary, results, thr_of, ytr, yte, best_per_family, seg_df, diffs, pd.DataFrame(perm_rows))

    # ---- MLflow (own experiment; nothing registered) ----------------------------------------------------
    if not a.no_mlflow:
        log_to_mlflow(summary, results, fold_rows, seg_df, diffs, thr_of, ytr)

    write_report(summary, seg_df, diffs, best_per_family, thr_of)
    log("finished")
    return 0


# ============================================================================ SHAP
def shap_importance(names, models, Xte):
    import shap

    sample = Xte.sample(n=min(1000, len(Xte)), random_state=SEED)
    rows = []
    for name in names:
        fam = name.split(" | ")[0]
        if fam.startswith("lr_"):
            continue  # linear models: the coefficients are the explanation
        log(f"SHAP: {name}")
        try:
            m = models[name]
            if fam == "catboost":
                clf = m.named_steps["clf"].model_
                sv = clf.get_feature_importance(Pool(sample, cat_features=cfg.CATEGORICAL_FEATURES), type="ShapValues")[
                    :, :-1
                ]
                feats = list(sample.columns)
                data = sample
            else:
                pre = m.named_steps["pre"]
                Z = pre.transform(sample)
                feats = list(pre.get_feature_names_out())
                clf = m.named_steps["clf"]
                core = clf.model_ if fam == "xgboost" else clf
                sv = shap.TreeExplainer(core).shap_values(Z)
                sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
                data = pd.DataFrame(Z, columns=feats)
            for i, f in enumerate(feats):
                rows.append(dict(model=name, feature=f, mean_abs_shap=float(np.abs(sv[:, i]).mean())))
            if fam == "xgboost":
                import shap as _s

                plt.figure()
                _s.summary_plot(sv, data, show=False, max_display=13)
                plt.tight_layout()
                plt.savefig(OUT / "plots" / "shap_beeswarm_xgboost.png", dpi=120)
                plt.close()
        except Exception as exc:  # SHAP is supplementary; never fail the experiment because of it
            log(f"  SHAP skipped for {name}: {exc!r}")
    return rows


# ============================================================================ plots
FAMILY_COLORS = {
    "lr_scaled": "#1f77b4", "lr_products_cat": "#17becf", "lr_products_cat_interaction": "#2ca02c",
    "decision_tree": "#8c564b", "random_forest": "#ff7f0e", "xgboost": "#d62728", "catboost": "#9467bd",
}  # fmt: skip


def make_plots(summary, results, thr_of, ytr, yte, best_names, seg_df, diffs, perm):
    P = OUT / "plots"
    best = {n.split(" | ")[0]: n for n in best_names}
    for src, yy, key in (
        ("OOF predictions (training rows)", ytr, "oof"),
        ("TEST predictions (retrospective)", yte, "test_proba"),
    ):
        tag = "oof" if key == "oof" else "test_retro"
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        for fam, name in best.items():
            p = results[name][key]
            c = FAMILY_COLORS[fam]
            fpr, tpr, _ = roc_curve(yy, p)
            ax[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {roc_auc_score(yy, p):.3f})")
            pr, rc, _ = precision_recall_curve(yy, p)
            ax[1].plot(rc, pr, color=c, label=f"AP {average_precision_score(yy, p):.3f}  {fam}")
            fy, fx = calibration_curve(yy, p, n_bins=10, strategy="quantile")
            ax[2].plot(fx, fy, "o-", color=c, ms=3, label=f"Brier {brier_score_loss(yy, p):.3f}  {fam}")
        ax[0].plot([0, 1], [0, 1], "k:", lw=1)
        ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
        ax[1].axhline(yy.mean(), color="k", ls=":", lw=1)
        ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (dotted = churn rate)")
        ax[2].plot([0, 1], [0, 1], "k:", lw=1)
        ax[2].set(
            xlabel="mean predicted probability", ylabel="observed churn rate", title="Calibration (10 quantile bins)"
        )
        for x in ax:
            x.legend(fontsize=6.5)
        fig.suptitle(f"Best variant per family, {src}")
        fig.tight_layout()
        fig.savefig(P / f"curves_{tag}.png", dpi=130)
        plt.close(fig)

    s = summary.sort_values("cv_ap_mean")
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    cols = [FAMILY_COLORS[f] for f in s.family]
    hatch = ["//" if w else "" for w in s.weighted]
    ax[0].barh(s.index, s.cv_ap_mean, xerr=s.cv_ap_sd, color=cols, hatch=None)
    for b, h in zip(ax[0].patches, hatch, strict=False):
        b.set_hatch(h)
    ax[0].set(
        title="Cross-validated average precision (mean +/- fold sd); hatched = class-weighted",
        xlabel="average precision",
    )
    ax[1].barh(s.index, s.cv_roc_mean, xerr=s.cv_roc_sd, color=cols)
    for b, h in zip(ax[1].patches, hatch, strict=False):
        b.set_hatch(h)
    ax[1].set(title="Cross-validated ROC-AUC", xlabel="ROC-AUC")
    fig.tight_layout()
    fig.savefig(P / "model_comparison_cv.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(s.cv_ap_mean, s.test_retro_average_precision, c=cols, s=60)
    for n, r in s.iterrows():
        ax.annotate(n.replace(" | ", " "), (r.cv_ap_mean, r.test_retro_average_precision), fontsize=6)
    lim = [
        min(s.cv_ap_mean.min(), s.test_retro_average_precision.min()) - 0.02,
        max(s.cv_ap_mean.max(), s.test_retro_average_precision.max()) + 0.02,
    ]
    ax.plot(lim, lim, "k:")
    ax.set(
        xlabel="CV average precision (selection metric)",
        ylabel="test average precision (retrospective)",
        title="CV vs retrospective test",
    )
    fig.tight_layout()
    fig.savefig(P / "cv_vs_test_ap.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_ = np.arange(len(s))
    ax.barh(y_ + 0.2, s.train_ap_mean, 0.4, label="training part of fold (in-sample)", color="#bbbbbb")
    ax.barh(y_ - 0.2, s.cv_ap_mean, 0.4, label="validation fold", color="#1f77b4")
    ax.set_yticks(y_, s.index, fontsize=7)
    ax.set(
        xlabel="average precision",
        title="Overfitting check: training vs validation average precision (mean of 5 outer folds)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(P / "overfitting_train_vs_validation.png", dpi=130)
    plt.close(fig)

    for src in ("OOF (8000 training rows)", "TEST (retrospective)"):
        d = seg_df[seg_df.source == src].pivot(index="model", columns="cluster", values="ap").loc[summary.index]
        fig, ax = plt.subplots(figsize=(7, 8))
        im = ax.imshow(d.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(4), [f"cluster {c}" for c in d.columns])
        ax.set_yticks(range(len(d)), d.index, fontsize=7)
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax.text(j, i, f"{d.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
        ax.set_title(f"Average precision per K=4 segment\n{src}")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(P / f"segment_ap_heatmap_{'oof' if src.startswith('OOF') else 'test_retro'}.png", dpi=130)
        plt.close(fig)

    if len(perm):
        fams = perm.model.unique()
        fig, axes = plt.subplots(1, len(fams), figsize=(3.2 * len(fams), 4.5), sharey=True)
        for ax, m in zip(np.atleast_1d(axes), fams, strict=False):
            d = perm[perm.model == m].set_index("feature").ap_drop_mean.sort_values()
            ax.barh(d.index, d.values, color=FAMILY_COLORS[m.split(" | ")[0]])
            ax.set_title(m.replace(" | ", "\n"), fontsize=8)
            ax.set_xlabel("drop in AP when shuffled")
        fig.suptitle("Permutation importance on the test split (retrospective)")
        fig.tight_layout()
        fig.savefig(P / "permutation_importance.png", dpi=130)
        plt.close(fig)


# ============================================================================ MLflow
def log_to_mlflow(summary, results, fold_rows, seg_df, diffs, thr_of, ytr):
    import mlflow
    from churn.tracking import configure_mlflow

    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT)
    folds = pd.DataFrame(fold_rows)
    for name, r in results.items():
        s = summary.loc[name]
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"purpose": "model comparison experiment", "promotion": "NOT PROMOTED, NOT REGISTERED", "test_split": RETRO, "threshold_source": "max F1 on out-of-fold predictions"})  # fmt: skip
            mlflow.log_params({"family": r["family"], "weighted": bool(s.weighted), "threshold": float(thr_of[name]), "tuning": "nested: 3 inner folds, scoring=average_precision", **{f"best_{k}": str(v) for k, v in r["final_params"].items()}})  # fmt: skip
            for k, v in s.items():
                if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and np.isfinite(v):
                    mlflow.log_metric(("test_retro_" + k[11:]) if k.startswith("test_retro_") else k, float(v))
            for _, fr in folds[folds.model == name].iterrows():
                mlflow.log_metric("fold_val_ap", float(fr.val_ap), step=int(fr.fold))
                mlflow.log_metric("fold_train_ap", float(fr.train_ap), step=int(fr.fold))
            tmp = OUT / "cache" / "_tmp_run"
            tmp.mkdir(exist_ok=True)
            pd.DataFrame({"oof_probability": r["oof"], "actual": ytr.to_numpy()}).to_csv(
                tmp / "oof_predictions.csv", index=False
            )
            seg_df[seg_df.model == name].to_csv(tmp / "segment_metrics.csv", index=False)
            mlflow.log_artifacts(str(tmp))
    with mlflow.start_run(run_name="SUMMARY"):
        mlflow.set_tags(
            {"purpose": "model comparison summary", "promotion": "NOT PROMOTED, NOT REGISTERED", "test_split": RETRO}
        )
        for f in OUT.glob("*.csv"):
            mlflow.log_artifact(str(f))
        for f in OUT.glob("*.md"):
            mlflow.log_artifact(str(f))
        for f in (OUT / "plots").glob("*.png"):
            mlflow.log_artifact(str(f), "plots")
    log(f"MLflow experiment '{EXPERIMENT}' written")


# ============================================================================ report
def write_report(summary, seg_df, diffs, best_names, thr_of):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    t = lambda d, nd=4: "```\n" + d.round(nd).to_string() + "\n```"  # noqa: E731
    cols1 = [
        "cv_ap_mean",
        "cv_ap_sd",
        "cv_roc_mean",
        "oof_threshold",
        "train_ap_mean",
        "ap_gap_train_minus_val",
        "fit_seconds",
    ]
    cols2 = [
        "oof_accuracy",
        "oof_precision",
        "oof_recall",
        "oof_f1",
        "oof_roc_auc",
        "oof_average_precision",
        "oof_brier",
        "oof_tn",
        "oof_fp",
        "oof_fn",
        "oof_tp",
    ]
    cols3 = [c.replace("oof_", "test_retro_") for c in cols2]
    lines = [
        "# Model comparison: raw output (generated by scripts/model_comparison.py)\n",
        f"Test-split results below are {RETRO}.\n",
        "## Selection table: sorted by cross-validated average precision (primary), ROC-AUC secondary\n", t(summary[cols1]),
        "\n## Out-of-fold metrics at each model's OOF-chosen threshold (8000 training rows)\n", t(summary[cols2], 3),
        f"\n## {RETRO}: same thresholds, 2000 test customers\n", t(summary[cols3], 3),
        "\n## Overfitting: training vs validation, and CV vs test\n", t(summary[["train_ap_mean", "cv_ap_mean", "ap_gap_train_minus_val", "train_roc_mean", "cv_roc_mean", "roc_gap_train_minus_val", "final_insample_ap", "test_retro_average_precision", "test_retro_ap_minus_cv_ap"]]),
        "\n## Chosen hyper-parameters (final fit on all training rows)\n", t(summary[["final_params"]]),
    ]  # fmt: skip
    for src in ("OOF (8000 training rows)", "TEST (retrospective)"):
        d = seg_df[seg_df.source == src]
        for metric in ("ap", "roc_auc", "recall", "precision"):
            piv = d.pivot(index="model", columns="cluster", values=metric).loc[summary.index]
            lines += [f"\n## K=4 segments, {metric}, {src}\n", t(piv, 3)]
    if len(diffs):
        d = diffs[diffs.cluster.isin([1, 2, 3, "all"])].copy()
        d["cluster"] = d.cluster.astype(str)
        for src in ("OOF (8000 training rows)", "TEST (retrospective)"):
            piv = d[d.source == src].pivot(index="model", columns="cluster", values="ap_diff_vs_baseline")
            sig = d[d.source == src].pivot(index="model", columns="cluster", values="ci_excludes_zero")
            lines += [
                f"\n## AP difference vs baseline ({BASELINE}), paired bootstrap, {src}\n",
                t(piv, 3),
                "\n95% interval excludes zero?\n",
                t(sig, 3),
            ]
    (OUT / "model_comparison_raw_results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
