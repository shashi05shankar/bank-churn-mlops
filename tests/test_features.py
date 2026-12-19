import numpy as np
import pandas as pd
import pytest

from churn import config as cfg
from churn.data import split_xy, stratified_split
from churn.features import build_pipeline, build_preprocessor, encoded_feature_names

EXPECTED_13 = [
    "Geography_France", "Geography_Germany", "Geography_Spain", "Gender_Female", "Gender_Male",
    "Age", "CreditScore", "Tenure", "Balance", "EstimatedSalary", "NumOfProducts",
    "HasCrCard", "IsActiveMember",
]  # fmt: skip


def test_13_encoded_features(df):
    X, _ = split_xy(df)
    pre = build_preprocessor().fit(X)
    assert list(pre.get_feature_names_out()) == EXPECTED_13
    assert pre.transform(X).shape == (10000, 13)


def test_drop_first_gives_11(df):
    X, _ = split_xy(df)
    pre = build_preprocessor(drop_first=True).fit(X)
    assert pre.transform(X).shape[1] == 11
    assert "Geography_France" not in pre.get_feature_names_out()


def test_one_hot_encoding_is_correct(customer):
    X = pd.DataFrame([dict(customer, Geography="Germany", Gender="Male")])
    full = pd.concat([X, pd.DataFrame([customer])])  # fit needs the schema only
    pre = build_preprocessor().fit(full)
    out = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out()).iloc[0]
    assert out["Geography_Germany"] == 1 and out["Geography_France"] == 0 and out["Geography_Spain"] == 0
    assert out["Gender_Male"] == 1 and out["Gender_Female"] == 0


def test_scaler_fitted_on_train_only_and_binaries_untouched(df):
    X, y = split_xy(df)
    X_tr, X_te, _, _ = stratified_split(X, y)
    pre = build_preprocessor().fit(X_tr)
    train_out = pd.DataFrame(pre.transform(X_tr), columns=pre.get_feature_names_out())
    test_out = pd.DataFrame(pre.transform(X_te), columns=pre.get_feature_names_out())
    for col in cfg.NUMERIC_FEATURES:
        assert train_out[col].mean() == pytest.approx(0, abs=1e-9)
        assert train_out[col].std(ddof=0) == pytest.approx(1, abs=1e-9)
    assert abs(test_out["Age"].mean()) > 1e-6  # test uses TRAIN statistics, so it is not exactly 0
    assert np.array_equal(test_out["HasCrCard"].to_numpy(), X_te["HasCrCard"].to_numpy())
    scaler = pre.named_transformers_["scale"]
    assert scaler.mean_[0] == pytest.approx(X_tr["Age"].mean())  # learned from the train rows only


def test_unseen_category_fails_loudly(df, customer):
    X, y = split_xy(df)
    pipe = build_pipeline().fit(X, y)
    with pytest.raises(ValueError):
        pipe.predict_proba(pd.DataFrame([dict(customer, Geography="Italy")]))


def test_pipeline_takes_ten_raw_columns_and_names_match(df):
    X, y = split_xy(df.head(2000))
    pipe = build_pipeline().fit(X, y)
    assert list(pipe.feature_names_in_) == cfg.FEATURES
    assert encoded_feature_names(pipe) == EXPECTED_13
    proba = pipe.predict_proba(X.head(5))
    assert proba.shape == (5, 2)
