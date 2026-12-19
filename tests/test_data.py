import numpy as np
import pandas as pd
import pytest

from churn import config as cfg
from churn.data import (
    DataValidationError,
    frame_sha256,
    split_xy,
    stratified_split,
    threshold_grid,
    validate_features_frame,
    validate_training_frame,
)


def test_dataset_shape_and_churn_rate(df):
    assert df.shape == (10000, 18)
    assert df[cfg.TARGET].sum() == 2038
    assert df[cfg.TARGET].mean() == pytest.approx(0.2038)


def test_report_matches_known_facts(df):
    report = validate_training_frame(df)
    assert report["n_rows"] == 10000 and report["n_columns"] == 18
    assert report["missing_total"] == 0
    assert report["duplicate_rows"] == 0 and report["duplicate_customer_ids"] == 0
    assert report["target_counts"] == {"0": 7962, "1": 2038}
    assert report["iqr_outliers"]["Age"] == 359
    assert "Complain" in report["leakage_columns_present_and_excluded"]


def test_exactly_ten_input_features_and_no_leakage(df):
    X, y = split_xy(df)
    assert list(X.columns) == cfg.FEATURES and len(cfg.FEATURES) == 10
    for banned in [
        "Complain",
        "Satisfaction Score",
        "Card Type",
        "Point Earned",
        "RowNumber",
        "CustomerId",
        "Surname",
        cfg.TARGET,
    ]:
        assert banned not in X.columns
    assert set(y.unique()) == {0, 1}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.drop(columns=["Age"]), "missing columns"),
        (lambda d: d.assign(Balance=d["Balance"].where(d.index != 0)), "missing values"),
        (lambda d: d.assign(Geography=d["Geography"].where(d.index != 0, "Italy")), "unknown categories"),
        (lambda d: d.assign(Age=d["Age"].where(d.index != 0, 250)), "above 100"),
        (lambda d: d.assign(CreditScore=d["CreditScore"].where(d.index != 0, 10)), "below 300"),
        (lambda d: d.assign(HasCrCard=d["HasCrCard"].where(d.index != 0, 2)), "0/1"),
    ],
)
def test_validation_rejects_bad_data(df, mutate, message):
    with pytest.raises(DataValidationError, match=message):
        validate_features_frame(mutate(df.head(50).copy()))


def test_training_validation_rejects_non_binary_target(df):
    bad = df.copy()
    bad.loc[0, cfg.TARGET] = 3
    with pytest.raises(DataValidationError, match="binary"):
        validate_training_frame(bad)


def test_split_is_stratified_reproducible_and_disjoint(df):
    X, y = split_xy(df)
    a = stratified_split(X, y)
    b = stratified_split(X, y)
    X_tr, X_te, y_tr, y_te = a
    assert (X_tr.index == b[0].index).all() and (X_te.index == b[1].index).all()
    assert len(X_tr) == 8000 and len(X_te) == 2000
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert y_te.sum() == 408  # stratified: 20.38% of 2000, rounded
    assert abs(y_tr.mean() - y.mean()) < 0.001 and abs(y_te.mean() - y.mean()) < 0.001


def test_threshold_grid_is_ordered_and_in_range():
    grid = threshold_grid()
    assert grid[0] == pytest.approx(0.05) and grid[-1] == pytest.approx(0.90)
    assert np.all(np.diff(grid) > 0)


def test_frame_hash_changes_with_content(df):
    a = frame_sha256(df.head(10))
    assert a == frame_sha256(df.head(10))
    changed = df.head(10).copy()
    changed.loc[0, "Age"] += 1
    assert a != frame_sha256(changed)
    assert isinstance(a, str) and len(a) == 64
    assert pd.api.types.is_string_dtype(pd.Series([a]))
