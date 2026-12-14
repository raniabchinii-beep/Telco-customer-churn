import re

import numpy as np
from prepare import TARGET, clean_and_encode, split_and_scale


def test_customer_id_removed(raw_df):
    assert "customerID" not in clean_and_encode(raw_df).columns


def test_total_charges_numeric_without_nan(raw_df):
    out = clean_and_encode(raw_df)
    assert np.issubdtype(out["TotalCharges"].dtype, np.number)
    assert out["TotalCharges"].isna().sum() == 0
    # les clients à tenure = 0 (case vide) valent 0
    assert (out.loc[raw_df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_target_is_binary_and_preserved(raw_df):
    out = clean_and_encode(raw_df)
    assert set(out[TARGET].unique()) <= {0, 1}
    assert out[TARGET].sum() == (raw_df["Churn"] == "Yes").sum()


def test_all_columns_numeric_no_missing(raw_df):
    out = clean_and_encode(raw_df)
    assert out.isna().sum().sum() == 0
    assert all(np.issubdtype(t, np.number) for t in out.dtypes)


def test_column_names_are_clean(raw_df):
    out = clean_and_encode(raw_df)
    assert all(re.fullmatch(r"[0-9a-zA-Z_]+", c) for c in out.columns)


def test_split_is_stratified(raw_df, params):
    train, test, _ = split_and_scale(clean_and_encode(raw_df), params)
    assert len(train) + len(test) == len(raw_df)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.03


def test_same_columns_in_train_and_test(raw_df, params):
    train, test, _ = split_and_scale(clean_and_encode(raw_df), params)
    assert list(train.columns) == list(test.columns)


def test_scaler_fitted_on_train_only(raw_df, params):
    train, test, _ = split_and_scale(clean_and_encode(raw_df), params)
    cols = params["numeric_cols"]
    assert np.allclose(train[cols].mean(), 0, atol=1e-8)
    assert np.allclose(train[cols].std(ddof=0), 1, atol=1e-8)
    # le test n'est PAS centré exactement : preuve qu'il n'a pas servi à fitter
    assert not np.allclose(test[cols].mean(), 0, atol=1e-8)