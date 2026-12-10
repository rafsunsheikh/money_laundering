import pandas as pd
import pytest

from aml_pipeline import balance, build_features, standardise_and_split

FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]


def toy(n=70):
    rows = []
    for i in range(n):
        rows.append({
            "Timestamp": f"2022/09/{1 + i % 20:02d} {i % 24:02d}:{i % 60:02d}",
            "From Bank": i, "Account": f"A{i % 7}", "To Bank": i + 1,
            "Account.1": f"A{i % 5}", "Amount Received": 10.0 + i,
            "Receiving Currency": "Euro" if i % 3 else "US Dollar", "Amount Paid": 10.0 + i,
            "Payment Currency": "Euro" if i % 3 else "US Dollar",
            "Payment Format": FORMATS[i % 7], "Is Laundering": int(i % 4 == 0),
        })
    return pd.DataFrame(rows)


def test_features_match_the_notebook():
    X, y = build_features(toy())
    # The notebook ends with 16 features (README: "Features after engineering: 16").
    assert X.shape[1] == 16
    assert {"Hour", "Minutes", "Different Account"} <= set(X.columns)
    assert not {"Timestamp", "Account", "Account.1", "Is Laundering"} & set(X.columns)
    assert sorted(c for c in X.columns if c.startswith("Payment Format_")) == [f"Payment Format_{f}" for f in FORMATS]


def test_hour_minute_and_same_account_flag():
    df = toy(2)
    df.loc[0, ["Timestamp", "Account", "Account.1"]] = ["2022/09/01 15:31", "X", "X"]
    X, _ = build_features(df)
    assert (X.loc[0, "Hour"], X.loc[0, "Minutes"], X.loc[0, "Different Account"]) == (15, 31, 0)


def test_currency_frequency_encoding():
    X, _ = build_features(toy(6))  # 2 of 6 rows are US Dollar, 4 are Euro
    assert sorted(X["Payment Currency"].unique()) == pytest.approx([2 / 6, 4 / 6])


def test_balance_keeps_all_laundering_rows():
    df = toy(80)
    out = balance(df, n_negative=10)
    assert out["Is Laundering"].sum() == df["Is Laundering"].sum()
    assert (out["Is Laundering"] == 0).sum() == 10


def test_split_is_80_20_and_stratified():
    X, y = build_features(toy(100))
    X_train, X_test, y_train, y_test = standardise_and_split(X, y)
    assert (len(X_train), len(X_test)) == (80, 20)
    assert y_test.mean() == pytest.approx(y.mean(), abs=0.05)
