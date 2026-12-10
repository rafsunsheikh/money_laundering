"""Data preparation from Anti_money_laundering.ipynb, as plain functions.

The steps and settings are the same as in the notebook:
balance the classes, turn the timestamp into hour and minute, add the
"Different Account" flag, frequency encode the two currency columns,
one hot encode the payment format, standardise, then split 80/20.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABEL = "Is Laundering"


def balance(df: pd.DataFrame, n_negative: int, seed: int = 42) -> pd.DataFrame:
    """Keep every laundering row and a random sample of non laundering rows."""
    positives = df[df[LABEL] == 1]
    negatives = df[df[LABEL] == 0]
    sampled = negatives.sample(n=min(n_negative, len(negatives)), random_state=seed)
    return pd.concat([positives, sampled]).sample(frac=1, random_state=seed).reset_index(drop=True)


def _frequency(column: pd.Series) -> pd.Series:
    return column.map(column.groupby(column).size() / len(column))


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn raw transactions into the 16 numeric features the notebook uses."""
    df = df.copy()
    ts = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")
    df["Hour"] = ts.dt.hour
    df["Minutes"] = ts.dt.minute
    df = df.drop(columns=["Timestamp"])
    df["Different Account"] = np.where(df["Account"] == df["Account.1"], 0, 1)
    df = df.drop(columns=["Account", "Account.1"])
    df["Payment Currency"] = _frequency(df["Payment Currency"])
    df["Receiving Currency"] = _frequency(df["Receiving Currency"])
    df = pd.get_dummies(df, columns=["Payment Format"])
    y = df[LABEL]
    X = df.drop(columns=LABEL)
    return X, y


def standardise_and_split(X: pd.DataFrame, y: pd.Series, seed: int = 42):
    """Standardise all features, then make a stratified 80/20 split.

    The notebook fits the scaler on all rows before the split; this keeps
    that order so the numbers are comparable.
    """
    scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    return train_test_split(scaled, y, test_size=0.2, stratify=y, random_state=seed)
