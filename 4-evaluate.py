"""Evaluation metrics, including the M5 competition's official RMSSE."""
import numpy as np
import pandas as pd


def wape(y_true, y_pred):
    """Weighted Absolute Percentage Error, aggregated over all series."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = np.abs(y_true).sum()
    return np.abs(y_true - y_pred).sum() / denom if denom else np.nan


def rmsse(y_true: pd.Series, y_pred: pd.Series, train: pd.Series) -> float:
    """Root Mean Squared Scaled Error for one series (M5 official metric).

    Scales the forecast MSE by the in-sample one-step naive MSE, so a value
    below 1 means the model beats a naive forecast on that item.
    """
    tr = np.asarray(train, dtype=float)
    naive_mse = np.mean(np.diff(tr) ** 2)
    if naive_mse == 0:
        return np.nan
    mse = np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)
    return float(np.sqrt(mse / naive_mse))


def score_all(test: pd.DataFrame, preds: pd.DataFrame, train: pd.DataFrame):
    """Return (aggregate WAPE, per-series RMSSE dataframe)."""
    df = test.merge(preds, on=["item_id", "day_idx"], how="left")
    w = wape(df["sales"], df["yhat"].fillna(0))
    rows = []
    for item, g in df.groupby("item_id"):
        tr = train[train["item_id"] == item]["sales"]
        rows.append({"item_id": item, "rmsse": rmsse(g["sales"], g["yhat"], tr)})
    return w, pd.DataFrame(rows)
