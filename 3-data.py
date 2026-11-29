"""M5 data loading and tiny-shop simulation.

The angle of this project: a very small informal shop does not have years of
clean POS data. It has a few weeks of notebook/Excel rows. We take the M5
Walmart competition data (the standard public benchmark for retail demand
forecasting) and simulate that situation by truncating each item's history to
the last H days. Everything downstream is evaluated against the same held-out
28 days, so the "short history" comparison is apples to apples.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_m5(store: str = "CA_1", n_items: int = 400, seed: int = 7):
    """Load one store's daily item-level sales as a long dataframe.

    A small shop stocks a few hundred SKUs, not 3,000, so we sample `n_items`
    items (fixed seed for reproducibility). Returns (sales_long, calendar)
    where sales_long has columns [item_id, day_idx, sales, date, wm_yr_wk,
    weekday, month, has_event, snap_*, dow] and calendar has one row per day.
    """
    sales_wide = pd.read_csv(DATA_DIR / "sales_train_evaluation.csv")
    sales_wide = sales_wide[sales_wide["store_id"] == store]
    sales_wide = sales_wide.sample(n=n_items, random_state=seed).reset_index(drop=True)
    cal = pd.read_csv(DATA_DIR / "calendar.csv")
    cal["date"] = pd.to_datetime(cal["date"])
    cal["day_idx"] = cal["d"].str[2:].astype(int) - 1

    day_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    long = sales_wide.melt(
        id_vars=["item_id"], value_vars=day_cols,
        var_name="d", value_name="sales",
    )
    long["day_idx"] = long["d"].str[2:].astype("int32") - 1
    long = long.drop(columns="d").sort_values(["item_id", "day_idx"]).reset_index(drop=True)
    long["item_id"] = long["item_id"].astype("category")
    long["sales"] = long["sales"].astype("float32")

    cal_small = cal[["day_idx", "date", "wm_yr_wk", "weekday", "month",
                     "event_name_1", f"snap_{store[:2]}"]].copy()
    cal_small["has_event"] = cal_small["event_name_1"].notna().astype("int8")
    cal_small = cal_small.drop(columns="event_name_1")
    long = long.merge(cal_small, on="day_idx", how="left")
    long["dow"] = long["date"].dt.dayofweek.astype("int8")
    return long, cal_small


def load_prices(store: str = "CA_1", items=None):
    """Weekly sell prices for one store, keyed by (item_id, wm_yr_wk)."""
    prices = pd.read_csv(DATA_DIR / "sell_prices.csv")
    prices = prices[prices["store_id"] == store].drop(columns="store_id")
    if items is not None:
        prices = prices[prices["item_id"].isin(items)]
    return prices


def split_train_test(long: pd.DataFrame, horizon: int = 28):
    """Hold out the last `horizon` days of every series as the test window."""
    t_max = long["day_idx"].max()
    train = long[long["day_idx"] <= t_max - horizon].copy()
    test = long[long["day_idx"] > t_max - horizon].copy()
    return train, test
