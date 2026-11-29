"""End-to-end pipeline for one real shop's CSV.

The shop's data is assumed to be the messy real thing: a long CSV with one
row per sale day per item. Everything here is defensive about column names
and gaps, because a notebook-exported sheet will have them.
"""
import numpy as np
import pandas as pd

from evaluate import wape
from features import build_features, FEATURE_COLS
from models import GlobalLGBM, SeasonalNaive

COLUMN_ALIASES = {
    "date": ["date", "day", "sale_date", "txn_date"],
    "item": ["item", "item_id", "product", "product_name", "sku", "name"],
    "quantity": ["quantity", "qty", "sales", "units", "units_sold", "sold"],
    "price": ["price", "sell_price", "unit_price"],
}


def load_shop_csv(path_or_buffer) -> pd.DataFrame:
    """Read a shop sales CSV into the standard long frame.

    Accepts any reasonable column names (see COLUMN_ALIASES), fills missing
    days with zero sales per item, and synthesizes the calendar columns the
    model needs. Requires at least 14 days of history.
    """
    raw = pd.read_csv(path_or_buffer)
    raw.columns = [c.strip().lower().replace(" ", "_") for c in raw.columns]
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a in raw.columns:
                rename[a] = canonical
                break
    raw = raw.rename(columns=rename)
    missing = {"date", "item", "quantity"} - set(raw.columns)
    if missing:
        raise ValueError(
            f"CSV is missing a column for {sorted(missing)}. "
            f"Expected something like: date, item, quantity (optional: price)."
        )
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date"])
    raw["quantity"] = pd.to_numeric(raw["quantity"], errors="coerce").fillna(0).clip(lower=0)

    daily = raw.groupby(["item", "date"], as_index=False)["quantity"].sum()
    frames = []
    for item, g in daily.groupby("item"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        g = g.set_index("date").reindex(idx, fill_value=0).rename_axis("date").reset_index()
        g["item"] = item
        frames.append(g)
    long = pd.concat(frames, ignore_index=True).rename(
        columns={"item": "item_id", "quantity": "sales"})
    span = long["date"].max() - long["date"].min()
    if span.days < 13:
        raise ValueError("Need at least 14 days of history; this file has "
                         f"{span.days + 1}. Forecasts on less are guesswork.")

    long["day_idx"] = (long["date"] - long["date"].min()).dt.days
    long["dow"] = long["date"].dt.dayofweek
    long["weekday"] = long["date"].dt.day_name()
    long["month"] = long["date"].dt.month
    long["wm_yr_wk"] = long["date"].dt.isocalendar().week.astype(int)
    long["has_event"] = 0
    long["snap_CA"] = 0
    if "price" in raw.columns:
        prices = raw.groupby("item")["price"].median()
        long["sell_price"] = long["item_id"].map(prices).fillna(raw["price"].median())
    else:
        long["sell_price"] = 1.0
    long["item_id"] = long["item_id"].astype("category")
    long["sales"] = long["sales"].astype("float32")
    return long.sort_values(["item_id", "day_idx"]).reset_index(drop=True)


def backtest(long: pd.DataFrame, holdout: int = 7) -> dict:
    """Train on all but the last `holdout` days; score against seasonal naive.

    Returns aggregate WAPE for both models and per-item residuals (used for
    safety stock).
    """
    t_max = long["day_idx"].max()
    train = long[long["day_idx"] <= t_max - holdout].copy()
    test = long[long["day_idx"] > t_max - holdout].copy()
    items = sorted(long["item_id"].unique())
    future_cal = _future_calendar(long, t_max - holdout + 1, holdout)

    gb = GlobalLGBM().fit(train)
    preds = gb.predict(holdout, items, t_max - holdout + 1, train, future_cal)
    sn = SeasonalNaive().fit(train).predict(holdout, items, t_max - holdout + 1)

    df = test.merge(preds, on=["item_id", "day_idx"], how="left").fillna({"yhat": 0})
    df_sn = test.merge(sn, on=["item_id", "day_idx"], how="left").fillna({"yhat": 0})
    resid = df.groupby("item_id").apply(
        lambda g: (g["sales"] - g["yhat"]).std(), include_groups=False)
    return {
        "global_wape": wape(df["sales"], df["yhat"]),
        "seasonal_naive_wape": wape(df_sn["sales"], df_sn["yhat"]),
        "residual_std": resid,
    }


def forecast_and_recommend(long: pd.DataFrame, horizon: int = 7,
                           backtest_result: dict = None) -> pd.DataFrame:
    """Train on all data, forecast the next `horizon` days per item, and turn
    it into an order recommendation: expected demand + safety stock from
    backtest residuals, rounded up to whole units.
    """
    if backtest_result is None:
        backtest_result = backtest(long)
    items = sorted(long["item_id"].unique())
    t_max = long["day_idx"].max()
    future_cal = _future_calendar(long, t_max + 1, horizon)
    gb = GlobalLGBM().fit(long)
    preds = gb.predict(horizon, items, t_max + 1, long, future_cal)

    demand = preds.groupby("item_id")["yhat"].sum()
    resid_std = backtest_result["residual_std"]
    rec = pd.DataFrame({
        "item_id": demand.index,
        f"expected_demand_next_{horizon}_days": demand.round(1).values,
        "safety_stock": (1.28 * resid_std.reindex(demand.index).fillna(0)).round(1),
    })
    rec["recommended_order"] = np.ceil(
        rec[f"expected_demand_next_{horizon}_days"] + rec["safety_stock"]).astype(int)
    # flag intermittent sellers: mostly zero days, where any model is shaky
    zero_share = long.assign(z=long["sales"] == 0).groupby("item_id")["z"].mean()
    rec["note"] = np.where(
        rec["item_id"].map(zero_share) > 0.8,
        "mostly zero-sales days; treat as rough guide", "")
    return rec.sort_values("recommended_order", ascending=False).reset_index(drop=True)


def _future_calendar(long: pd.DataFrame, start_day: int, n_days: int) -> pd.DataFrame:
    last = long[long["day_idx"] == start_day - 1].iloc[0]
    dates = pd.date_range(pd.Timestamp(last["date"]) + pd.Timedelta(days=1), periods=n_days)
    cal = pd.DataFrame({"day_idx": np.arange(start_day, start_day + n_days), "date": dates})
    cal["dow"] = cal["date"].dt.dayofweek
    cal["weekday"] = cal["date"].dt.day_name()
    cal["month"] = cal["date"].dt.month
    cal["wm_yr_wk"] = cal["date"].dt.isocalendar().week.astype(int)
    cal["has_event"] = 0
    cal["snap_CA"] = 0
    return cal
