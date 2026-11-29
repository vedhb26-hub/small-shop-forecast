"""Main experiment: how much history does a small shop actually need?

Trains every model on histories of different lengths (28/56/84/365 days),
forecasts the same held-out 28 days, and scores WAPE + RMSSE. Runs twice:
all items in the store, and only the low-volume items (mean daily sales <= 3),
which is the realistic "tiny informal shop" slice.
"""
from pathlib import Path

import pandas as pd

from data import DATA_DIR, load_m5, load_prices, split_train_test
from evaluate import score_all
from models import GlobalLGBM, MovingAverage, SeasonalNaive

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)
HISTORIES = [28, 56, 84, 365]
HORIZON = 28


def add_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    out = long.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    out["sell_price"] = out.groupby("item_id")["sell_price"].ffill().bfill()
    return out


def run_one(train_full, test, history):
    train = train_full[train_full["day_idx"] > train_full["day_idx"].max() - history].copy()
    items = sorted(train["item_id"].unique())
    start_day = test["day_idx"].min()
    future_cal = (
        test[["day_idx", "date", "weekday", "month", "dow", "has_event",
              "snap_CA", "wm_yr_wk"]]
        .drop_duplicates("day_idx")
        .sort_values("day_idx")
    )
    rows = {"history_days": history}
    for name, model in [
        ("seasonal_naive", SeasonalNaive().fit(train)),
        ("moving_avg_28", MovingAverage().fit(train)),
    ]:
        preds = model.predict(HORIZON, items, start_day)
        w, per_item = score_all(test, preds, train)
        rows[f"{name}_wape"] = round(w, 4)
        rows[f"{name}_rmsse"] = round(per_item["rmsse"].mean(), 4)
    gb = GlobalLGBM().fit(train)
    preds = gb.predict(HORIZON, items, start_day, train, future_cal)
    w, per_item = score_all(test, preds, train)
    rows["global_lgbm_wape"] = round(w, 4)
    rows["global_lgbm_rmsse"] = round(per_item["rmsse"].mean(), 4)
    sn = SeasonalNaive().fit(train).predict(HORIZON, items, start_day)
    _, sn_per = score_all(test, sn, train)
    comp = per_item.merge(sn_per, on="item_id", suffixes=("_lgbm", "_snaive"))
    rows["pct_items_global_beats_naive"] = round(
        100 * (comp["rmsse_lgbm"] < comp["rmsse_snaive"]).mean(), 1)
    return rows


def main():
    long, cal = load_m5("CA_1")
    prices = load_prices("CA_1", items=set(long["item_id"].unique()))
    long = add_prices(long, prices)
    train_full, test = split_train_test(long, HORIZON)

    low_vol_items = (
        train_full[train_full["day_idx"] > train_full["day_idx"].max() - 84]
        .groupby("item_id")["sales"].mean()
    )
    low_vol_items = set(low_vol_items[low_vol_items <= 3].index)

    summary_rows = []
    for label, subset in [
        ("all_items", None),
        ("low_volume_items (mean <= 3/day)", low_vol_items),
    ]:
        tr = train_full if subset is None else train_full[train_full["item_id"].isin(subset)]
        te = test if subset is None else test[test["item_id"].isin(subset)]
        for h in HISTORIES:
            row = run_one(tr, te, h)
            row["slice"] = label
            row["n_items"] = tr["item_id"].nunique()
            summary_rows.append(row)
            print(label, h, row, flush=True)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "history_sweep.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
