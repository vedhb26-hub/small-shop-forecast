"""Forecast models: two honest baselines and one global ML model.

- SeasonalNaive: tomorrow = same weekday last week. The classic trick every
  forecaster must beat; very strong on retail data.
- MovingAverage: per-item mean of the last 28 days, projected flat.
- GlobalLGBM: one LightGBM model trained across ALL items at once. This is
  the point of the project: when each item has only a few weeks of history,
  per-item models starve, while a global model borrows patterns across items.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURE_COLS, build_features


class SeasonalNaive:
    def fit(self, train: pd.DataFrame):
        self.last7_ = train[train["day_idx"] > train["day_idx"].max() - 7]
        return self

    def predict(self, n_days: int, items: list, start_day: int) -> pd.DataFrame:
        preds = []
        hist = self.last7_.set_index("item_id")
        for item in items:
            last7 = hist.loc[item]["sales"].to_numpy()
            fc = np.resize(last7, n_days)  # repeats the last week
            preds.append(pd.DataFrame({
                "item_id": item,
                "day_idx": np.arange(start_day, start_day + n_days),
                "yhat": fc,
            }))
        return pd.concat(preds, ignore_index=True)


class MovingAverage:
    def __init__(self, window: int = 28):
        self.window = window

    def fit(self, train: pd.DataFrame):
        tail = train[train["day_idx"] > train["day_idx"].max() - self.window]
        self.mean_ = tail.groupby("item_id")["sales"].mean()
        return self

    def predict(self, n_days: int, items: list, start_day: int) -> pd.DataFrame:
        preds = []
        for item in items:
            mu = self.mean_.get(item, 0.0)
            preds.append(pd.DataFrame({
                "item_id": item,
                "day_idx": np.arange(start_day, start_day + n_days),
                "yhat": mu,
            }))
        return pd.concat(preds, ignore_index=True)


class GlobalLGBM:
    def __init__(self, objective: str = "l1"):
        self.model = None
        self.objective = objective

    def fit(self, train: pd.DataFrame):
        feat = build_features(train)
        usable = feat.dropna(subset=["lag_7"])  # need at least one week of lags
        # l1 (MAE) matches the intermittent zeros: it predicts the typical
        # day, not the mean, so it doesn't over-forecast zero-heavy items
        params = dict(
            objective=self.objective,
            learning_rate=0.06, num_leaves=63, min_data_in_leaf=50,
            feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
            verbosity=-1, n_jobs=2,  # capped: tiny cloud containers thrash with -1
        )
        cols = [c for c in FEATURE_COLS if c in usable.columns]
        cat_cols = [c for c in ("item_id", "dow", "month") if c in cols]
        for c in cat_cols:
            usable[c] = usable[c].astype("category")
        self.cols_ = cols
        self.model = lgb.train(
            params,
            lgb.Dataset(usable[cols], usable["sales"], categorical_feature=cat_cols),
            num_boost_round=400,
        )
        return self

    def predict(self, n_days: int, items: list, start_day: int,
                context: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
        """Recursive forecast: predict one day, append it, predict the next.

        `context` is the item-day sales history (training window) used to
        seed lag features. `calendar` holds one row per future day with the
        calendar columns of the training frame. A shop knows its own current
        prices, so each item's price is carried forward from its last known
        training price.
        """
        hist = context.copy()
        last_price = context.groupby("item_id")["sell_price"].last()
        cal_cols = ["date", "weekday", "month", "dow", "has_event",
                    "snap_CA", "wm_yr_wk"]
        out_rows = []
        for h in range(n_days):
            day = start_day + h
            cal_row = calendar[calendar["day_idx"] == day].iloc[0]
            rows = pd.DataFrame({"item_id": items})
            rows["day_idx"] = day
            rows["sales"] = np.nan
            for c in cal_cols:
                rows[c] = cal_row[c]
            rows["sell_price"] = rows["item_id"].map(last_price)
            # features for one day need at most a ~45 day lookback (lag_28
            # plus a 28-day rolling window), so only rebuild on the tail
            tail = hist[hist["day_idx"] > day - 45]
            tmp = pd.concat([tail, rows[hist.columns]], ignore_index=True)
            feat = build_features(tmp)
            today = feat[feat["day_idx"] == day].copy()
            for c in self.cols_:
                if c in ("item_id", "dow", "month"):
                    today[c] = today[c].astype("category")
            today["yhat"] = np.maximum(self.model.predict(today[self.cols_]), 0.0)
            out_rows.append(today[["item_id", "day_idx", "yhat"]])
            # feed the prediction back in as observed sales for the next lags
            new_hist = rows[hist.columns].copy()
            new_hist["sales"] = today["yhat"].values
            hist = pd.concat([hist, new_hist], ignore_index=True)
        return pd.concat(out_rows, ignore_index=True)
