"""Feature engineering for the global demand model.

One row = one (item, day). Lag and rolling features are computed with only
past data, so they are safe to recompute during recursive forecasting.
"""
import numpy as np
import pandas as pd

LAGS = (1, 7, 14)
ROLL_WINDOWS = (7, 28)


def build_features(hist: pd.DataFrame) -> pd.DataFrame:
    """Add lag/rolling/calendar/price features to a sales history frame.

    `hist` must be sorted by (item_id, day_idx) and carry the calendar and
    price columns produced in data.py / recommend.py. Returns the same frame
    with feature columns appended. The first `max(LAGS, ROLL_WINDOWS)` days of
    each item will have NaN lags; LightGBM handles them natively.
    """
    g = hist.groupby("item_id", sort=False)["sales"]
    out = hist.copy()
    for lag in LAGS:
        out[f"lag_{lag}"] = g.shift(lag)
    for w in ROLL_WINDOWS:
        shifted = g.shift(1)
        out[f"rmean_{w}"] = shifted.groupby(hist["item_id"]).transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
        out[f"rstd_{w}"] = shifted.groupby(hist["item_id"]).transform(
            lambda s: s.rolling(w, min_periods=2).std()
        )
    out["dow"] = out["dow"].astype("category")
    out["month"] = out["month"].astype("category")
    if "sell_price" in out.columns:
        out["price_ratio"] = out.groupby("item_id")["sell_price"].transform(
            lambda s: s / s.median()
        )
    return out


FEATURE_COLS = (
    [f"lag_{l}" for l in LAGS]
    + [f"rmean_{w}" for w in ROLL_WINDOWS]
    + [f"rstd_{w}" for w in ROLL_WINDOWS]
    + ["dow", "month", "has_event", "snap_CA", "sell_price", "price_ratio"]
)
