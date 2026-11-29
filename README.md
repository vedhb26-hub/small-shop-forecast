# Small Shop Demand Forecast

Demand forecasting for very small shops that only have a few weeks of sales
history: a notebook page, an Excel sheet, a WhatsApp order log. Not years of
clean POS data. The model forecasts next week's demand per item and turns it
into an order recommendation (expected demand + safety stock).

Built and benchmarked on the [M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
Walmart data, the standard public benchmark for retail demand forecasting.

## The idea

Per-item models starve when each item has 4-12 weeks of history. A single
**global model** trained across all items at once borrows patterns (weekly
seasonality, event effects, price response) from the whole shop, so it works
even when any one item barely has data.

## Results (M5, store CA_1, 400-item shop, 28-day forecast)

Error vs. how much sales history the "shop" has. WAPE = total absolute error /
total sales (lower is better). RMSSE is the M5 competition's official metric
(< 1.0 beats a naive forecast on the average item).

**All items**

| History | Seasonal naive | Moving avg | **Global model (this repo)** |
|---|---|---|---|
| 28 days  | 0.933 | 0.800 | **0.768** |
| 56 days  | 0.933 | 0.800 | **0.753** |
| 84 days  | 0.933 | 0.800 | **0.750** |
| 365 days | 0.933 | 0.800 | **0.759** |

**Low-volume items only** (mean ≤ 3 units/day — the realistic tiny-shop slice)

| History | Seasonal naive | Moving avg | **Global model (this repo)** |
|---|---|---|---|
| 28 days  | 1.099 | 0.925 | **0.880** |
| 56 days  | 1.099 | 0.925 | **0.867** |
| 84 days  | 1.099 | 0.925 | **0.873** |
| 365 days | 1.099 | 0.925 | **0.866** |

The global model is the best of the three at every history length, including
just 4 weeks of data, and beats "order the same as last week" on ~72% of
individual items. Mean RMSSE stays below 1.0 in every run. Full numbers in
`history_sweep.csv`.

![WAPE by history length](wape_by_history.png)

## How it works

- **Features**: lag 1/7/14 days, rolling mean/std over 7 and 28 days,
  day-of-week, month, event flags, and price relative to the item's usual
  price.
- **Model**: one LightGBM regressor (MAE objective, which suits zero-heavy
  intermittent demand) over all items; recursive 28-day forecast, feeding each
  prediction back in as the next day's history.
- **Recommendation**: next-week demand + 1.28 × residual std from a 7-day
  backtest (≈ 90% service level), rounded up to whole units. Items with >80%
  zero-sales days are flagged as rough guides.

## Run it

```bash
pip install -r requirements.txt
python run_history_sweep.py     # reproduces the benchmark table (needs data/)
streamlit run app.py            # upload your own shop CSV, or try the demo
```

Input CSV for the app: one row per item per day. Column names are flexible:
`date/day`, `item/product/sku`, `quantity/qty/sales`, optional `price`.
Minimum 14 days of history. The app also bundles a demo shop
(`sample_shop.csv`, 25 M5 items) so you can try it with no file at all.

M5 data files go in `data/` (`sales_train_evaluation.csv`, `calendar.csv`,
`sell_prices.csv` from the competition page).

## Layout

```
data.py               M5 loading + tiny-shop simulation (truncated history)
features.py           lag / rolling / calendar / price features
models.py             seasonal-naive & moving-average baselines, global LightGBM
evaluate.py           WAPE + M5-official RMSSE
shop_forecast.py      real-shop pipeline: messy CSV -> backtest -> order list
app.py                Streamlit app (upload CSV, get order recommendation)
run_history_sweep.py  benchmark experiment
make_sample_csv.py    builds the bundled demo CSV from M5
history_sweep.csv / wape_by_history.png / reorder_sample.csv  results
```
