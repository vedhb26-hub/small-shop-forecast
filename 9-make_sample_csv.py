import numpy as np
import pandas as pd

from data import load_m5, split_train_test

# Reuse the M5 experiment data as a realistic "shop CSV" to test the app pipeline
long, _ = load_m5("CA_1", n_items=25)
long = long[["item_id", "date", "sales"]]
long["date"] = long["date"].dt.strftime("%Y-%m-%d")
long = long[long["date"] >= "2016-01-01"]
long.columns = ["Product", "Day", "Units Sold"]
long.to_csv("sample_shop.csv", index=False)
print("sample_shop.csv:", long.shape[0], "rows,", long["Product"].nunique(), "items")
