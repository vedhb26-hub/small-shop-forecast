import streamlit as st
from shop_forecast import backtest, forecast_and_recommend, load_shop_csv

st.set_page_config(page_title="Small Shop Demand Forecast", layout="wide")
st.title("Small shop demand forecast")
st.write("Upload daily sales (date, item, quantity) to get suggested orders for the next 7 days.")

uploaded = st.file_uploader("Sales CSV", type="csv")
is_demo = False
if uploaded is None:
    st.info("Upload a CSV or try the demo shop data below.")
    if st.button("Try the demo shop (25 items, 143 days)"):
        uploaded = "sample_shop.csv"
        is_demo = True
    else:
        st.stop()

try:
    long = load_shop_csv(uploaded)
except ValueError as e:
    st.error(str(e))
    st.stop()

days = long["date"].nunique()
st.success(f"Loaded {long['item_id'].nunique()} items over {days} days ({long['date'].min():%b %d} to {long['date'].max():%b %d}).")

with st.spinner("Preparing next week's recommendations..."):
    bt = backtest(long)
    rec = forecast_and_recommend(long, backtest_result=bt)

if not is_demo:
    c1, c2 = st.columns(2)
    c1.metric("Forecast error (this model)", f"{bt['global_wape']:.1%}")
    c2.metric("Error with 'same as last week'", f"{bt['seasonal_naive_wape']:.1%}")

st.subheader("Recommended order for the next 7 days")
st.dataframe(rec, use_container_width=True)
st.download_button("Download order list (CSV)", rec.to_csv(index=False), file_name="order_recommendation.csv")
