import sys
sys.path.append("src")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

from features import add_features, FEATURES
from pricing import build_future, make_future_features, recommend_prices

st.set_page_config(page_title="Airbnb Dynamic Pricing", page_icon="🏠", layout="wide")


# ---------- Data and model (cached so they load only once) ----------
@st.cache_data
def load_data():
    return pd.read_csv("data/airbnb_data.csv", parse_dates=["date"])


@st.cache_resource
def train_model():
    df = add_features(load_data())
    return LinearRegression().fit(df[FEATURES], df["bookings"])


hist = load_data()
model = train_model()

# ---------- Header ----------
st.title("🏠 Airbnb Demand Forecasting & Dynamic Pricing")
st.caption("Predicts demand from holidays, weather and local events, then recommends the price that maximizes revenue.")

# ---------- Sidebar controls ----------
st.sidebar.header("Settings")
days = st.sidebar.slider("Days to forecast", 7, 90, 30)
min_occ = st.sidebar.slider("Minimum occupancy target (%)", 0, 100, 0) / 100
rain_mult = st.sidebar.slider("Rainfall vs normal (x)", 0.0, 3.0, 1.0, 0.1)
event_boost = st.sidebar.slider("Extra local event strength", 0, 3, 0)

# ---------- Build the forecast + recommendations ----------
fut = build_future(hist, days=days)
fut["rainfall"] = fut["rainfall"] * rain_mult
fut["event_score"] = (fut["event_score"] + event_boost).clip(0, 3)

future = make_future_features(hist, fut)
result = recommend_prices(future, model, min_occupancy=min_occ)

# ---------- Tabs ----------
tab1, tab2, tab3 = st.tabs(["💰 Pricing Recommendations", "📊 Historical Insights", "ℹ️ About"])

with tab1:
    base_rev = result["baseline_revenue"].sum()
    rec_rev = result["recommended_revenue"].sum()
    uplift = 100 * (rec_rev - base_rev) / base_rev

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Revenue (dynamic)", f"₹{rec_rev:,.0f}", f"{uplift:+.1f}% vs static")
    c2.metric("Revenue (static)", f"₹{base_rev:,.0f}")
    c3.metric("Avg occupancy (dynamic)", f"{result['recommended_occupancy'].mean():.1%}")
    c4.metric("Avg recommended price", f"₹{result['recommended_price'].mean():,.0f}")

    # Price chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result["date"], y=result["baseline_price"],
                             name="Static price", line=dict(color="gray")))
    fig.add_trace(go.Scatter(x=result["date"], y=result["recommended_price"],
                             name="Recommended price", line=dict(color="red", width=3)))
    fig.update_layout(title="Static vs Recommended Nightly Price", yaxis_title="Price (₹)", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Revenue chart
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=result["date"], y=result["baseline_revenue"], name="Static", marker_color="lightgray"))
    fig2.add_trace(go.Bar(x=result["date"], y=result["recommended_revenue"], name="Dynamic", marker_color="crimson"))
    fig2.update_layout(title="Daily Revenue: Static vs Dynamic", barmode="group", yaxis_title="Revenue (₹)", height=400)
    st.plotly_chart(fig2, use_container_width=True)

    # Occupancy chart
    fig3 = px.line(result, x="date", y=["baseline_occupancy", "recommended_occupancy"],
                   title="Expected Occupancy", labels={"value": "Occupancy", "variable": ""})
    fig3.update_layout(height=350, yaxis_tickformat=".0%")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Daily recommendations")
    st.dataframe(result, use_container_width=True)
    st.download_button("Download as CSV", result.to_csv(index=False).encode(),
                       "recommendations.csv", "text/csv")

with tab2:
    st.subheader("What drives demand?")
    col1, col2 = st.columns(2)

    monthly = hist.groupby(hist["date"].dt.month)["bookings"].mean().reset_index()
    monthly.columns = ["month", "avg_bookings"]
    col1.plotly_chart(px.bar(monthly, x="month", y="avg_bookings", title="Average Bookings by Month"),
                      use_container_width=True)

    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    wk = hist.groupby("day_of_week")["bookings"].mean().reset_index()
    wk.columns = ["day_of_week", "avg_bookings"]
    wk["day"] = wk["day_of_week"].map(lambda i: names[i])
    col2.plotly_chart(px.bar(wk, x="day", y="avg_bookings", title="Average Bookings by Day of Week"),
                      use_container_width=True)

    hist_roll = hist.assign(rolling_30=hist["bookings"].rolling(30).mean())
    st.plotly_chart(px.line(hist_roll, x="date", y=["bookings", "rolling_30"],
                            title="Booking History (with 30-day average)"),
                    use_container_width=True)

    col3, col4 = st.columns(2)
    col3.plotly_chart(px.box(hist, x="event_score", y="bookings", title="Bookings by Event Strength"),
                      use_container_width=True)
    col4.plotly_chart(px.scatter(hist, x="rainfall", y="bookings", opacity=0.4,
                                 title="Rainfall vs Bookings"),
                      use_container_width=True)

with tab3:
    st.markdown("""
**How it works**
1. **Data:** daily booking history with holidays, weather, local events and our past prices.
2. **Features:** calendar features, seasonality (sin/cos), days to next holiday and a time trend.
3. **Forecasting:** regression model (Linear Regression, best of 4 models tested vs SARIMAX, Random Forest and Gradient Boosting).
4. **Pricing:** for each day we test prices from ₹2,000 to ₹5,000, predict bookings at each price and pick the one with maximum revenue.
5. **Controls:** use the sidebar to change the forecast window, minimum occupancy, rainfall and event strength.

**Note:** the dataset is simulated, so the revenue uplift is illustrative and depends on the price sensitivity built into the data.
""")