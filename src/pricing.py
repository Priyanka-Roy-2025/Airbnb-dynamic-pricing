import numpy as np
import pandas as pd
import joblib
import holidays
import matplotlib.pyplot as plt

from features import add_features, FEATURES

CAPACITY = 25
BASE_PRICE = 3000
PRICE_GRID = np.arange(2000, 5001, 50)


def load_model(path="models/demand_model.pkl"):
    return joblib.load(path)


def baseline_price(df):
    """The old static rule: base price + weekend bump + holiday bump."""
    return BASE_PRICE + 500 * df["is_weekend"] + 400 * df["is_holiday"]


def build_future(hist, days=30):
    """Create the next `days` days after the dataset ends, with expected
    weather and events (historical averages for the same day of year)."""
    start = hist["date"].max() + pd.Timedelta(days=1)
    dates = pd.date_range(start, periods=days, freq="D")
    fut = pd.DataFrame({"date": dates})

    in_hol = holidays.India(years=sorted({d.year for d in dates}))
    fut["is_holiday"] = fut["date"].dt.date.apply(lambda d: 1 if d in in_hol else 0)
    fut["is_weekend"] = fut["date"].dt.dayofweek.isin([4, 5]).astype(int)

    doy_hist = hist["date"].dt.dayofyear
    clim = hist.groupby(doy_hist)[["temperature", "rainfall"]].mean()
    events = hist.groupby(doy_hist)["event_score"].median().round()

    doy = fut["date"].dt.dayofyear
    fut["temperature"] = doy.map(clim["temperature"]).values
    fut["rainfall"] = doy.map(clim["rainfall"]).values
    fut["event_score"] = doy.map(events).fillna(0).astype(int).values
    return fut


def make_future_features(hist, fut):
    """Run feature engineering on history + future together so that
    'days_to_holiday' and the time index are computed correctly."""
    cols = ["date", "is_holiday", "event_score", "rainfall", "temperature", "is_weekend"]
    combined = pd.concat([hist[cols], fut[cols]], ignore_index=True)
    combined = add_features(combined)
    return combined[combined["date"].isin(fut["date"])].reset_index(drop=True)


def recommend_prices(future, model, price_grid=PRICE_GRID, min_occupancy=0.0):
    """For every day, test all prices and pick the one with max revenue
    (optionally requiring a minimum occupancy)."""
    future = future.reset_index(drop=True)
    n, m = len(future), len(price_grid)

    grid = future.loc[future.index.repeat(m)].reset_index(drop=True)
    grid["price"] = np.tile(price_grid, n)
    grid["pred_bookings"] = np.clip(model.predict(grid[FEATURES]), 0, CAPACITY)
    grid["pred_occupancy"] = grid["pred_bookings"] / CAPACITY
    grid["pred_revenue"] = grid["price"] * grid["pred_bookings"]

    rows = []
    for date, g in grid.groupby("date"):
        ok = g[g["pred_occupancy"] >= min_occupancy]
        if ok.empty:  # target impossible that day -> take highest occupancy
            ok = g[g["pred_occupancy"] == g["pred_occupancy"].max()]
        rows.append(ok.loc[ok["pred_revenue"].idxmax()])
    best = pd.DataFrame(rows).reset_index(drop=True)

    # Baseline: what the static pricing rule would earn
    base = future.copy()
    base["price"] = baseline_price(base)
    base["pred_bookings"] = np.clip(model.predict(base[FEATURES]), 0, CAPACITY)
    base["pred_revenue"] = base["price"] * base["pred_bookings"]

    out = pd.DataFrame({
        "date": best["date"].values,
        "is_holiday": best["is_holiday"].astype(int).values,
        "event_score": best["event_score"].astype(int).values,
        "baseline_price": base["price"].values,
        "recommended_price": best["price"].values,
        "baseline_occupancy": (base["pred_bookings"] / CAPACITY).round(3).values,
        "recommended_occupancy": best["pred_occupancy"].round(3).values,
        "baseline_revenue": base["pred_revenue"].round(0).values,
        "recommended_revenue": best["pred_revenue"].round(0).values,
    })
    return out


if __name__ == "__main__":
    hist = pd.read_csv("data/airbnb_data.csv", parse_dates=["date"])
    model = load_model()

    fut = build_future(hist, days=30)
    future = make_future_features(hist, fut)
    result = recommend_prices(future, model)

    result.to_csv("data/recommendations.csv", index=False)
    print(result.head(10).to_string(index=False))

    base_rev = result["baseline_revenue"].sum()
    rec_rev = result["recommended_revenue"].sum()
    print("\n=== 30-day summary ===")
    print(f"Static pricing revenue : Rs {base_rev:,.0f}")
    print(f"Dynamic pricing revenue: Rs {rec_rev:,.0f}")
    print(f"Revenue uplift         : {100 * (rec_rev - base_rev) / base_rev:.1f}%")
    print(f"Avg occupancy (static) : {result['baseline_occupancy'].mean():.1%}")
    print(f"Avg occupancy (dynamic): {result['recommended_occupancy'].mean():.1%}")

    plt.figure(figsize=(14, 5))
    plt.plot(result["date"], result["baseline_price"], label="Static price", color="gray")
    plt.plot(result["date"], result["recommended_price"], label="Recommended price", color="red")
    plt.title("Static vs Dynamic Price (next 30 days)")
    plt.xlabel("Date")
    plt.ylabel("Price (Rs)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("notebooks/plot9_pricing.png")
    print("\nSaved: notebooks/plot9_pricing.png and data/recommendations.csv")