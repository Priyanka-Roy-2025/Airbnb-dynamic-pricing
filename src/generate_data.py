import numpy as np
import pandas as pd
import holidays

np.random.seed(42)

# ---------- 1. Date range (3 years of daily data) ----------
dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
df = pd.DataFrame({"date": dates})

# ---------- 2. Holidays (India) ----------
in_holidays = holidays.India(years=[2022, 2023, 2024])
df["is_holiday"] = df["date"].dt.date.apply(lambda d: 1 if d in in_holidays else 0)

# ---------- 3. Weather (simulated with seasonality) ----------
day_of_year = df["date"].dt.dayofyear
df["temperature"] = (
    25 + 8 * np.sin(2 * np.pi * (day_of_year - 100) / 365)
    + np.random.normal(0, 1.5, len(df))
).round(1)

# Monsoon (June-September) = more rain
monsoon = df["date"].dt.month.isin([6, 7, 8, 9])
df["rainfall"] = np.where(
    monsoon,
    np.random.gamma(2.0, 6.0, len(df)),
    np.random.gamma(0.5, 2.0, len(df)),
).round(1)

# ---------- 4. Local events (0 = none, 1-3 = strength) ----------
df["event_score"] = 0
for year in [2022, 2023, 2024]:
    # Durga Puja (Oct) - biggest event in Kolkata
    df.loc[(df["date"] >= f"{year}-10-01") & (df["date"] <= f"{year}-10-10"), "event_score"] = 3
    # Christmas to New Year
    df.loc[(df["date"] >= f"{year}-12-22") & (df["date"] <= f"{year}-12-31"), "event_score"] = 2
    # Kolkata Book Fair (Jan-Feb)
    df.loc[(df["date"] >= f"{year}-01-25") & (df["date"] <= f"{year}-02-05"), "event_score"] = 1

# Random one-day concerts/events
random_days = np.random.choice(len(df), 40, replace=False)
df.loc[random_days, "event_score"] = np.maximum(df.loc[random_days, "event_score"], 1)

# ---------- 5. Calendar features ----------
df["day_of_week"] = df["date"].dt.dayofweek          # 0 = Monday
df["is_weekend"] = df["day_of_week"].isin([4, 5]).astype(int)  # Fri, Sat
df["month"] = df["date"].dt.month

# ---------- 6. Historical pricing ----------
base_price = 3000
df["price"] = (
    base_price
    + 500 * df["is_weekend"]
    + 400 * df["is_holiday"]
    + np.random.normal(0, 100, len(df))
).round(0)

# ---------- 7. True demand (hidden formula the model must discover) ----------
season_effect = np.where(df["month"].isin([11, 12, 1, 2]), 6,
                 np.where(df["month"].isin([6, 7, 8, 9]), -4, 0))

demand = (
    10
    + season_effect
    + 3 * df["is_weekend"]
    + 4 * df["is_holiday"]
    + 5 * df["event_score"]
    - 0.2 * df["rainfall"]
    - 0.003 * (df["price"] - base_price)
    + np.random.normal(0, 1.5, len(df))
)

# Slow growth in popularity over time (trend)
demand += np.linspace(0, 4, len(df))

CAPACITY = 25
df["bookings"] = np.clip(demand, 0, None).round().astype(int)
df["bookings"] = np.minimum(df["bookings"], CAPACITY)

# ---------- 8. Occupancy and revenue ----------
df["occupancy"] = (df["bookings"] / CAPACITY).round(3)
df["revenue"] = df["bookings"] * df["price"]

df.to_csv("data/airbnb_data.csv", index=False)
print("Dataset created:", df.shape)
print(df.head())