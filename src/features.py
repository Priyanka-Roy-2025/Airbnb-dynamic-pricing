import numpy as np
import pandas as pd

START_DATE = pd.Timestamp("2022-01-01")

FEATURES = [
    "price", "is_weekend", "is_holiday", "event_score",
    "rainfall", "temperature",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "is_peak_season", "is_monsoon", "days_to_holiday",
    "day_of_year", "t",
]


def add_features(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Cyclical encoding: December and January are close together, not 11 apart
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Season flags
    df["is_peak_season"] = df["month"].isin([11, 12, 1, 2]).astype(int)
    df["is_monsoon"] = df["month"].isin([6, 7, 8, 9]).astype(int)

    # Days until the next holiday (people book ahead of holidays)
    hol = df.loc[df["is_holiday"] == 1, "date"].reset_index(drop=True)

    def days_to_next(d):
        future = hol[hol >= d]
        return (future.iloc[0] - d).days if len(future) else 30

    df["days_to_holiday"] = df["date"].apply(days_to_next).clip(upper=30)

    # Time index captures the long-term growth trend
    df["t"] = (df["date"] - START_DATE).dt.days

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/airbnb_data.csv", parse_dates=["date"])
    df = add_features(df)
    df.to_csv("data/features.csv", index=False)
    print("Shape:", df.shape)
    print(df[FEATURES].head())