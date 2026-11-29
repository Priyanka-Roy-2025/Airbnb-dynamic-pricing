import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

from features import add_features, FEATURES

CAPACITY = 25

# ---------- 1. Load data and split by time ----------
df = pd.read_csv("data/airbnb_data.csv", parse_dates=["date"])
df = add_features(df)

train = df[df["date"] < "2024-01-01"]
test = df[df["date"] >= "2024-01-01"]

X_train, y_train = train[FEATURES], train["bookings"]
X_test, y_test = test[FEATURES], test["bookings"]
print("Train rows:", len(train), "| Test rows:", len(test))


def evaluate(name, y_true, y_pred):
    return {
        "Model": name,
        "MAE": round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "R2": round(r2_score(y_true, y_pred), 3),
    }


results = []
preds = {}

# ---------- 2. Time series model: SARIMAX ----------
exog_cols = ["price", "is_holiday", "event_score", "rainfall", "is_weekend"]
sarimax = SARIMAX(
    train["bookings"].values,
    exog=train[exog_cols].astype(float).values,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 7),   # weekly seasonality
)
sarimax_fit = sarimax.fit(disp=False)
sarimax_pred = sarimax_fit.forecast(
    steps=len(test), exog=test[exog_cols].astype(float).values
)
sarimax_pred = np.clip(sarimax_pred, 0, CAPACITY)
preds["SARIMAX"] = sarimax_pred
results.append(evaluate("SARIMAX", y_test, sarimax_pred))

# ---------- 3. Regression models ----------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    p = np.clip(model.predict(X_test), 0, CAPACITY)
    preds[name] = p
    results.append(evaluate(name, y_test, p))

# ---------- 4. Compare ----------
results_df = pd.DataFrame(results).sort_values("RMSE")
print("\n=== Model comparison (lower MAE/RMSE is better, higher R2 is better) ===")
print(results_df.to_string(index=False))

# ---------- 5. Pick the best regression model ----------
reg_results = results_df[results_df["Model"] != "SARIMAX"]
best_name = reg_results.iloc[0]["Model"]
best_model = models[best_name]
print("\nBest regression model:", best_name)

# ---------- 6. Plot actual vs predicted ----------
plt.figure(figsize=(14, 5))
plt.plot(test["date"], y_test.values, label="Actual", color="black", alpha=0.7)
plt.plot(test["date"], preds[best_name], label=best_name, color="red")
plt.plot(test["date"], preds["SARIMAX"], label="SARIMAX", color="blue", alpha=0.6)
plt.title("Actual vs Predicted Bookings (2024 test set)")
plt.xlabel("Date")
plt.ylabel("Bookings")
plt.legend()
plt.tight_layout()
plt.savefig("notebooks/plot7_forecast.png")
plt.show()

# ---------- 7. Feature importance (tree models) / coefficients (linear) ----------
if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=FEATURES)
else:
    imp = pd.Series(best_model.coef_, index=FEATURES)
imp = imp.sort_values()
plt.figure(figsize=(9, 6))
imp.plot(kind="barh", color="teal")
plt.title(f"Feature Influence ({best_name})")
plt.tight_layout()
plt.savefig("notebooks/plot8_importance.png")
plt.show()

# ---------- 8. Retrain best model on ALL data and save for the app ----------
best_model.fit(df[FEATURES], df["bookings"])
joblib.dump(best_model, "models/demand_model.pkl")
print("Saved: models/demand_model.pkl")