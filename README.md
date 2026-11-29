# Airbnb Demand Forecasting & Dynamic Pricing

A Streamlit app that forecasts tourist demand for an Airbnb property and recommends nightly prices that maximize revenue.

**Live app:**    https://airbnb-dynamic-pricing-o35bjhnxygbrbhametgzzc.streamlit.app
## What it does
- Forecasts daily bookings using booking history, holidays, weather and local events
- Tests prices from ₹2,000 to ₹5,000 for each day and picks the revenue-maximizing one
- Compares dynamic pricing against a static pricing rule
- Interactive controls for forecast window, minimum occupancy, rainfall and event strength

## Techniques used
- **Time series:** SARIMAX with weekly seasonality, calendar and trend features
- **Regression:** Linear Regression, Random Forest, Gradient Boosting
- **Visualization:** Matplotlib, Seaborn and Plotly
- **Deployment:** Streamlit Community Cloud

## Model results (2024 test set)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.210 | 1.550 | 0.934 |
| Gradient Boosting | 1.479 | 1.884 | 0.903 |
| Random Forest | 1.663 | 2.168 | 0.871 |
| SARIMAX | 4.132 | 5.364 | 0.211 |

## Project structure
```
├── app.py                # Streamlit app
├── src/
│   ├── generate_data.py  # builds the dataset
│   ├── eda.py            # visualizations
│   ├── features.py       # feature engineering
│   ├── model.py          # model training and comparison
│   └── pricing.py        # pricing engine
├── data/
├── models/
└── notebooks/            # saved plots
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/generate_data.py
streamlit run app.py
```

## Note
The dataset is simulated, so the revenue uplift is illustrative and depends on the price sensitivity built into the data.

