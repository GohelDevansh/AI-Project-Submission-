# House Price Prediction System

A machine learning project that predicts house prices (in ₹ Lakhs / Crore) using
**Python, scikit-learn and Streamlit**. Three models (Linear Regression, Random Forest,
Gradient Boosting) are trained and compared; the best one is picked automatically,
saved with `joblib`, and used in a modern, interactive dashboard.

## Project structure

```
house_price_project/
├── app.py                 # model training + Streamlit UI
├── generate_data.py       # creates houses_data.csv (synthetic data)
├── houses_data.csv        # dataset, 1500 rows
├── requirements.txt       # Python packages
├── .streamlit/config.toml # light theme (blue / teal / orange)
└── README.md
```

## How to run

Requires **Python 3.10 or newer**.

```bash
# 1. (optional but recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. install the packages
pip install -r requirements.txt

# 3. (optional) regenerate the dataset
python generate_data.py

# 4. start the app
streamlit run app.py
```

The app opens at http://localhost:8501. On first launch the models train in a few
seconds, then the result is cached. The best model is saved as `best_house_model.joblib`.

> If `houses_data.csv` is missing, `app.py` creates it automatically.
> Keep the `.streamlit` folder next to `app.py` so the light theme is applied.

## Features

- **Predict**: sidebar inputs, price card in Lakhs/Crore, range (± MAE), price per sq.ft, gauge chart
- **Model Insights**: R², MAE, RMSE comparison, feature importance, actual vs predicted, residual plots
- **Market Explorer**: price vs area, average price by city tier, price histogram, correlation heatmap
- **Dataset**: searchable table and CSV download
- **About**: project summary and tech stack

## Dataset columns

`area_sqft, bedrooms, bathrooms, balcony, age_of_property_years, floor_number, parking (0/1),
furnishing, city_tier, distance_to_city_center_km, price_lakhs`

The data is synthetic: price rises with area, bedrooms and city tier, and falls with age and
distance, plus random noise and a few outliers.

## Note

The dataset is artificially generated for learning. Do not use the predictions for real
property decisions.
