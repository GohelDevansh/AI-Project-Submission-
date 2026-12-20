"""
app.py  -  House Price Prediction System
=========================================
One file that does everything:
  1. Loads the dataset (creates it if missing)
  2. Trains 3 ML models (Linear Regression, Random Forest, Gradient Boosting)
  3. Picks the best model automatically and saves it with joblib
  4. Shows a modern Streamlit dashboard to predict prices and explore the data

Run:  streamlit run app.py
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate_data import generate_dataset

# ----------------------------------------------------------------------------
# 0. PAGE SETUP  (must be the first Streamlit command)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# 1. CONSTANTS  (file paths, column names, colour palette)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "houses_data.csv"
MODEL_PATH = BASE_DIR / "best_house_model.joblib"

TARGET = "price_lakhs"
NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "balcony",
    "age_of_property_years",
    "floor_number",
    "parking",
    "distance_to_city_center_km",
]
CATEGORICAL_FEATURES = ["furnishing", "city_tier"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Colour palette used everywhere (CSS + charts) so the app looks consistent
NAVY = "#0B2A5B"
BLUE = "#1F5FBF"
TEAL = "#14A3A3"
ORANGE = "#FF8A3D"
SLATE = "#5B6B82"

# Range of values the models have seen during training (used for friendly warnings)
TRAIN_AREA_RANGE = (400, 4500)

# ----------------------------------------------------------------------------
# 2. CUSTOM CSS  (gradient hero, rounded cards, hover effects, tabs, button)
# ----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp { background: linear-gradient(180deg, #F3F7FC 0%, #E9F0F8 100%); }
.block-container { padding-top: 1.4rem; max-width: 1350px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- Hero header ---------- */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #0B2A5B 0%, #0F4C8A 55%, #14A3A3 100%);
    border-radius: 24px; padding: 2.4rem 2.6rem; margin-bottom: 1.4rem;
    box-shadow: 0 18px 40px rgba(11, 42, 91, 0.28);
}
.hero::after {
    content: ""; position: absolute; right: -70px; top: -90px;
    width: 300px; height: 300px; border-radius: 50%;
    background: radial-gradient(circle, rgba(255,138,61,0.55) 0%, rgba(255,138,61,0) 70%);
}
.hero-title { color: #fff; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.5px; margin: 0; }
.hero-sub   { color: #D6E8F5; font-size: 1.1rem; margin: 0.5rem 0 1rem 0; max-width: 680px; }
.hero-pill  {
    display: inline-block; background: rgba(255,255,255,0.14); color: #fff;
    border: 1px solid rgba(255,255,255,0.28); border-radius: 999px;
    padding: 0.25rem 0.85rem; font-size: 0.85rem; margin-right: 0.5rem;
}

/* ---------- Generic cards ---------- */
.card {
    background: #fff; border-radius: 18px; padding: 1.2rem 1.4rem;
    box-shadow: 0 6px 18px rgba(11, 42, 91, 0.08);
    transition: transform .2s ease, box-shadow .2s ease; height: 100%;
}
.card:hover { transform: translateY(-4px); box-shadow: 0 14px 28px rgba(11, 42, 91, 0.15); }
.card h4 { color: #0B2A5B; margin: 0 0 .35rem 0; font-size: 1.05rem; }
.card p  { color: #5B6B82; margin: 0; font-size: .95rem; line-height: 1.5; }

.metric-card {
    background: #fff; border-radius: 18px; padding: 1rem 1.2rem;
    border-left: 5px solid #14A3A3;
    box-shadow: 0 6px 18px rgba(11, 42, 91, 0.08);
    transition: transform .2s ease, box-shadow .2s ease;
}
.metric-card:hover { transform: translateY(-4px); box-shadow: 0 14px 28px rgba(11, 42, 91, 0.15); }
.metric-card.orange { border-left-color: #FF8A3D; }
.metric-card.blue   { border-left-color: #1F5FBF; }
.metric-label { color: #5B6B82; font-size: .85rem; font-weight: 500; }
.metric-value { color: #0B2A5B; font-size: 1.55rem; font-weight: 800; margin: .1rem 0; }
.metric-sub   { color: #5B6B82; font-size: .8rem; }

/* ---------- Result card ---------- */
.result-card {
    background: linear-gradient(135deg, #0B2A5B 0%, #0F4C8A 60%, #14A3A3 100%);
    border-radius: 22px; padding: 1.8rem 2rem; color: #fff;
    box-shadow: 0 16px 34px rgba(11, 42, 91, 0.28);
    transition: transform .2s ease;
}
.result-card:hover { transform: translateY(-4px); }
.result-label { color: #BFE3F0; font-size: .95rem; font-weight: 500; }
.result-price { font-size: 3rem; font-weight: 800; margin: .2rem 0 .6rem 0; letter-spacing: -1px; }
.result-range {
    display: inline-block; background: #FF8A3D; color: #fff; font-weight: 600;
    border-radius: 999px; padding: .35rem 1rem; font-size: .95rem;
}
.result-note { color: #BFE3F0; font-size: .82rem; margin-top: .9rem; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E1E9F2; }
.side-title { color: #0B2A5B; font-weight: 800; font-size: 1.2rem; margin-bottom: .2rem; }
.side-sub   { color: #5B6B82; font-size: .85rem; margin-bottom: .8rem; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    width: 100%; border: none; border-radius: 14px; padding: .8rem 1rem;
    font-weight: 700; font-size: 1.05rem; color: #fff;
    background: linear-gradient(90deg, #FF8A3D, #FF6B1A);
    box-shadow: 0 8px 18px rgba(255, 107, 26, 0.35);
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button p, .stDownloadButton > button p { color: #fff; }
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 12px 24px rgba(255, 107, 26, 0.45); color: #fff;
}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #fff; border-radius: 12px; padding: .6rem 1.2rem; font-weight: 600;
    box-shadow: 0 2px 8px rgba(11, 42, 91, 0.06);
}
.stTabs [aria-selected="true"] { background: linear-gradient(90deg, #0F4C8A, #14A3A3); }
.stTabs [aria-selected="true"] p { color: #fff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- Charts look like cards ---------- */
div[data-testid="stPlotlyChart"] {
    background: #fff; border-radius: 18px; padding: 8px;
    box-shadow: 0 6px 18px rgba(11, 42, 91, 0.08);
}
h2, h3 { color: #0B2A5B; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 3. SMALL HELPER FUNCTIONS
# ----------------------------------------------------------------------------
def format_price(lakhs: float) -> str:
    """Show prices as '₹ 85.20 Lakhs' or '₹ 1.25 Crore' (1 Crore = 100 Lakhs)."""
    if lakhs >= 100:
        return f"₹ {lakhs / 100:,.2f} Crore"
    return f"₹ {lakhs:,.2f} Lakhs"


def metric_card(label: str, value: str, sub: str = "", color: str = "") -> str:
    """Return the HTML of one small KPI card."""
    return (
        f'<div class="metric-card {color}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div></div>'
    )


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply the same look (fonts, colours, margins) to every Plotly chart."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[BLUE, TEAL, ORANGE, "#7C93B8", "#0B2A5B"],
        margin=dict(l=20, r=20, t=55, b=20),
        height=height,
        title_font=dict(size=17, color=NAVY),
    )
    return fig


# ----------------------------------------------------------------------------
# 4. DATA LOADING  (cached so the CSV is read only once)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Read houses_data.csv. If it does not exist, create it automatically."""
    if not DATA_PATH.exists():
        generate_dataset().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


# ----------------------------------------------------------------------------
# 5. MODEL TRAINING  (cached so we train only once per session)
# ----------------------------------------------------------------------------
def build_pipeline(model) -> Pipeline:
    """
    Pipeline = preprocessing + model in ONE object.
      - StandardScaler  : puts numeric columns on the same scale (mean 0, std 1)
      - OneHotEncoder   : turns text categories into 0/1 columns
    Using a Pipeline means new user input gets the exact same preprocessing.
    """
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def get_feature_importance(pipe: Pipeline) -> pd.Series:
    """
    How much does each ORIGINAL feature matter?
    - Tree models give 'feature_importances_'
    - Linear Regression gives coefficients (we take the absolute value)
    One-hot columns (e.g. city_tier_Tier 1) are added back into one feature.
    """
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    model = pipe.named_steps["model"]
    values = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_)

    grouped: dict[str, float] = {}
    for name, value in zip(names, values):
        clean = name.split("__", 1)[1]  # remove the "num__" / "cat__" prefix
        for col in CATEGORICAL_FEATURES:
            if clean.startswith(col + "_"):
                clean = col
        grouped[clean] = grouped.get(clean, 0.0) + float(value)

    result = pd.Series(grouped)
    return (result / result.sum()).sort_values()


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame) -> dict:
    """Train all models, compare them, pick the best and save it to disk."""
    X = df[ALL_FEATURES]
    y = df[TARGET]

    # 80% data to learn from, 20% hidden data to test on
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42),
    }

    pipelines, predictions, rows = {}, {}, []
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        pipelines[name] = pipe
        predictions[name] = y_pred
        rows.append(
            {
                "Model": name,
                "R² (test)": r2_score(y_test, y_pred),
                "MAE (Lakhs)": mean_absolute_error(y_test, y_pred),
                "RMSE (Lakhs)": np.sqrt(mean_squared_error(y_test, y_pred)),
                "R² (train)": r2_score(y_train, pipe.predict(X_train)),
            }
        )

    results = pd.DataFrame(rows).sort_values("R² (test)", ascending=False).reset_index(drop=True)
    best_name = results.loc[0, "Model"]  # highest R² on the test set wins
    results["Best"] = np.where(results["Model"] == best_name, "✔ Best", "")

    # Save the best pipeline (preprocessing + model) so it can be reused later
    joblib.dump(
        {
            "model": pipelines[best_name],
            "model_name": best_name,
            "mae": float(results.loc[0, "MAE (Lakhs)"]),
            "features": ALL_FEATURES,
        },
        MODEL_PATH,
    )

    return {
        "results": results,
        "pipelines": pipelines,
        "predictions": predictions,
        "y_test": y_test.reset_index(drop=True),
        "best_name": best_name,
        "best_mae": float(results.loc[0, "MAE (Lakhs)"]),
        "importance": {n: get_feature_importance(p) for n, p in pipelines.items()},
    }


# ----------------------------------------------------------------------------
# 6. INPUT VALIDATION  (friendly messages instead of crashes)
# ----------------------------------------------------------------------------
def validate_inputs(area, bedrooms, bathrooms, balcony, floor) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block the prediction, warnings do not."""
    errors, warnings = [], []

    if area / bedrooms < 250:
        errors.append(
            f"{bedrooms} bedroom(s) in only {area:,} sq.ft looks too tight. "
            "Increase the area or reduce the bedrooms."
        )
    if bathrooms > bedrooms + 2:
        errors.append("Bathrooms look too many for this number of bedrooms. Please reduce them.")
    if balcony > bedrooms:
        warnings.append("Balconies are more than bedrooms, which is unusual. The estimate may be less reliable.")
    if not (TRAIN_AREA_RANGE[0] <= area <= TRAIN_AREA_RANGE[1]):
        warnings.append(
            f"Area is outside the range the model has seen ({TRAIN_AREA_RANGE[0]}-{TRAIN_AREA_RANGE[1]} sq.ft). "
            "Treat the estimate with extra caution."
        )
    if floor > 25:
        warnings.append("Very high floors are rare in the data, so the estimate may be less reliable.")
    return errors, warnings


# ----------------------------------------------------------------------------
# 7. GAUGE CHART  (where does this price sit in the market?)
# ----------------------------------------------------------------------------
def price_gauge(predicted: float, prices: pd.Series) -> go.Figure:
    q25, q50, q75, q95 = np.percentile(prices, [25, 50, 75, 95])
    axis_max = max(q95 * 1.15, predicted * 1.1)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=predicted,
            number={"suffix": " L", "valueformat": ",.1f", "font": {"size": 34, "color": NAVY}},
            delta={"reference": q50, "valueformat": ",.1f", "suffix": " L vs median"},
            title={"text": "Position in the market", "font": {"size": 16, "color": NAVY}},
            gauge={
                "axis": {"range": [0, axis_max], "tickcolor": SLATE},
                "bar": {"color": ORANGE, "thickness": 0.35},
                "steps": [
                    {"range": [0, q25], "color": "#DCEFF1"},
                    {"range": [q25, q50], "color": "#B3DEE1"},
                    {"range": [q50, q75], "color": "#7CC8CD"},
                    {"range": [q75, axis_max], "color": "#3AABB3"},
                ],
                "threshold": {"line": {"color": NAVY, "width": 4}, "thickness": 0.8, "value": q50},
            },
        )
    )
    return style_fig(fig, height=340)


# ----------------------------------------------------------------------------
# 8. LOAD DATA + TRAIN MODELS  (with a spinner and error handling)
# ----------------------------------------------------------------------------
try:
    df = load_data()
except Exception as exc:  # e.g. corrupted CSV
    st.error(f"Could not load the dataset: {exc}. Run `python generate_data.py` to recreate it.")
    st.stop()

missing_cols = [c for c in ALL_FEATURES + [TARGET] if c not in df.columns]
if missing_cols:
    st.error(f"The dataset is missing these columns: {', '.join(missing_cols)}.")
    st.stop()

try:
    with st.spinner("Training models on first launch, this takes a few seconds..."):
        bundle = train_models(df)
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()

best_name = bundle["best_name"]
best_model = bundle["pipelines"][best_name]
best_mae = bundle["best_mae"]
best_r2 = float(bundle["results"].loc[0, "R² (test)"])

# ----------------------------------------------------------------------------
# 9. HERO HEADER
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-title">House Price Prediction System</div>
        <div class="hero-sub">Describe a property and get an instant, data-driven price estimate
        from a machine learning model trained on {len(df):,} listings.</div>
        <span class="hero-pill">Best model: {best_name}</span>
        <span class="hero-pill">R² {best_r2:.3f}</span>
        <span class="hero-pill">Avg. error ± {format_price(best_mae)}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 10. SIDEBAR  (all the house features + Estimate button)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">Property details</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-sub">Fill in the features, then press Estimate.</div>', unsafe_allow_html=True)

    area_sqft = st.number_input("Area (sq.ft)", min_value=300, max_value=6000, value=1200, step=50)
    bedrooms = st.slider("Bedrooms", 1, 5, 2)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
    balcony = st.slider("Balconies", 0, 3, 1)
    age = st.slider("Age of property (years)", 0, 35, 5)
    floor_number = st.number_input("Floor number (0 = ground)", min_value=0, max_value=30, value=4, step=1)
    distance = st.slider("Distance to city centre (km)", 0.5, 40.0, 8.0, step=0.5)

    city_tier = st.selectbox("City tier", ["Tier 1", "Tier 2", "Tier 3"], help="Tier 1 = metro cities, Tier 3 = smaller towns")
    furnishing = st.selectbox("Furnishing", ["Unfurnished", "Semi-Furnished", "Furnished"], index=1)
    parking_label = st.selectbox("Parking available?", ["Yes", "No"])

    estimate_clicked = st.button("Estimate Price")

# ----------------------------------------------------------------------------
# 11. HANDLE THE BUTTON CLICK  (validate -> predict -> store in session_state)
# ----------------------------------------------------------------------------
if estimate_clicked:
    errors, warnings = validate_inputs(area_sqft, bedrooms, bathrooms, balcony, floor_number)
    if errors:
        st.session_state["prediction"] = None
        st.session_state["messages"] = {"errors": errors, "warnings": []}
    else:
        with st.spinner("Estimating price..."):
            time.sleep(0.4)  # tiny pause so the spinner is visible
            user_row = pd.DataFrame(
                [
                    {
                        "area_sqft": area_sqft,
                        "bedrooms": bedrooms,
                        "bathrooms": bathrooms,
                        "balcony": balcony,
                        "age_of_property_years": age,
                        "floor_number": floor_number,
                        "parking": 1 if parking_label == "Yes" else 0,
                        "distance_to_city_center_km": distance,
                        "furnishing": furnishing,
                        "city_tier": city_tier,
                    }
                ]
            )[ALL_FEATURES]
            try:
                predicted = max(float(best_model.predict(user_row)[0]), 1.0)
                st.session_state["prediction"] = {
                    "price": predicted,
                    "low": max(predicted - best_mae, 1.0),
                    "high": predicted + best_mae,
                    "inputs": user_row.iloc[0].to_dict(),
                }
                st.session_state["messages"] = {"errors": [], "warnings": warnings}
            except Exception as exc:
                st.session_state["prediction"] = None
                st.session_state["messages"] = {"errors": [f"Prediction failed: {exc}"], "warnings": []}

# ----------------------------------------------------------------------------
# 12. TABS
# ----------------------------------------------------------------------------
tab_predict, tab_insights, tab_market, tab_data, tab_about = st.tabs(
    ["Predict", "Model Insights", "Market Explorer", "Dataset", "About"]
)

# ======================= TAB 1: PREDICT =======================
with tab_predict:
    messages = st.session_state.get("messages", {"errors": [], "warnings": []})
    for msg in messages["errors"]:
        st.error(msg)
    for msg in messages["warnings"]:
        st.warning(msg)

    result = st.session_state.get("prediction")

    if result is None:
        # Welcome screen (shown before the first prediction)
        st.markdown("### Get your estimate in three steps")
        c1, c2, c3 = st.columns(3)
        c1.markdown('<div class="card"><h4>1. Enter details</h4><p>Use the sidebar to set the area, rooms, age, location and furnishing.</p></div>', unsafe_allow_html=True)
        c2.markdown('<div class="card"><h4>2. Press Estimate</h4><p>The best-performing model is applied to your inputs instantly.</p></div>', unsafe_allow_html=True)
        c3.markdown('<div class="card"><h4>3. Read the result</h4><p>See the price, the likely range and how it compares with the market.</p></div>', unsafe_allow_html=True)

        st.markdown("### Dataset at a glance")
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(metric_card("Listings", f"{len(df):,}", "rows used for training"), unsafe_allow_html=True)
        k2.markdown(metric_card("Median price", format_price(df[TARGET].median()), "across all cities", "blue"), unsafe_allow_html=True)
        k3.markdown(metric_card("Average area", f"{df['area_sqft'].mean():,.0f} sq.ft", "per property", "orange"), unsafe_allow_html=True)
        k4.markdown(metric_card("Model accuracy", f"R² {best_r2:.2f}", best_name), unsafe_allow_html=True)
    else:
        price, low, high = result["price"], result["low"], result["high"]
        inputs = result["inputs"]
        sqft_price = price * 100_000 / inputs["area_sqft"]

        # Dataset comparison numbers
        tier_df = df[df["city_tier"] == inputs["city_tier"]]
        tier_sqft_avg = (tier_df[TARGET] * 100_000 / tier_df["area_sqft"]).mean()
        diff_pct = (sqft_price / tier_sqft_avg - 1) * 100
        percentile = (df[TARGET] < price).mean() * 100

        left, right = st.columns([1.1, 1])
        with left:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Estimated market price</div>
                    <div class="result-price">{format_price(price)}</div>
                    <span class="result-range">Likely range: {format_price(low)} to {format_price(high)}</span>
                    <div class="result-note">Range = prediction ± average model error ({format_price(best_mae)}).
                    Model used: {best_name}.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            st.plotly_chart(price_gauge(price, df[TARGET]))

        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(metric_card("Price per sq.ft", f"₹ {sqft_price:,.0f}", f"{inputs['area_sqft']:,.0f} sq.ft property"), unsafe_allow_html=True)
        m2.markdown(
            metric_card(
                f"vs {inputs['city_tier']} average",
                f"{diff_pct:+.1f}%",
                f"avg ₹ {tier_sqft_avg:,.0f} per sq.ft",
                "orange",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(metric_card("Market percentile", f"{percentile:.0f}th", "costlier than this share of listings", "blue"), unsafe_allow_html=True)
        m4.markdown(metric_card("Model R²", f"{best_r2:.3f}", "accuracy on unseen test data"), unsafe_allow_html=True)

        with st.expander("View the inputs used for this estimate"):
            shown = pd.DataFrame([inputs]).T.reset_index()
            shown.columns = ["Feature", "Value"]
            shown["Value"] = shown["Value"].astype(str)
            st.dataframe(shown, hide_index=True)

# ======================= TAB 2: MODEL INSIGHTS =======================
with tab_insights:
    st.markdown("### Model comparison")
    st.caption("All models were trained on 80% of the data and evaluated on the remaining 20% (unseen test set).")

    table = bundle["results"].copy()
    for col in ["R² (test)", "R² (train)", "MAE (Lakhs)", "RMSE (Lakhs)"]:
        table[col] = table[col].round(3)
    st.dataframe(table, hide_index=True)

    cmp_long = bundle["results"].melt(id_vars="Model", value_vars=["MAE (Lakhs)", "RMSE (Lakhs)"], var_name="Metric", value_name="Error (Lakhs)")
    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.bar(bundle["results"], x="Model", y="R² (test)", text=bundle["results"]["R² (test)"].round(3), title="R² score (higher is better)", color_discrete_sequence=[TEAL])
        fig.update_traces(textposition="outside")
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(style_fig(fig, 360))
    with col_b:
        fig = px.bar(cmp_long, x="Model", y="Error (Lakhs)", color="Metric", barmode="group", title="MAE and RMSE (lower is better)", color_discrete_sequence=[BLUE, ORANGE])
        st.plotly_chart(style_fig(fig, 360))

    st.markdown("### Inspect a model")
    chosen = st.selectbox("Choose a model", list(bundle["pipelines"].keys()), index=list(bundle["pipelines"].keys()).index(best_name))

    y_test = bundle["y_test"]
    y_pred = bundle["predictions"][chosen]
    residuals = y_test - y_pred

    col_c, col_d = st.columns(2)
    with col_c:
        imp = bundle["importance"][chosen]
        fig = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation="h", marker_color=TEAL))
        fig.update_layout(title=f"Feature importance: {chosen}", xaxis_title="Importance (%)")
        st.plotly_chart(style_fig(fig, 420))
    with col_d:
        lim = [0, float(max(y_test.max(), y_pred.max()))]
        fig = px.scatter(x=y_test, y=y_pred, opacity=0.6, labels={"x": "Actual price (Lakhs)", "y": "Predicted price (Lakhs)"}, title=f"Actual vs predicted: {chosen}", color_discrete_sequence=[BLUE])
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect prediction", line=dict(color=ORANGE, dash="dash")))
        st.plotly_chart(style_fig(fig, 420))

    col_e, col_f = st.columns(2)
    with col_e:
        fig = px.scatter(x=y_pred, y=residuals, opacity=0.6, labels={"x": "Predicted price (Lakhs)", "y": "Residual (actual - predicted)"}, title="Residual plot", color_discrete_sequence=[TEAL])
        fig.add_hline(y=0, line_dash="dash", line_color=ORANGE)
        st.plotly_chart(style_fig(fig, 380))
    with col_f:
        fig = px.histogram(residuals, nbins=40, labels={"value": "Residual (Lakhs)"}, title="Distribution of residuals", color_discrete_sequence=[BLUE])
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 380))

    st.info("A good model has residuals scattered randomly around zero with no clear pattern. "
            "Large residuals usually come from the outliers we added to the dataset.")

# ======================= TAB 3: MARKET EXPLORER =======================
with tab_market:
    st.markdown("### Explore the housing market")

    f1, f2 = st.columns([2, 1])
    tiers_selected = f1.multiselect("City tier", ["Tier 1", "Tier 2", "Tier 3"], default=["Tier 1", "Tier 2", "Tier 3"])
    furn_selected = f2.multiselect("Furnishing", ["Unfurnished", "Semi-Furnished", "Furnished"], default=["Unfurnished", "Semi-Furnished", "Furnished"])

    view = df[df["city_tier"].isin(tiers_selected) & df["furnishing"].isin(furn_selected)]

    if view.empty:
        st.warning("No houses match these filters. Select at least one option in each filter.")
    else:
        row1_a, row1_b = st.columns(2)
        with row1_a:
            fig = px.scatter(
                view, x="area_sqft", y=TARGET, color="city_tier", opacity=0.65,
                hover_data=["bedrooms", "age_of_property_years", "furnishing"],
                labels={"area_sqft": "Area (sq.ft)", TARGET: "Price (Lakhs)", "city_tier": "City tier"},
                title="Price vs area",
                color_discrete_map={"Tier 1": NAVY, "Tier 2": TEAL, "Tier 3": ORANGE},
            )
            st.plotly_chart(style_fig(fig, 420))
        with row1_b:
            avg_tier = view.groupby("city_tier", as_index=False)[TARGET].mean().round(1)
            fig = px.bar(
                avg_tier, x="city_tier", y=TARGET, text=TARGET, color="city_tier",
                labels={"city_tier": "City tier", TARGET: "Average price (Lakhs)"},
                title="Average price by city tier",
                color_discrete_map={"Tier 1": NAVY, "Tier 2": TEAL, "Tier 3": ORANGE},
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, 420))

        row2_a, row2_b = st.columns(2)
        with row2_a:
            fig = px.histogram(view, x=TARGET, nbins=50, labels={TARGET: "Price (Lakhs)"}, title="Price distribution", color_discrete_sequence=[BLUE])
            fig.update_layout(yaxis_title="Number of houses")
            st.plotly_chart(style_fig(fig, 420))
        with row2_b:
            corr = view[NUMERIC_FEATURES + [TARGET]].corr().round(2)
            fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale=[[0, ORANGE], [0.5, "#FFFFFF"], [1, NAVY]], zmin=-1, zmax=1, title="Correlation heatmap")
            fig.update_layout(coloraxis_colorbar=dict(title="r"))
            st.plotly_chart(style_fig(fig, 420))

# ======================= TAB 4: DATASET =======================
with tab_data:
    st.markdown("### Dataset preview")
    search = st.text_input("Search in the dataset", placeholder="Type e.g. Tier 1, Furnished, 1200 ...")

    shown_df = df
    if search.strip():
        mask = df.astype(str).apply(lambda col: col.str.contains(search.strip(), case=False, regex=False)).any(axis=1)
        shown_df = df[mask]

    st.caption(f"Showing {len(shown_df):,} of {len(df):,} rows")
    if shown_df.empty:
        st.info("No rows match your search. Try a different keyword.")
    else:
        st.dataframe(shown_df, hide_index=True, height=420)

    st.download_button(
        "Download dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="houses_data.csv",
        mime="text/csv",
    )

    with st.expander("Summary statistics"):
        st.dataframe(df.describe().round(2))

# ======================= TAB 5: ABOUT =======================
with tab_about:
    st.markdown("### About this project")
    a1, a2 = st.columns(2)
    a1.markdown(
        """
        <div class="card"><h4>What it does</h4>
        <p>Predicts the price of a residential property (in ₹ Lakhs) from features such as area,
        bedrooms, city tier, age, furnishing and distance from the city centre. It also shows how
        accurate the prediction is likely to be.</p></div>
        """,
        unsafe_allow_html=True,
    )
    a2.markdown(
        """
        <div class="card"><h4>How it works</h4>
        <p>A scikit-learn Pipeline scales numeric features and one-hot encodes categories. Three
        regressors are trained and compared on R², MAE and RMSE. The best one is saved with joblib
        and used for every prediction.</p></div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    a3, a4 = st.columns(2)
    a3.markdown(
        """
        <div class="card"><h4>Tech stack</h4>
        <p>Python, pandas, NumPy, scikit-learn, joblib, Plotly and Streamlit.</p></div>
        """,
        unsafe_allow_html=True,
    )
    a4.markdown(
        """
        <div class="card"><h4>Please note</h4>
        <p>The dataset is synthetic and created for learning. Estimates are for demonstration and
        should not be used for real property decisions.</p></div>
        """,
        unsafe_allow_html=True,
    )
