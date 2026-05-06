import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="AeroCast AI", page_icon="✈️", layout="centered")

# Custom CSS
st.markdown("""
<style>
h1 {text-align:center; color:#4CAF50;}
.stButton>button {
    background-color:#4CAF50;
    color:white;
    border-radius:8px;
    height:3em;
    width:100%;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("best_model_country.pkl")

# Title
st.title("✈️ AeroCast AI")
st.markdown("### Aviation Demand Forecasting & Staffing Intelligence")

st.divider()

# --- Dropdown mappings (simple demo mappings) ---
country_map = {
    "Spain": 1,
    "France": 2,
    "USA": 3,
    "India": 4,
    "UAE": 5
}

region_map = {
    "Europe": 1,
    "North America": 2,
    "Asia": 3,
    "Middle East": 4
}

# Inputs
col1, col2 = st.columns(2)

with col1:
    country = st.selectbox("🌍 Select Country", list(country_map.keys()))
    area = st.selectbox("🗺️ Select Region", list(region_map.keys()))
    quarter = st.slider("📅 Quarter", 1, 4, 1)

with col2:
    lag_visits = st.number_input("📊 Last Year Visits", value=100000)
    lag_spend = st.number_input("💰 Last Year Spend (£m)", value=1000)
    year_trend = st.slider("📈 Year Trend", 0, 6, 3)

st.divider()

# Convert to encoded values
country_enc = country_map[country]
area_enc = region_map[area]

# Seasonality
q_sin = np.sin(2 * np.pi * quarter / 4)
q_cos = np.cos(2 * np.pi * quarter / 4)

# Prediction
if st.button("🚀 Generate Forecast"):

    is_Q2 = 1 if quarter == 2 else 0
    is_Q3 = 1 if quarter == 3 else 0
    is_Q4 = 1 if quarter == 4 else 0

    input_dict = {
        'country_enc': country_enc,
        'area_enc': area_enc,
        'quarter': quarter,
        'q_sin': q_sin,
        'q_cos': q_cos,
        'lag_visits_1yr': lag_visits,
        'lag_spend_1yr': lag_spend,
        'year_trend': year_trend,
        'is_Q2': is_Q2,
        'is_Q3': is_Q3,
        'is_Q4': is_Q4
    }

    input_data = pd.DataFrame([input_dict])
    input_data = input_data[model.feature_names_in_]

    prediction = model.predict(input_data)[0]

    # Staffing logic
    if prediction >= lag_visits * 1.10:
        level = "HIGH 🔴"
    elif prediction <= lag_visits * 0.85:
        level = "LOW 🟡"
    else:
        level = "MEDIUM 🟢"

    # --- Metrics ---
    st.subheader("📊 Forecast Results")
    c1, c2 = st.columns(2)

    with c1:
        st.metric("Predicted Visits", f"{int(prediction):,}")

    with c2:
        st.metric("Staffing Level", level)

    # --- Chart ---
    st.subheader("📈 Demand Comparison")

    df_plot = pd.DataFrame({
        "Type": ["Last Year", "Predicted"],
        "Visits": [lag_visits, prediction]
    })

    fig, ax = plt.subplots()
    ax.bar(df_plot["Type"], df_plot["Visits"])
    st.pyplot(fig)

    # --- Download option ---
    result_df = pd.DataFrame({
        "Country": [country],
        "Region": [area],
        "Predicted_Visits": [int(prediction)],
        "Staffing_Level": [level]
    })

    st.download_button(
        "📥 Download Results",
        result_df.to_csv(index=False),
        file_name="forecast_results.csv"
    )

# Footer
st.divider()
st.caption("Model: XGBoost | Data: ONS IPS")
st.caption("Deployed using Streamlit for decision support")