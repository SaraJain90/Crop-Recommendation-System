"""
Crop Recommendation System - Streamlit App
An AI agent that recommends the optimal crop based on soil and climate conditions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt


@st.cache_resource
def load_models():
    with open("trained_models.pkl", "rb") as f:
        return pickle.load(f)

data = load_models()
models = data["models"]
scaler = data["scaler"]
features = data["features"]
results = data["results"]

st.set_page_config(page_title="Crop Recommendation Agent", page_icon="🌾", layout="wide")

st.title("🌾 Crop Recommendation Agent")
st.markdown("""
An AI agent that recommends the **best crop to grow** based on soil composition 
and climate conditions — supporting SDG 2 (Zero Hunger) by helping farmers make 
data-driven decisions for better yield and food security.
""")


st.sidebar.header("Enter Soil & Climate Conditions")

N = st.sidebar.slider("Nitrogen (N) - kg/ha", 0, 140, 50)
P = st.sidebar.slider("Phosphorus (P) - kg/ha", 0, 145, 50)
K = st.sidebar.slider("Potassium (K) - kg/ha", 0, 205, 50)
temperature = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 60.0)
ph = st.sidebar.slider("Soil pH", 0.0, 14.0, 6.5)
rainfall = st.sidebar.slider("Rainfall (mm)", 0.0, 300.0, 100.0)

model_choice = st.sidebar.selectbox(
    "Choose Model for Prediction",
    list(models.keys()),
    index=list(models.keys()).index("Random Forest")
)

input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=features)

st.header("Recommendation")

model = models[model_choice]

if model_choice in ["KNN", "SVM"]:
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probs = model.predict_proba(input_scaled)[0]
else:
    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]

col1, col2 = st.columns([1, 2])

with col1:
    st.success(f"### 🌱 Recommended Crop: **{prediction.upper()}**")
    st.caption(f"Model used: {model_choice}")

with col2:
    prob_series = pd.Series(probs, index=model.classes_).sort_values(ascending=False).head(5)
    fig, ax = plt.subplots(figsize=(6, 3))
    prob_series.plot(kind='barh', color='seagreen', ax=ax)
    ax.set_xlabel("Confidence")
    ax.set_title("Top 5 Predictions")
    ax.invert_yaxis()
    st.pyplot(fig)

st.header("Model Comparison")

results_df = pd.DataFrame(results).T.sort_values("accuracy", ascending=False)
results_df.columns = ["Accuracy", "F1 Score (macro)"]

col3, col4 = st.columns([1, 1])

with col3:
    st.dataframe(results_df.style.format("{:.4f}"))

with col4:
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    results_df.plot(kind='bar', ax=ax2)
    ax2.set_ylim(0.9, 1.0)
    ax2.set_title("Accuracy & F1 by Model")
    ax2.tick_params(axis='x', rotation=20)
    st.pyplot(fig2)


st.header("🌟 What Drives the Recommendation? (Random Forest Feature Importance)")

rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)

fig3, ax3 = plt.subplots(figsize=(8, 4))
importances.plot(kind='barh', color='teal', ax=ax3)
ax3.invert_yaxis()
ax3.set_title("Feature Importance")
st.pyplot(fig3)

st.markdown("""
**Insight:** Rainfall, humidity, and potassium levels tend to be the strongest 
indicators of which crop will thrive — useful information for agricultural 
extension programs deciding what guidance to prioritize for farmers.
""")

st.markdown("---")
st.caption("Built with scikit-learn & Streamlit | Dataset: Crop Recommendation Dataset (Kaggle)")
