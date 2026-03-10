import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import loadmat

st.set_page_config(
    page_title="Polymeric Photocatalyst Degradation Predictor",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "XGBPSOModel_success_seed26.pkl")
data_path = os.path.join(BASE_DIR, "XGBpso_Results_success_seed26.mat")

feature_names = [
    "Mw",
    "TPSA",
    "HBDCt",
    "HBAC",
    "MM",
    "FC",
    "BE",
    "BET",
    "PSD",
    "PV",
    "Photocatalyst Dosage",
    "Pollutant Dosage",
    "pH",
    "Light",
    "t"
]

display_labels = {
    "Mw": "Molecular Weight (g/mol)",
    "TPSA": "Topological Polar Surface Area (Å²)",
    "HBDCt": "Hydrogen Bond Donor Count",
    "HBAC": "Hydrogen Bond Acceptor Count",
    "MM": "Monoisotopic Mass",
    "FC": "Formal Charge",
    "BE": "Bandgap Energy (eV)",
    "BET": "BET Specific Surface Area (m²/g)",
    "PSD": "Pore Size Diameter (nm)",
    "PV": "Pore Volume (cm³/g)",
    "Photocatalyst Dosage": "Photocatalyst Dosage (g/L)",
    "Pollutant Dosage": "Pollutant Dosage (mg/L)",
    "pH": "Solution pH",
    "Light": "Light Source (1 = Visible light, 2 = UV)",
    "t": "Reaction Time (min)"
}

@st.cache_resource
def load_model():
    return joblib.load(model_path)

@st.cache_data
def load_reference_data():
    data = loadmat(data_path)
    return pd.DataFrame(data["AllInputs"], columns=feature_names)

model = load_model()
X_ref = load_reference_data()

def get_bounds_and_default(col):
    vals = X_ref[col].astype(float)
    return float(vals.min()), float(vals.max()), float(vals.median())

st.sidebar.title("Model Information")
st.sidebar.write("Model: XGBoost + PSO")
st.sidebar.write("Output: Predicted degradation (%)")
st.sidebar.write("Inputs:")
for f in feature_names:
    st.sidebar.write(f"- {display_labels[f]}")

st.title("XGB-PSO Predictor for Pollutant Degradation by Polymeric Photocatalysts")
st.write("Enter the inputs and click the button to predict degradation.")

col1, col2 = st.columns(2)
user_input = {}

left_feats = feature_names[:8]
right_feats = feature_names[8:]

with col1:
    for feat in left_feats:
        mn, mx, default = get_bounds_and_default(feat)
        user_input[feat] = st.number_input(
            display_labels[feat],
            value=default,
            step=(mx - mn) / 100 if mx > mn else 0.1,
            format="%.6f"
        )

with col2:
    for feat in right_feats:
        mn, mx, default = get_bounds_and_default(feat)
        user_input[feat] = st.number_input(
            display_labels[feat],
            value=default,
            step=(mx - mn) / 100 if mx > mn else 0.1,
            format="%.6f"
        )

if st.button("Predict Degradation (%)"):
    input_df = pd.DataFrame([[user_input[f] for f in feature_names]], columns=feature_names)
    pred = model.predict(input_df)[0]
    st.success(f"Predicted Degradation: {pred:.4f} %")
    st.dataframe(input_df, use_container_width=True)