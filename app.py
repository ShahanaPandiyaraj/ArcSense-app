import joblib
import pandas as pd
import streamlit as st

from features import FEATURES, sequence_features

PRESETS = {  # magnitudes (V) for phases R, Y, B
    "Healthy line": (230, 230, 230),
    "Broken R phase": (40, 230, 230),
    "Voltage sag": (190, 190, 190),
    "Unbalanced load": (205, 230, 230),
}


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def apply_preset():
    for name, value in zip("RYB", PRESETS[st.session_state.preset]):
        st.session_state[f"mag_{name}"] = value
    for name, value in zip("RYB", (0, -120, 120)):
        st.session_state[f"ang_{name}"] = value


st.title("ArcSense: has the LT line broken?")
st.write("An educational Random Forest model trained on simulated three-phase voltages.")

if "preset" not in st.session_state:
    st.session_state.preset = "Healthy line"
    apply_preset()
st.selectbox("Start from a scenario", list(PRESETS), key="preset", on_change=apply_preset)

mags, angles = [], []
for col, name in zip(st.columns(3), "RYB"):
    mags.append(col.slider(f"{name} voltage (V)", 0, 260, key=f"mag_{name}"))
    angles.append(col.slider(f"{name} angle (°)", -180, 180, key=f"ang_{name}"))

if st.button("Predict", type="primary"):
    if max(mags) < 50:
        st.warning("All three phases are nearly dead. That is a supply outage, which this model "
                   "does not cover. Raise at least one voltage to 50 V or more.")
        st.stop()
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Run train.py first.")
        st.stop()
    row = pd.DataFrame([sequence_features(mags, angles)], columns=FEATURES)
    chance = model.predict_proba(row)[0][1]
    st.metric("Estimated probability of a line break", f"{chance:.0%}")
    st.write(f"V2/V1: {row.v2_ratio[0]:.3f}, V0/V1: {row.v0_ratio[0]:.3f}")

st.caption("A learning exercise on simulated data. It is not field-validated and must not be "
           "used for safety decisions.")
