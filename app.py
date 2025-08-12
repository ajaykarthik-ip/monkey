import streamlit as st
import joblib
import numpy as np

# Load model and label encoder
model = joblib.load("monkey_activity_model.pkl")
label_encoder = joblib.load("activity_label_encoder.pkl")

st.title("🐒 Monkey Heart Rate Activity Classifier")
st.write("Predict monkey activity level from iPPG and heart rate data.")

# Input fields
red_intensity = st.number_input("Red Intensity", min_value=0.0, step=0.01)
green_intensity = st.number_input("Green Intensity", min_value=0.0, step=0.01)
blue_intensity = st.number_input("Blue Intensity", min_value=0.0, step=0.01)
ippg_signal = st.number_input("iPPG Signal", min_value=0.0, step=0.000001, format="%.6f")
pulse_rate_ippg = st.number_input("Pulse Rate iPPG (BPM)", min_value=0.0, step=0.1)
pulse_rate_ref = st.number_input("Pulse Rate Reference (BPM)", min_value=0.0, step=0.1)

# Predict button
if st.button("Predict Activity Level"):
    features = np.array([[red_intensity, green_intensity, blue_intensity,
                          ippg_signal, pulse_rate_ippg, pulse_rate_ref]])
    
    prediction = model.predict(features)
    predicted_label = label_encoder.inverse_transform(prediction)[0]
    
    st.success(f"Predicted Activity Level: **{predicted_label}**")
