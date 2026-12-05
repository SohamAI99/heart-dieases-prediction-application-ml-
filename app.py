import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("heart_scaler.pkl")
    expected_columns = joblib.load("heart_columns.pkl")
    return model, scaler, expected_columns


st.title("❤️ Heart Disease Risk Prediction")
st.caption("Enter clinical measurements below to estimate heart disease risk.")

try:
    model, scaler, expected_columns = load_artifacts()
except Exception as exc:
    st.error(
        f"Could not load model files (`knn_heart_model.pkl`, `heart_scaler.pkl`, `heart_columns.pkl`). Error: {exc}"
    )
    st.stop()

# Friendly labels mapped to exact training categories
chest_pain_options = {
    "ASY": "Asymptomatic (ASY)",
    "NAP": "Non-Anginal Pain (NAP)",
    "ATA": "Atypical Angina (ATA)",
    "TA": "Typical Angina (TA)",
}
resting_ecg_options = {
    "Normal": "Normal",
    "ST": "ST-T Wave Abnormality (ST)",
    "LVH": "Left Ventricular Hypertrophy (LVH)",
}
angina_options = {
    "N": "No (N)",
    "Y": "Yes (Y)",
}
st_slope_options = {
    "Up": "Upsloping (Up)",
    "Flat": "Flat",
    "Down": "Downsloping (Down)",
}
sex_options = {
    "M": "Male (M)",
    "F": "Female (F)",
}
fasting_bs_options = {
    0: "0 — Normal (120 mg/dL or less)",
    1: "1 — Elevated (greater than 120 mg/dL)",
}

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Patient & Vitals")
        age = st.slider("Age (years)", min_value=18, max_value=100, value=40)
        sex = st.selectbox(
            "Sex",
            options=list(sex_options.keys()),
            format_func=lambda k: sex_options[k],
        )
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=200,
            value=120,
            step=1,
        )
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200,
            step=1,
        )
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar",
            options=list(fasting_bs_options.keys()),
            format_func=lambda k: fasting_bs_options[k],
        )

    with col2:
        st.subheader("Cardiac Indicators")
        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=list(chest_pain_options.keys()),
            format_func=lambda k: chest_pain_options[k],
        )
        resting_ecg = st.selectbox(
            "Resting ECG",
            options=list(resting_ecg_options.keys()),
            format_func=lambda k: resting_ecg_options[k],
        )
        max_hr = st.slider(
            "Max Heart Rate (bpm)", min_value=60, max_value=220, value=150
        )
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            options=list(angina_options.keys()),
            format_func=lambda k: angina_options[k],
        )
        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            min_value=0.0,
            max_value=6.0,
            value=1.0,
            step=0.1,
        )
        st_slope = st.selectbox(
            "ST Slope",
            options=list(st_slope_options.keys()),
            format_func=lambda k: st_slope_options[k],
        )

    submitted = st.form_submit_button("Predict Risk", type="primary")

if submitted:
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        f"Sex_{sex}": 1,
        f"ChestPainType_{chest_pain}": 1,
        f"RestingECG_{resting_ecg}": 1,
        f"ExerciseAngina_{exercise_angina}": 1,
        f"ST_Slope_{st_slope}": 1,
    }

    input_df = pd.DataFrame([raw_input]).reindex(
        columns=expected_columns, fill_value=0
    )

    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        proba = (
            model.predict_proba(scaled_input)[0]
            if hasattr(model, "predict_proba")
            else None
        )
    except Exception as exc:
        st.error(f"Prediction failed. Check that input features match training: {exc}")
        st.stop()

    st.divider()
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    if proba is not None and len(proba) == 2:
        st.metric("Estimated High-Risk Probability", f"{proba[1] * 100:.1f}%")

    with st.expander("View processed model input"):
        st.dataframe(input_df, use_container_width=True)

    st.caption(
        "Note: This tool displays machine learning model output for educational/demonstration purposes and is not medical advice."
    )