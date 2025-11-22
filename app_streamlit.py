# app_streamlit.py
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# files (must match saved names)
MODEL_FILE = "willing_join_model.h5"
GENDER_LE_PATH = "gender_label_encoder.pkl"
GEO_OHE_PATH = "geography_ohe.pkl"
SCALER_PATH = "scaler.pkl"

st.title("Bank Customer — Willing to Join Prediction")

# Load model & preprocessors once
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_FILE)
    gender_le = pickle.load(open(GENDER_LE_PATH, "rb"))
    geo_ohe = pickle.load(open(GEO_OHE_PATH, "rb"))
    scaler = pickle.load(open(SCALER_PATH, "rb"))
    return model, gender_le, geo_ohe, scaler

try:
    model, gender_le, geo_ohe, scaler = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Make sure model and pickle files are in the same folder.")
    st.stop()

# UI inputs (pick geography options from saved OHE)
geos = list(geo_ohe.categories_[0])
geography = st.selectbox("Geography", geos)
gender = st.selectbox("Gender", list(gender_le.classes_))
credit_score = st.slider("Credit Score", 300, 900, 650)
age = st.slider("Age", 18, 85, 30)
tenure = st.slider("Tenure (years)", 0, 10, 2)
balance = st.number_input("Balance (INR)", min_value=0.0, value=10000.0)
num_of_products = st.selectbox("Number of Products", [1,2,3,4])
has_cr_card = st.selectbox("Has Credit Card", [0,1])
is_active = st.selectbox("Is Active Member", [0,1])
estimated_salary = st.number_input("Estimated Salary (INR)", min_value=0.0, value=50000.0)

if st.button("Predict Willingness to Join"):
    # prepare input dataframe
    df_in = pd.DataFrame([{
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': estimated_salary
    }])
    # encode gender
    df_in['Gender_enc'] = gender_le.transform(df_in['Gender'])
    # one-hot geography
    geo_arr = geo_ohe.transform(df_in[['Geography']])
    geo_cols = geo_ohe.get_feature_names_out(['Geography'])
    geo_df = pd.DataFrame(geo_arr, columns=geo_cols)
    # combine
    X = pd.concat([df_in[['CreditScore','Age','Tenure','Balance','NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary','Gender_enc']].reset_index(drop=True), geo_df.reset_index(drop=True)], axis=1)
    X_scaled = scaler.transform(X)
    pred_prob = model.predict(X_scaled)[0][0]
    pred_class = int(pred_prob > 0.5)
    st.metric("Probability (join)", f"{pred_prob:.4f}")
    st.write("Predicted Class:", "Yes, will join" if pred_class==1 else "No, will not join")

