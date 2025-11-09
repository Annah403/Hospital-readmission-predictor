# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import lightgbm as lgb
import joblib

st.set_page_config(page_title="Hospital Readmission Predictor", page_icon="🏥", layout="centered")
st.title("🏥 Hospital Readmission Risk Predictor")
st.write("Predict the probability of a patient being readmitted within 30 days of discharge.")

# ----------------------------
# Step 1: Generate synthetic patient data
# ----------------------------
@st.cache_data
def generate_synthetic_data(num_samples=1000, random_state=42):
    np.random.seed(random_state)
    data = pd.DataFrame({
        "age": np.random.randint(18, 90, num_samples),
        "length_of_stay": np.random.randint(1, 30, num_samples),
        "num_prior_admissions": np.random.randint(0, 10, num_samples),
        "comorbidity_index": np.random.randint(0, 10, num_samples),
        "insurance_type": np.random.choice(["Private", "Medicare", "Medicaid", "Other"], num_samples),
        "discharge_disposition": np.random.choice(["Home", "Rehab", "Other"], num_samples)
    })
    # Simple logic to generate target variable (readmission)
    data["readmit_30d"] = (
        (data["num_prior_admissions"] > 2) | 
        (data["comorbidity_index"] > 5) |
        ((data["length_of_stay"] > 10) & (data["age"] > 60))
    ).astype(int)
    return data

data = generate_synthetic_data()

# ----------------------------
# Step 2: Preprocessing
# ----------------------------
# Step 2: Preprocessing
categorical_cols = ["insurance_type", "discharge_disposition"]
encoder = OneHotEncoder(sparse_output=False, drop='first')
encoded_cat = encoder.fit_transform(data[categorical_cols])
encoded_df = pd.DataFrame(encoded_cat, columns=encoder.get_feature_names_out(categorical_cols))

X = pd.concat([data.drop(columns=categorical_cols + ["readmit_30d"]), encoded_df], axis=1)
y = data["readmit_30d"]

# ----------------------------
# Step 3: Train LightGBM model
# ----------------------------
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = lgb.LGBMClassifier(
        objective='binary',
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=7
    )
    model.fit(X_train, y_train)

    return model

model = train_model(X, y)

# ----------------------------
# Step 4: Interactive prediction
# ----------------------------
st.subheader("Enter Patient Details for Prediction")

age = st.number_input("Age", min_value=18, max_value=90, value=50)
length_of_stay = st.number_input("Length of Stay (days)", min_value=1, max_value=60, value=5)
num_prior_admissions = st.number_input("Number of prior admissions", min_value=0, max_value=10, value=1)
comorbidity_index = st.number_input("Comorbidity Index", min_value=0, max_value=10, value=2)
insurance_type = st.selectbox("Insurance Type", ["Private", "Medicare", "Medicaid", "Other"])
discharge_disposition = st.selectbox("Discharge Disposition", ["Home", "Rehab", "Other"])

# Prepare input dataframe
input_df = pd.DataFrame([{
    "age": age,
    "length_of_stay": length_of_stay,
    "num_prior_admissions": num_prior_admissions,
    "comorbidity_index": comorbidity_index,
    "insurance_type": insurance_type,
    "discharge_disposition": discharge_disposition
}])

# Encode categorical variables
encoded_input = encoder.transform(input_df[categorical_cols])
encoded_input_df = pd.DataFrame(encoded_input, columns=encoder.get_feature_names_out(categorical_cols))
input_X = pd.concat([input_df.drop(columns=categorical_cols), encoded_input_df], axis=1)

# Align columns in case some categories are missing
for col in X.columns:
    if col not in input_X.columns:
        input_X[col] = 0
input_X = input_X[X.columns]  # Ensure column order matches

if st.button("Predict Readmission Risk"):
    risk_proba = model.predict_proba(input_X)[:,1][0]
    st.success(f"Predicted 30-day readmission risk: {risk_proba*100:.2f}%")

# ----------------------------
# Step 5: Optional - Display dataset stats
# ----------------------------
with st.expander("View sample dataset"):
    st.dataframe(data.head(10))
