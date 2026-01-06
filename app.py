import streamlit as st
import pickle
import numpy as np

# ---------------------------------
# Page config
# ---------------------------------
st.set_page_config(
    page_title="Naive Bayes Cancer Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Cancer Diagnosis Prediction")
st.write("Naive Bayes Algorithm using Pickle Model")

# ---------------------------------
# Load model
# ---------------------------------
@st.cache_resource
def load_model():
    with open("naive_bayes_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# ---------------------------------
# User Inputs
# ---------------------------------
age = st.number_input("Age", min_value=1, max_value=100, value=30)
gender = st.selectbox("Gender", [0, 1])  # 0 = Female, 1 = Male
bmi = st.number_input("BMI", value=22.0)
smoking = st.selectbox("Smoking", [0, 1])
genetic_risk = st.selectbox("Genetic Risk", [0, 1])
physical_activity = st.number_input("Physical Activity (hrs/week)", value=5.0)
alcohol_intake = st.number_input("Alcohol Intake", value=2.0)
cancer_history = st.selectbox("Cancer History", [0, 1])

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("Predict"):
    input_data = np.array([[
        age,
        gender,
        bmi,
        smoking,
        genetic_risk,
        physical_activity,
        alcohol_intake,
        cancer_history
    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Cancer Detected")
    else:
        st.success("✅ No Cancer Detected")
