import streamlit as st
import joblib
import pandas as pd


model = joblib.load("models/credit_model.pkl")
preprocessor = joblib.load("models/scaler.pkl")
st.title("Credit Score Prediction")


person_age = st.number_input("Person Age", min_value=18, max_value=100, value=30)
person_income = st.number_input("Person Income", min_value=0, value=50000)
person_home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
person_emp_length = st.number_input("Employment Length (years)", min_value=0, max_value=50, value=5)
loan_intent = st.selectbox("Loan Intent", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT"])
loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
loan_amnt = st.number_input("Loan Amount", min_value=0, value=10000)
loan_int_rate = st.number_input("Loan Interest Rate", min_value=0.0, max_value=100.0, value=10.0)
loan_percent_income = st.number_input("Loan Percent of Income", min_value=0.0, max_value=100.0, value=10.0)
cb_person_default_on_file = st.selectbox("Default on File", ["Y", "N"])
cb_person_cred_hist_length = st.number_input("Credit History Length (months)", min_value=0, value=24)

input_dict = {
    "person_age": [person_age],
    "person_income": [person_income],
    "person_home_ownership": [person_home_ownership],
    "person_emp_length": [person_emp_length],
    "loan_intent": [loan_intent],
    "loan_grade": [loan_grade],
    "loan_amnt": [loan_amnt],
    "loan_int_rate": [loan_int_rate],
    "loan_percent_income": [loan_percent_income],
    "cb_person_default_on_file": [cb_person_default_on_file],
    "cb_person_cred_hist_length": [cb_person_cred_hist_length],
}

input_df = pd.DataFrame(input_dict)
input_processed = preprocessor.transform(input_df)

if st.button("Predict"):
    prediction = model.predict(input_processed)
    st.success(f"The predicted loan status is: {prediction[0]}")
