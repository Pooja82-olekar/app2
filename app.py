import streamlit as st

st.set_page_config(page_title="Quick HR Attrition Predictor", page_icon="⚡")

import pickle
import pandas as pd

# -------------------------------------------------------------------
# Load model
# -------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open("attrition_pipeline_safe.pkl", "rb") as f:
        return pickle.load(f)

pipeline = load_model()
expected_cols = list(pipeline.feature_names_in_)

st.sidebar.success(f"Model expects {len(expected_cols)} features")

# -------------------------------------------------------------------
# Default values (median/mode from training data)
# -------------------------------------------------------------------
default_numeric = {
    'DailyRate': 802,
    'DistanceFromHome': 7,
    'Education': 3,
    'EnvironmentSatisfaction': 3,
    'HourlyRate': 66,
    'JobInvolvement': 3,
    'JobLevel': 2,
    'JobSatisfaction': 3,
    'MonthlyRate': 14000,
    'NumCompaniesWorked': 2,
    'PercentSalaryHike': 14,
    'PerformanceRating': 3,
    'RelationshipSatisfaction': 3,
    'StockOptionLevel': 0,
    'TotalWorkingYears': 10,
    'TrainingTimesLastYear': 2,
    'WorkLifeBalance': 3,
    'YearsInCurrentRole': 3,
    'YearsSinceLastPromotion': 1,
    'YearsWithCurrManager': 3,
    'EmployeeCount': 1,
    'EmployeeNumber': 1,
    'StandardHours': 80,
}

default_categorical = {
    'BusinessTravel': 'Travel_Rarely',
    'Department': 'Research & Development',
    'EducationField': 'Life Sciences',
    'Gender': 'Male',
    'MaritalStatus': 'Married',
    'Over18': 'Y',
}

# -------------------------------------------------------------------
# Build input with user values
# -------------------------------------------------------------------
def build_input(age, monthly_income, over_time, job_role, years_at_company):
    data = {}
    # Start with all expected columns set to default (numeric 0, categorical empty string)
    for col in expected_cols:
        if col in default_numeric:
            data[col] = default_numeric[col]
        elif col in default_categorical:
            data[col] = default_categorical[col]
        else:
            # For other columns (like one-hot encoded dummies) set to 0
            data[col] = 0

    # Fix Age column name (BOM)
    age_col = 'ï»¿Age' if 'ï»¿Age' in expected_cols else 'Age'
    data[age_col] = age
    data['MonthlyIncome'] = monthly_income
    data['OverTime'] = over_time   # must be "Yes" or "No"
    data['JobRole'] = job_role     # must match one of the training job roles exactly
    data['YearsAtCompany'] = years_at_company

    # Convert to DataFrame with correct column order
    df = pd.DataFrame([data])
    df = df[expected_cols]
    return df

# -------------------------------------------------------------------
# UI – 5 inputs only
# -------------------------------------------------------------------
st.title("⚡ Quick Employee Attrition Predictor")
st.markdown("Change the values below – the prediction should change accordingly.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("1. Age", 18, 60, 30)
    monthly_income = st.number_input("2. Monthly Income ($)", 1000, 20000, 5000)
    over_time = st.selectbox("3. Over Time?", ["No", "Yes"])   # use selectbox to ensure exact string

with col2:
    job_role = st.selectbox("4. Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician",
        "Manufacturing Director", "Healthcare Representative", "Manager",
        "Sales Representative", "Research Director", "Human Resources"
    ])
    years_at_company = st.number_input("5. Years at Company", 0, 40, 5)

st.markdown("---")

# Debug checkbox to see the actual input values being sent to model
debug = st.checkbox("Show debug info (what the model sees)")

if st.button("🔮 Predict Attrition", type="primary"):
    input_df = build_input(age, monthly_income, over_time, job_role, years_at_company)
    
    if debug:
        st.subheader("Debug: First 10 columns of input")
        st.write(input_df.iloc[:, :10])
        st.write("OverTime value:", input_df['OverTime'].values[0])
        st.write("JobRole value:", input_df['JobRole'].values[0])
    
    prob_leave = pipeline.predict_proba(input_df)[0][1]
    pred = pipeline.predict(input_df)[0]
    
    st.markdown("---")
    st.metric("Probability of Leaving", f"{prob_leave:.2%}")
    if pred == 1:
        st.error(f"⚠️ **Likely to leave** (probability: {prob_leave:.2%})")
    else:
        st.success(f"✅ **Likely to stay** (probability: {(1-prob_leave):.2%})")