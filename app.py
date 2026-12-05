
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# Load the trained model
model_path = Path(__file__).parent / "my_model.pkl"

with open(model_path, "rb") as file:
    model = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    layout="centered"
)

st.title("Loan Approval Prediction")
st.write("BUS 458 Final Project - Martin Lecole")

st.write(
    "Enter the applicant's information below to predict "
    "whether they are likely to be approved for a loan."
)

# Numerical inputs
st.subheader("Applicant Information")

loan_amount = st.number_input(
    "Requested Loan Amount ($)",
    min_value=0,
    value=40000,
    step=1000
)

fico_score = st.number_input(
    "FICO Score",
    min_value=300,
    max_value=850,
    value=650,
    step=1
)

monthly_income = st.number_input(
    "Monthly Gross Income ($)",
    min_value=0,
    value=5000,
    step=100
)

housing_payment = st.number_input(
    "Monthly Housing Payment ($)",
    min_value=0,
    value=1500,
    step=100
)

# Categorical inputs
bankruptcy = st.selectbox(
    "Previous Bankruptcy or Foreclosure",
    ["No", "Yes"]
)

reason = st.selectbox(
    "Reason for Loan",
    [
        "Cover an Unexpected Cost",
        "Credit Card Refinancing",
        "Debt Consolidation",
        "Home Improvement",
        "Major Purchase",
        "Other"
    ]
)

employment_status = st.selectbox(
    "Employment Status",
    ["Full Time", "Part Time", "Unemployed"]
)

employment_sector = st.selectbox(
    "Employment Sector",
    [
        "Unknown",
        "Communication Services",
        "Consumer Discretionary",
        "Consumer Staples",
        "Energy",
        "Financials",
        "Health Care",
        "Industrials",
        "Information Technology",
        "Materials",
        "Real Estate",
        "Utilities"
    ]
)

lender = st.selectbox(
    "Lender",
    ["A", "B", "C"]
)

# Generate prediction
if st.button("Predict Loan Approval"):

    # Create a dataframe matching the trained model
    applicant = pd.DataFrame(
        0,
        index=[0],
        columns=model.feature_names_in_
    )

    # Assign numerical values
    applicant["Requested_Loan_Amount"] = loan_amount
    applicant["FICO_score"] = fico_score
    applicant["Monthly_Gross_Income"] = monthly_income
    applicant["Monthly_Housing_Payment"] = housing_payment

    applicant["Ever_Bankrupt_or_Foreclose"] = (
        1 if bankruptcy == "Yes" else 0
    )

    # Convert categorical variables
    reason_encoded = reason.lower().replace(" ", "_")

    # Match the spelling in the original dataset
    if reason == "Debt Consolidation":
        reason_encoded = "debt_conslidation"

    status_encoded = employment_status.lower().replace(" ", "_")
    sector_encoded = employment_sector.lower().replace(" ", "_")

    categorical_columns = [
        f"Reason_{reason_encoded}",
        f"Employment_Status_{status_encoded}",
        f"Employment_Sector_{sector_encoded}",
        f"Lender_{lender}"
    ]

    # Assign encoded categorical values
    for column in categorical_columns:
        if column in applicant.columns:
            applicant[column] = 1

    # Predict loan approval
    prediction = model.predict(applicant)[0]
    approval_score = model.predict_proba(applicant)[0][1]

    # Display results
    st.subheader("Prediction Results")

    if prediction == 1:
        st.success("Predicted Outcome: Approved")
    else:
        st.error("Predicted Outcome: Rejected")

    st.metric(
        "Model Approval Score",
        f"{approval_score:.2%}"
    )

    st.caption(
        "The approval score is based on the trained model "
        "and does not guarantee loan approval."
    )

st.divider()

st.caption(
    "BUS 458 - Loan Data Analysis | NC State University"
)
