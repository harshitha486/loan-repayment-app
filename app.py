import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Loan Risk Analyzer", page_icon="💰", layout="centered")

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("features.pkl")

# -----------------------------
# Title Section
# -----------------------------
st.title("💰 Loan Repayment Risk Analyzer")
st.markdown("### Enter Applicant Details")

# -----------------------------
# Input Section
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    credit_policy_text = st.selectbox("Credit Policy", ["Yes", "No"])
    credit_policy = 1 if credit_policy_text == "Yes" else 0

    purpose = st.selectbox(
        "Purpose",
        ["credit_card", "debt_consolidation", "educational",
         "home_improvement", "major_purchase", "small_business"]
    )

    int_rate = st.number_input("Interest Rate (0.12 = 12%)", min_value=0.0)
    installment = st.number_input("Installment Amount", min_value=0.0)
    log_annual_inc = st.number_input("Log Annual Income", min_value=0.0)
    dti = st.number_input("Debt-to-Income Ratio", min_value=0.0)

with col2:
    fico = st.number_input("FICO Score", min_value=300, max_value=850)
    days_with_cr_line = st.number_input("Days with Credit Line", min_value=0)
    revol_bal = st.number_input("Revolving Balance", min_value=0.0)
    revol_util = st.number_input("Revolving Utilization (%)", min_value=0.0)
    inq_last_6mths = st.number_input("Inquiries (Last 6 Months)", min_value=0)
    delinq_2yrs = st.number_input("Delinquencies (Last 2 Years)", min_value=0)
    pub_rec = st.number_input("Public Records", min_value=0)

# -----------------------------
# Prepare Input Data
# -----------------------------
input_df = pd.DataFrame({
    "credit.policy": [credit_policy],
    "int.rate": [int_rate],
    "installment": [installment],
    "log.annual.inc": [log_annual_inc],
    "dti": [dti],
    "fico": [fico],
    "days.with.cr.line": [days_with_cr_line],
    "revol.bal": [revol_bal],
    "revol.util": [revol_util],
    "inq.last.6mths": [inq_last_6mths],
    "delinq.2yrs": [delinq_2yrs],
    "pub.rec": [pub_rec],
    "purpose": [purpose]
})

input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=feature_columns, fill_value=0)
input_scaled = scaler.transform(input_df)

# -----------------------------
# Prediction Section
# -----------------------------
if st.button("Analyze Risk"):

    result = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]
    repay_prob = 1 - prob

    st.markdown("---")
    st.subheader("📊 Risk Analysis Result")

    # Risk Classification
    if prob < 0.30:
        st.success("🟢 Low Risk Applicant")
    elif prob < 0.60:
        st.warning("🟡 Medium Risk Applicant")
    else:
        st.error("🔴 High Risk Applicant")

    # Big Percentage Display
    st.markdown(f"## Default Probability: **{prob:.2%}**")

    # Progress Bar
    st.progress(prob)

    # Pie Chart
    fig, ax = plt.subplots()
    ax.pie(
        [repay_prob, prob],
        labels=["Repay Probability", "Default Probability"],
        autopct="%1.1f%%"
    )
    ax.set_title("Loan Outcome Probability Distribution")
    st.pyplot(fig)

    # Final Decision Text
    if result == 1:
        st.write("⚠️ Model predicts higher chance of default.")
    else:
        st.write("✅ Model predicts likely repayment.")
