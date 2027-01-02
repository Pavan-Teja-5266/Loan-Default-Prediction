import streamlit as st
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Predictor",
    page_icon="🏦",
    layout="centered",
)

# ── Load artefacts ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    model = tf.keras.models.load_model("model.keras")
    return preprocessor, model

try:
    preprocessor, model = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🏦 Loan Default Prediction")
st.markdown(
    "Enter applicant and loan details below to check whether the loan is "
    "**high risk (likely to default)** or **low risk (likely to repay)**."
)

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Make sure `preprocessor.pkl` and `model.keras` are in the same "
        f"directory as this script.\n\n`{load_error}`"
    )
    st.stop()

st.divider()

# ── Input form ─────────────────────────────────────────────────────────────────
with st.form("loan_form"):
    st.subheader("Applicant & Loan Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=43, step=1)
        income = st.number_input(
            "Annual Income", min_value=0, value=82466, step=500,
            help="Borrower's annual income"
        )
        loan_amount = st.number_input(
            "Loan Amount", min_value=0, value=127556, step=500,
            help="Requested loan principal"
        )
        credit_score = st.number_input(
            "Credit Score", min_value=300, max_value=850, value=574, step=1
        )
        months_employed = st.number_input(
            "Months Employed", min_value=0, max_value=600, value=60, step=1
        )
        num_credit_lines = st.number_input(
            "Number of Credit Lines", min_value=0, max_value=20, value=2, step=1
        )
        interest_rate = st.number_input(
            "Interest Rate (%)", min_value=0.0, max_value=50.0, value=13.46, step=0.1, format="%.2f"
        )
        loan_term = st.selectbox(
            "Loan Term (months)",
            [12, 24, 36, 48, 60],
            index=2,
        )

    with col2:
        dti_ratio = st.slider(
            "Debt-to-Income (DTI) Ratio",
            min_value=0.0, max_value=1.0, value=0.50, step=0.01,
            help="Ratio of monthly debt payments to gross monthly income"
        )
        education = st.selectbox(
            "Education",
            ["Bachelor's", "High School", "Master's", "PhD"],
        )
        employment_type = st.selectbox(
            "Employment Type",
            ["Full-time", "Part-time", "Self-employed", "Unemployed"],
        )
        marital_status = st.selectbox(
            "Marital Status",
            ["Divorced", "Married", "Single"],
        )
        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["Auto", "Business", "Education", "Home", "Other"],
        )
        has_mortgage = st.selectbox("Has Mortgage?", ["No", "Yes"])
        has_dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
        has_cosigner = st.selectbox("Has Co-Signer?", ["No", "Yes"])

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.1, max_value=0.9, value=0.5, step=0.05,
        help="Lower threshold → more sensitive (catches more defaults but more false positives)"
    )

    submitted = st.form_submit_button("🔍 Analyse Loan Application", use_container_width=True)

# ── Prediction ──────────────────────────────────────────────────────────────────
if submitted:
    row = pd.DataFrame([{
        "Age":            age,
        "Income":         income,
        "LoanAmount":     loan_amount,
        "CreditScore":    credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate":   interest_rate,
        "LoanTerm":       loan_term,
        "DTIRatio":       dti_ratio,
        "Education":      education,
        "EmploymentType": employment_type,
        "MaritalStatus":  marital_status,
        "HasMortgage":    has_mortgage,
        "HasDependents":  has_dependents,
        "LoanPurpose":    loan_purpose,
        "HasCoSigner":    has_cosigner,
    }])

    try:
        X_transformed = preprocessor.transform(row)
        prob = float(model.predict(X_transformed, verbose=0)[0][0])
        prediction = int(prob >= threshold)

        st.divider()
        st.subheader("Result")

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.metric("Default Probability", f"{prob:.1%}")
        with col_r2:
            loan_to_income = (loan_amount / income) if income > 0 else 0.0
            st.metric("Loan-to-Income Ratio", f"{loan_to_income:.2f}x")

        if prediction == 1:
            st.error(
                f"🚨 **HIGH RISK (DEFAULT)** — This loan application has been flagged as "
                f"high risk of default (probability: {prob:.1%}).",
                icon="🚨",
            )
        else:
            st.success(
                f"✅ **LOW RISK (REPAY)** — This loan application appears normal "
                f"(probability of default: {prob:.1%}).",
                icon="✅",
            )

        # Feature summary
        with st.expander("View input features"):
            st.dataframe(row, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: 2-layer neural network (RMSprop, lr=0.0033) trained on the "
    "Loan_default dataset with SMOTE oversampling."
)