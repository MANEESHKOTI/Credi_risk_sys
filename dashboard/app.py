import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Credit Risk Underwriting Dashboard", layout="wide")

# Reason Code Dictionary (same as in explain.py)
REASON_CODES_MAP = {
    'debt_to_income_ratio': 'DTI ratio exceeds thresholds',
    'credit_utilization': 'Revolving credit utilization is too high',
    'payment_to_income': 'Monthly payment to income ratio is too high',
    'loan_to_income': 'Loan amount requested is too high relative to income',
    'loan_amount_per_credit_score': 'Loan amount requested is high for the given credit score',
    'income_per_age': 'Income is not sufficient',
    'disposable_income': 'Calculated disposable income is insufficient',
    'credit_score_to_income': 'Credit profile is not commensurate with income',
    'revolving_balance_to_income': 'Revolving balance relative to income is too high',
    'total_monthly_obligations': 'Total monthly debt obligations are too high',
    'is_missing_income': 'Income information is missing or unverified',
    'is_missing_credit_score': 'Insufficient credit history',
    'income': 'Income is below required threshold',
    'loan_amount': 'Loan amount requested is too high',
    'credit_score': 'Credit score is below minimum threshold',
    'total_monthly_debt': 'Monthly debt load is too high',
    'revolving_credit_limit': 'Revolving credit limits are insufficient',
    'revolving_credit_balance': 'Revolving credit balance is too high',
    'monthly_loan_installment': 'Projected monthly installment is too high',
    'term': 'Requested loan term is not supported'
}

@st.cache_resource
def load_assets():
    with open('models/champion.pkl', 'rb') as f:
        model = pickle.load(f)
        
    with open('metrics/selected_features.json', 'r') as f:
        features = json.load(f)
        
    with open('metrics/profit_optimization.json', 'r') as f:
        profit_opt = json.load(f)
        
    explainer = shap.TreeExplainer(model)
    return model, features, profit_opt, explainer

model, features, profit_opt, explainer = load_assets()
optimal_threshold = profit_opt['optimal_threshold']

st.title("Credit Risk Underwriting Dashboard")
st.markdown("Enter applicant data in the sidebar to get a real-time credit decision and explanation.")

st.sidebar.header("Applicant Data")
age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=35)
income = st.sidebar.number_input("Annual Income ($)", min_value=1000, value=60000)
loan_amount = st.sidebar.number_input("Requested Loan Amount ($)", min_value=1000, value=15000)
term = st.sidebar.selectbox("Loan Term (Months)", [36, 60])
credit_score = st.sidebar.number_input("Credit Score", min_value=300, max_value=850, value=700)

total_monthly_debt = st.sidebar.number_input("Other Monthly Debt ($)", min_value=0, value=500)
revolving_credit_limit = st.sidebar.number_input("Total Revolving Credit Limit ($)", min_value=0, value=10000)
revolving_credit_balance = st.sidebar.number_input("Current Revolving Balance ($)", min_value=0, value=2500)

# Calculate derived inputs for the model
epsilon = 1e-6
monthly_income = income / 12.0

# Estimate installment (simplified, usually done by a separate pricing engine)
interest_rate = 0.25 - (credit_score - 300) / 550 * 0.20 if credit_score else 0.15
monthly_interest = interest_rate / 12
if interest_rate > 0:
    monthly_loan_installment = loan_amount * (monthly_interest * (1 + monthly_interest)**term) / ((1 + monthly_interest)**term - 1)
else:
    monthly_loan_installment = loan_amount / term

input_data = {
    'age': age,
    'income': income,
    'loan_amount': loan_amount,
    'credit_score': credit_score,
    'total_monthly_debt': total_monthly_debt,
    'revolving_credit_limit': revolving_credit_limit,
    'revolving_credit_balance': revolving_credit_balance,
    'monthly_loan_installment': monthly_loan_installment,
    'term': term,
    'is_missing_income': 0,
    'is_missing_credit_score': 0,
    
    # Engineered features
    'debt_to_income_ratio': total_monthly_debt / (monthly_income + epsilon),
    'credit_utilization': revolving_credit_balance / (revolving_credit_limit + epsilon),
    'payment_to_income': monthly_loan_installment / (monthly_income + epsilon),
    'loan_to_income': loan_amount / (income + epsilon),
    'loan_amount_per_credit_score': loan_amount / (credit_score + epsilon),
    'income_per_age': income / (age + epsilon),
    'disposable_income': monthly_income - total_monthly_debt - monthly_loan_installment,
    'credit_score_to_income': credit_score / (income + epsilon),
    'revolving_balance_to_income': revolving_credit_balance / (income + epsilon),
    'total_monthly_obligations': total_monthly_debt + monthly_loan_installment
}

# Create DataFrame with exact features needed
df_input = pd.DataFrame([input_data])[features]

st.header("Decision Output")

if st.button("Run Inference"):
    prob = model.predict_proba(df_input)[0, 1]
    
    col1, col2 = st.columns(2)
    
    decision = "APPROVE" if prob < optimal_threshold else "DECLINE"
    color = "green" if decision == "APPROVE" else "red"
    
    with col1:
        st.markdown(f"### Result: <span style='color:{color}'>{decision}</span>", unsafe_allow_html=True)
        st.write(f"**Probability of Default:** {prob:.2%}")
        st.write(f"*(Decision Threshold: {optimal_threshold:.2%})*")
        
    with col2:
        if decision == "DECLINE":
            st.error("Adverse Action Required")
            
            # Generate SHAP values
            shap_values = explainer.shap_values(df_input)
            
            # Find top 3 positive SHAP values
            positive_shap_indices = np.argsort(shap_values[0])[::-1]
            top_features = []
            reasons = []
            
            for idx in positive_shap_indices:
                if shap_values[0][idx] > 0:
                    feat_name = features[idx]
                    top_features.append(feat_name)
                    reasons.append(REASON_CODES_MAP.get(feat_name, f"Concern with {feat_name}"))
                if len(top_features) == 3:
                    break
                    
            st.write("**Primary Reason Codes for Denial:**")
            for i, reason in enumerate(reasons):
                st.write(f"{i+1}. {reason}")
    
    st.header("Visual Explanation (SHAP)")
    shap_values = explainer.shap_values(df_input)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                         base_values=explainer.expected_value, 
                                         data=df_input.iloc[0], 
                                         feature_names=features), show=False)
    st.pyplot(fig)
