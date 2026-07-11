import pandas as pd
import numpy as np
import json
import os
import pickle
import shap

# Reason Code Dictionary (Mapping features to explanations)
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

def load_resources():
    df = pd.read_csv('data/processed/credit_applications_processed.csv')
    df['application_date'] = pd.to_datetime(df['application_date'])
    
    with open('metrics/selected_features.json', 'r') as f:
        features = json.load(f)
        
    with open('models/champion.pkl', 'rb') as f:
        model = pickle.load(f)
        
    return df, features, model

def get_adverse_action_codes(shap_values_instance, feature_names, top_n=3):
    """
    Maps highest contributing positive SHAP values (risk increasers)
    to human-readable adverse action codes.
    """
    # 1. Identify indices of top N positive SHAP values
    # positive shap values mean they push the prediction towards default (class 1)
    positive_shap_indices = np.argsort(shap_values_instance)[::-1]
    
    top_features = []
    reason_codes = []
    
    for idx in positive_shap_indices:
        if shap_values_instance[idx] > 0:
            feat_name = feature_names[idx]
            top_features.append(feat_name)
            reason_codes.append(REASON_CODES_MAP.get(feat_name, f"Concern with {feat_name}"))
            
        if len(top_features) == top_n:
            break
            
    return top_features, reason_codes

def run_interpretability(model, df, features):
    # Take a sample for SHAP to avoid long computation time
    X_sample = df[features].sample(min(1000, len(df)), random_state=42)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Get a specific instance that was rejected (high probability of default)
    # To find one, let's just pick one with high SHAP sum
    predictions = model.predict_proba(X_sample)[:, 1]
    highest_risk_idx = np.argmax(predictions)
    
    top_features, reason_codes = get_adverse_action_codes(shap_values[highest_risk_idx], features)
    
    adverse_action_example = {
        "prediction_prob": float(predictions[highest_risk_idx]),
        "top_3_features": top_features,
        "reason_codes": reason_codes
    }
    
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/adverse_action_example.json', 'w') as f:
        json.dump(adverse_action_example, f, indent=4)
        
    return explainer

def run_fairness_audit(model, df, features):
    """
    Audit for disparate impact and equal opportunity.
    Protected class: Age < 25 (younger applicants)
    """
    df_eval = df.copy()
    df_eval['pred_prob'] = model.predict_proba(df_eval[features])[:, 1]
    df_eval['pred_class'] = (df_eval['pred_prob'] > 0.5).astype(int)
    
    protected_mask = df_eval['age'] < 25
    df_protected = df_eval[protected_mask]
    df_unprotected = df_eval[~protected_mask]
    
    # Disparate Impact (Approval rate of protected / Approval rate of unprotected)
    # Note: Approval means pred_class == 0
    approval_rate_protected = (df_protected['pred_class'] == 0).mean()
    approval_rate_unprotected = (df_unprotected['pred_class'] == 0).mean()
    
    disparate_impact_ratio = approval_rate_protected / (approval_rate_unprotected + 1e-6)
    
    # Equal Opportunity (True Positive Rate difference for approval - or True Negative Rate for default)
    # Let's use TPR for default (does model correctly flag defaults equitably?)
    # TPR = TP / (TP + FN)
    def calc_tpr(sub_df):
        tp = ((sub_df['pred_class'] == 1) & (sub_df['default_flag'] == 1)).sum()
        actual_positives = (sub_df['default_flag'] == 1).sum()
        return tp / (actual_positives + 1e-6)
        
    tpr_protected = calc_tpr(df_protected)
    tpr_unprotected = calc_tpr(df_unprotected)
    
    equal_opportunity_difference = tpr_protected - tpr_unprotected
    
    audit_results = {
        "protected_class_definition": "Age < 25",
        "disparate_impact_ratio": float(disparate_impact_ratio),
        "equal_opportunity_difference": float(equal_opportunity_difference)
    }
    
    with open('metrics/fairness_audit.json', 'w') as f:
        json.dump(audit_results, f, indent=4)

def run_profit_optimization(model, df, features):
    """
    Determine the optimal probability cutoff threshold based on profit expectation.
    """
    df_eval = df.copy()
    df_eval['pred_prob'] = model.predict_proba(df_eval[features])[:, 1]
    
    avg_loan_amount = 10000
    profit_if_paid = 1500
    loss_if_defaulted = -7000
    
    thresholds = np.arange(0.05, 0.96, 0.01)
    best_threshold = 0.5
    max_profit = -np.inf
    
    # We will simulate the expected portfolio profit across the dataset
    # Expected Value calculation per threshold
    for thresh in thresholds:
        # Decisions: 1 if prob < thresh (APPROVE), 0 otherwise (DECLINE)
        approved = df_eval['pred_prob'] < thresh
        
        # Of those approved, how many actually default?
        actual_defaults = df_eval.loc[approved, 'default_flag'] == 1
        actual_paid = df_eval.loc[approved, 'default_flag'] == 0
        
        total_profit = (actual_paid.sum() * profit_if_paid) + (actual_defaults.sum() * loss_if_defaulted)
        
        if total_profit > max_profit:
            max_profit = total_profit
            best_threshold = thresh
            
    profit_opt = {
        "optimal_threshold": float(best_threshold),
        "max_expected_profit": float(max_profit),
        "assumed_loss_given_default": float(loss_if_defaulted),
        "assumed_profit_if_paid": float(profit_if_paid)
    }
    
    with open('metrics/profit_optimization.json', 'w') as f:
        json.dump(profit_opt, f, indent=4)
        
    return best_threshold

def main():
    print("Loading resources...")
    df, features, model = load_resources()
    
    print("Running interpretability...")
    run_interpretability(model, df, features)
    
    print("Running fairness audit...")
    run_fairness_audit(model, df, features)
    
    print("Running profit optimization...")
    run_profit_optimization(model, df, features)
    
    print("Phase 4, 5, 6 complete. Metrics saved.")

if __name__ == '__main__':
    main()
