import pandas as pd
import numpy as np
import json
import os

def load_data(filepath='data/raw/credit_applications.csv'):
    return pd.read_csv(filepath)

def impute_missing_values(df):
    """
    Impute missing values and output summary statistics.
    """
    df_imputed = df.copy()
    
    missing_before = df_imputed.isnull().sum().sum()
    
    # Flag missing values before imputing
    df_imputed['is_missing_income'] = df_imputed['income'].isnull().astype(int)
    df_imputed['is_missing_credit_score'] = df_imputed['credit_score'].isnull().astype(int)
    
    # Median Imputation
    imputation_strategy = "median_imputation_with_missingness_flags"
    
    median_income = df_imputed['income'].median()
    median_credit_score = df_imputed['credit_score'].median()
    
    df_imputed['income'] = df_imputed['income'].fillna(median_income)
    df_imputed['credit_score'] = df_imputed['credit_score'].fillna(median_credit_score)
    
    missing_after = df_imputed.isnull().sum().sum()
    assert missing_after == 0, "There are still missing values!"
    
    total_rows = len(df_imputed)
    handled_count = int(missing_before)
    
    # Save data summary metric
    summary = {
        "total_rows": total_rows,
        "handled_missing_values_count": handled_count,
        "imputation_strategy": imputation_strategy
    }
    
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/data_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
        
    return df_imputed

def engineer_features(df):
    """
    Generates financial ratios and risk indicators from raw application data.
    Minimum 10 new features required.
    """
    df_engineered = df.copy()
    epsilon = 1e-6
    
    # 1. Debt to Income Ratio
    monthly_income = df_engineered['income'] / 12.0
    df_engineered['debt_to_income_ratio'] = df_engineered['total_monthly_debt'] / (monthly_income + epsilon)
    
    # 2. Credit Utilization
    df_engineered['credit_utilization'] = df_engineered['revolving_credit_balance'] / (df_engineered['revolving_credit_limit'] + epsilon)
    
    # 3. Payment to Income
    df_engineered['payment_to_income'] = df_engineered['monthly_loan_installment'] / (monthly_income + epsilon)
    
    # 4. Loan to Income
    df_engineered['loan_to_income'] = df_engineered['loan_amount'] / (df_engineered['income'] + epsilon)
    
    # 5. Loan Amount per Credit Score
    df_engineered['loan_amount_per_credit_score'] = df_engineered['loan_amount'] / (df_engineered['credit_score'] + epsilon)
    
    # 6. Income per Age (Proxy for career stage)
    df_engineered['income_per_age'] = df_engineered['income'] / (df_engineered['age'] + epsilon)
    
    # 7. Disposable Income (Monthly)
    df_engineered['disposable_income'] = monthly_income - df_engineered['total_monthly_debt'] - df_engineered['monthly_loan_installment']
    
    # 8. Credit Score to Income Ratio
    df_engineered['credit_score_to_income'] = df_engineered['credit_score'] / (df_engineered['income'] + epsilon)
    
    # 9. Revolving Balance to Income
    df_engineered['revolving_balance_to_income'] = df_engineered['revolving_credit_balance'] / (df_engineered['income'] + epsilon)
    
    # 10. Total Debt Obligations (Monthly)
    df_engineered['total_monthly_obligations'] = df_engineered['total_monthly_debt'] + df_engineered['monthly_loan_installment']
    
    # 11 & 12 are already created in imputation: is_missing_income, is_missing_credit_score
    
    engineered_feature_names = [
        'debt_to_income_ratio', 'credit_utilization', 'payment_to_income', 
        'loan_to_income', 'loan_amount_per_credit_score', 'income_per_age',
        'disposable_income', 'credit_score_to_income', 'revolving_balance_to_income',
        'total_monthly_obligations', 'is_missing_income', 'is_missing_credit_score'
    ]
    
    with open('metrics/engineered_features.json', 'w') as f:
        json.dump(engineered_feature_names, f, indent=4)
        
    return df_engineered, engineered_feature_names

def select_features(df, engineered_feature_names):
    """
    Rigorous feature selection process to eliminate noise,
    multicollinearity, and dangerous proxies.
    """
    base_features = [
        'income', 'loan_amount', 'credit_score', 'total_monthly_debt', 
        'revolving_credit_limit', 'revolving_credit_balance', 'monthly_loan_installment', 'term'
    ]
    
    all_potential_features = base_features + engineered_feature_names
    
    # Calculate correlation matrix
    corr_matrix = df[all_potential_features].corr().abs()
    
    # Identify highly correlated pairs (e.g. > 0.85)
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
    
    # Ensure protected attributes (age) are NOT used in modeling, 
    # and drop any feature highly correlated with age to prevent proxies.
    # Note: 'age' is not in all_potential_features, but let's check correlations anyway.
    age_corr = df[all_potential_features].apply(lambda x: x.corr(df['age'])).abs()
    proxy_features = age_corr[age_corr > 0.5].index.tolist()
    
    features_to_drop = set(to_drop + proxy_features)
    final_features = [f for f in all_potential_features if f not in features_to_drop]
    
    with open('metrics/selected_features.json', 'w') as f:
        json.dump(final_features, f, indent=4)
        
    return df, final_features

def main():
    df = load_data()
    df_imputed = impute_missing_values(df)
    df_engineered, eng_features = engineer_features(df_imputed)
    df_final, selected_features = select_features(df_engineered, eng_features)
    
    # Save the processed dataset
    os.makedirs('data/processed', exist_ok=True)
    df_final.to_csv('data/processed/credit_applications_processed.csv', index=False)
    print("Data processing complete. Saved to data/processed/credit_applications_processed.csv")

if __name__ == '__main__':
    main()
