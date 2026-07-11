import pandas as pd
import numpy as np
from datetime import timedelta, date
import os

def generate_synthetic_data(n_samples=50000, random_state=42):
    np.random.seed(random_state)
    
    # 1. Base Variables
    age = np.random.randint(18, 80, size=n_samples)
    
    # Income (log-normal distribution)
    income_base = np.random.lognormal(mean=11.0, sigma=0.6, size=n_samples)
    income = np.clip(income_base, 20000, 500000)
    
    # Loan Amount (correlated with income)
    loan_amount_base = income * np.random.uniform(0.1, 0.8, size=n_samples)
    loan_amount = np.clip(loan_amount_base, 1000, 100000)
    
    # Credit Score (300 - 850)
    credit_score = np.random.normal(loc=680, scale=80, size=n_samples)
    credit_score = np.clip(credit_score, 300, 850)
    
    # 2. Additional Financial Variables for Ratios
    total_monthly_debt = income / 12 * np.random.uniform(0.05, 0.5, size=n_samples)
    revolving_credit_limit = income * np.random.uniform(0.1, 0.5, size=n_samples)
    revolving_credit_balance = revolving_credit_limit * np.random.uniform(0.0, 0.9, size=n_samples)
    
    # Assuming loan term is 36 or 60 months, interest rate 5% to 25% (inversely proportional to credit score)
    interest_rate = 0.25 - (credit_score - 300) / 550 * 0.20
    monthly_interest = interest_rate / 12
    term = np.random.choice([36, 60], size=n_samples)
    monthly_loan_installment = loan_amount * (monthly_interest * (1 + monthly_interest)**term) / ((1 + monthly_interest)**term - 1)
    
    # Application Date (from 2018-01-01 to 2020-12-31)
    start_date = date(2018, 1, 1)
    end_date = date(2020, 12, 31)
    days_between = (end_date - start_date).days
    random_days = np.random.randint(0, days_between, size=n_samples)
    application_date = [start_date + timedelta(days=int(d)) for d in random_days]
    
    # 3. Simulate Defaults (imbalanced, higher risk for lower credit score, higher DTI, younger age)
    dti = (total_monthly_debt + monthly_loan_installment) / (income / 12)
    risk_score = (1.0 - (credit_score - 300)/550) * 0.5 + dti * 0.3 + (age < 25) * 0.1 + np.random.normal(0, 0.1, size=n_samples)
    
    # Set a threshold to get roughly ~8% defaults
    threshold = np.percentile(risk_score, 92)
    default_flag = (risk_score > threshold).astype(int)
    
    # Macroeconomic drift (higher defaults in 2020)
    year = np.array([d.year for d in application_date])
    covid_impact_indices = np.where((year == 2020) & (np.random.rand(n_samples) < 0.05))[0]
    default_flag[covid_impact_indices] = 1
    
    # Create DataFrame
    df = pd.DataFrame({
        'application_date': application_date,
        'age': age,
        'income': income,
        'loan_amount': loan_amount,
        'credit_score': credit_score,
        'total_monthly_debt': total_monthly_debt,
        'revolving_credit_limit': revolving_credit_limit,
        'revolving_credit_balance': revolving_credit_balance,
        'monthly_loan_installment': monthly_loan_installment,
        'term': term,
        'default_flag': default_flag
    })
    
    # 4. Introduce Missing Values
    # Missing credit score (indicates no credit history, might be correlated with higher default or younger age)
    no_history_mask = np.random.rand(n_samples) < 0.05
    df.loc[no_history_mask, 'credit_score'] = np.nan
    
    # Missing income (randomly missing)
    missing_income_mask = np.random.rand(n_samples) < 0.03
    df.loc[missing_income_mask, 'income'] = np.nan
    
    # Save to data/raw
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/credit_applications.csv', index=False)
    print(f"Generated {n_samples} records. Saved to data/raw/credit_applications.csv.")
    print(f"Default rate: {df['default_flag'].mean():.4f}")
    print(f"Missing values:\n{df.isnull().sum()}")

if __name__ == '__main__':
    generate_synthetic_data()
