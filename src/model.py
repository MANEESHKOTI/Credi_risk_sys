import pandas as pd
import numpy as np
import json
import os
import pickle
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def load_data():
    df = pd.read_csv('data/processed/credit_applications_processed.csv')
    df['application_date'] = pd.to_datetime(df['application_date'])
    with open('metrics/selected_features.json', 'r') as f:
        features = json.load(f)
    return df, features

def split_data(df, features):
    """
    Split data chronologically for Out-of-Time (OOT) validation.
    Train: 2018-2019, Test: 2020
    """
    # Sort by date
    df = df.sort_values('application_date')
    
    train_df = df[df['application_date'].dt.year < 2020]
    test_df = df[df['application_date'].dt.year >= 2020]
    
    X_train = train_df[features]
    y_train = train_df['default_flag']
    
    X_test = test_df[features]
    y_test = test_df['default_flag']
    
    return X_train, X_test, y_train, y_test, train_df, test_df

def calculate_class_balance(y_train):
    default_ratio = y_train.mean()
    # scale_pos_weight for XGBoost = sum(negative instances) / sum(positive instances)
    scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()
    
    balance_metrics = {
        "original_default_ratio": float(default_ratio),
        "adjusted_default_ratio": float(1.0 / (1.0 + scale_pos_weight)), # effectively balanced to 50/50
        "scale_pos_weight": float(scale_pos_weight)
    }
    
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/class_balance.json', 'w') as f:
        json.dump(balance_metrics, f, indent=4)
        
    return scale_pos_weight

def train_baseline(X_train, X_test, y_train, y_test, class_weight='balanced'):
    """
    Train a Logistic Regression model as a benchmark.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(class_weight=class_weight, random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "brier_score": float(brier_score_loss(y_test, y_pred_proba))
    }
    
    os.makedirs('models', exist_ok=True)
    # Save the scaler alongside the model for inference
    with open('models/baseline.pkl', 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)
        
    return metrics

def train_champion(X_train, X_test, y_train, y_test, scale_pos_weight):
    """
    Train and tune an XGBoost model. Perform Stratified K-Fold CV.
    """
    # CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    base_model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric='auc',
        random_state=42,
        use_label_encoder=False
    )
    
    # Grid search for hyperparameter tuning
    param_grid = {
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'n_estimators': [100, 200]
    }
    
    grid = GridSearchCV(estimator=base_model, param_grid=param_grid, cv=skf, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    
    # Get CV results for the best model
    cv_results = grid.cv_results_
    best_idx = grid.best_index_
    cv_roc_auc_mean = cv_results['mean_test_score'][best_idx]
    cv_roc_auc_std = cv_results['std_test_score'][best_idx]
    
    # OOT evaluation
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    oot_roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    
    metrics = {
        "cv_roc_auc_mean": float(cv_roc_auc_mean),
        "cv_roc_auc_std": float(cv_roc_auc_std),
        "oot_roc_auc": float(oot_roc_auc),
        "roc_auc": float(oot_roc_auc), # for consistency with baseline schema
        "precision": float(precision),
        "recall": float(recall)
    }
    
    with open('models/champion.pkl', 'wb') as f:
        pickle.dump(best_model, f)
        
    return metrics

def main():
    df, features = load_data()
    X_train, X_test, y_train, y_test, _, _ = split_data(df, features)
    
    scale_pos_weight = calculate_class_balance(y_train)
    
    print("Training Baseline Model...")
    baseline_metrics = train_baseline(X_train, X_test, y_train, y_test)
    
    print("Training Champion Model (XGBoost)...")
    champion_metrics = train_champion(X_train, X_test, y_train, y_test, scale_pos_weight)
    
    performance = {
        "baseline_model": baseline_metrics,
        "champion_model": champion_metrics
    }
    
    with open('metrics/model_performance.json', 'w') as f:
        json.dump(performance, f, indent=4)
        
    print("Model training complete.")
    print("Performance saved to metrics/model_performance.json")

if __name__ == '__main__':
    main()
