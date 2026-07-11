# Credit Risk Modeling Framework

This repository contains an end-to-end credit risk modeling framework built with XGBoost, SHAP, and Streamlit. It complies with algorithmic fairness and SR 11-7 model risk management guidelines.

## Structure
- `data/`: Raw and processed datasets
- `src/`: Data pipeline, modeling, and explainability scripts
- `dashboard/`: Streamlit interactive underwriting dashboard
- `metrics/`: Output JSONs for metrics, fairness, and feature selection
- `models/`: Serialized trained models
- `reports/`: PDF regulatory and executive summaries

## Running the Application
The application is containerized using Docker.
1. Run `docker-compose up --build`
2. Access the dashboard at `http://localhost:8501`
