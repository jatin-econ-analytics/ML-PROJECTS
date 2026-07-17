# Loan Default Prediction — XGBoost

## Project Overview
- Built XGBoost model on 2.9M loan records using PySpark
- 82 numeric features used for training
- Achieved 0.999 AUC, 96.69% recall, 99.96% precision

## Model Performance
| Metric | Value |
| :--- | :--- |
| AUC-ROC | 0.9991 |
| Recall | 96.69% |
| Precision | 99.96% |
| F1-Score | 98.30% |

## Files
- `loan_default_model_codes.py`: Databricks notebook
- `loan_default_xgb_model.pkl`: Trained model

## Tools
PySpark, Azure Databricks, XGBoost, Azure ML