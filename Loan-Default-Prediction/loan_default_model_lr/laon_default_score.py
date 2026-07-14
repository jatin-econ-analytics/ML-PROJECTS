# ==========================================
# SCORE.PY — Loan Default Prediction
# ==========================================

import json
import joblib
import numpy as np
import pandas as pd
import os

def init():
    global model
    # Model path from environment
    model_path = os.path.join(os.getenv('AZUREML_MODEL_DIR'), 'loan_default_model_lr')
    model = joblib.load(model_path)

def run(raw_data):
    try:
        # Parse input
        data = json.loads(raw_data)['data']
        df = pd.DataFrame(data)
        
        # Feature columns (same order as training)
        feature_cols = [
            'loan_amnt', 'term_numeric', 'int_rate_numeric', 'annual_inc',
            'dti', 'delinq_2yrs', 'inq_last_6mths', 'open_acc',
            'pub_rec', 'revol_bal', 'revol_util_numeric', 'total_acc',
            'mort_acc', 'emp_length_years', 'loan_to_income',
            'credit_utilization', 'risk_score', 'home_own_mortgage',
            'home_own_rent'
        ]
        
        # Ensure correct column order
        df = df[feature_cols]
        
        # Predict
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)[:, 1]
        
        result = {
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist()
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})