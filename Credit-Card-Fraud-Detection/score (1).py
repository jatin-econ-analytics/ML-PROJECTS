
import json
import joblib
import numpy as np
import pandas as pd
from azureml.core import Model

def init():
    global model
    model_path = Model.get_model_path('credit_fraud_model_smote')
    model = joblib.load(model_path)

def run(raw_data):
    try:
        data = json.loads(raw_data)['data']
        df = pd.DataFrame(data)
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)[:, 1]
        
        result = {
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist()
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})
