import joblib
import pandas as pd
import json

def predict(data: dict):
    model = joblib.load("models/model.joblib")
    with open("models/feature_cols.json") as f:
        feature_cols = json.load(f)
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    # Align to training columns — missing cols become 0, extra cols dropped
    df = df.reindex(columns=feature_cols, fill_value=0)
    return model.predict(df)[0]
