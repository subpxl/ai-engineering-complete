from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict
from monitoring.monitor import log_prediction

app = FastAPI(title="Churn Prediction API", version="1.0")

class PredictRequest(BaseModel):
    data: dict

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/predict")
def make_prediction(request: PredictRequest):
    result = predict(request.data)
    prediction = int(result)
    # ✅ Log every prediction for monitoring
    log_prediction(request.data, prediction)
    return {"prediction": prediction, "label": "churn" if prediction == 1 else "no churn"}
