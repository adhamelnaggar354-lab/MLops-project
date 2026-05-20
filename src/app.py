import os
import pickle
import time
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

# Initialize FastAPI app
app = FastAPI(title="Telecom Customer Churn Prediction Service with Monitoring")

# --- التعديل الجديد هنا ---
@app.get("/")
def read_root():
    return {"message": "Welcome to the Telecom Churn Prediction API! Go to /docs for documentation."}
# ---------------------------

MODEL_PATH = "models/churn_model.pkl"
model = None

# Global in-memory metrics store for basic operational monitoring
metrics_store = {
    "total_requests": 0,
    "total_errors": 0,
    "total_latency_seconds": 0.0
}

# Load the trained model artifact at startup
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    print(f"⚠️ Warning: Model artifact not found at {MODEL_PATH}. Please run train.py first.")

# Define the request schema with all 19 features required by the model
class CustomerData(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: float
    PhoneService: int
    MultipleLines: int
    InternetService: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    Contract: int
    PaperlessBilling: int
    PaymentMethod: int
    MonthlyCharges: float
    TotalCharges: float

# Middleware to calculate response latency and track basic throughput metrics
@app.middleware("http")
async def monitor_performance(request: Request, call_next):
    start_time = time.time()
    
    # Exclude metrics endpoint itself from counting to prevent noise
    if request.url.path == "/metrics":
        return await call_next(request)
        
    metrics_store["total_requests"] += 1
    
    try:
        response = await call_next(request)
        if response.status_code >= 400:
            metrics_store["total_errors"] += 1
        return response
    except Exception as e:
        metrics_store["total_errors"] += 1
        raise e
    finally:
        process_time = time.time() - start_time
        metrics_store["total_latency_seconds"] += process_time

# 1. Mandatory Health Check Endpoint
@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact is missing or not loaded.")
    return {"status": "healthy", "model_loaded": True}

# 2. Operational Monitoring Endpoint
@app.get("/metrics")
def get_metrics():
    total_reqs = metrics_store["total_requests"]
    avg_latency = (metrics_store["total_latency_seconds"] / total_reqs) if total_reqs > 0 else 0.0
    
    return {
        "throughput_total_requests": total_reqs,
        "operational_total_errors": metrics_store["total_errors"],
        "average_response_latency_seconds": round(avg_latency, 4),
        "system_status": "Active"
    }

# 3. Mandatory Prediction Endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction service unavailable: Model not loaded.")
    
    try:
        input_dict = customer.model_dump()
        input_df = pd.DataFrame([input_dict])
        
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
        
        return {
            "churn_prediction": prediction,
            "churn_probability": round(probability, 4),
            "status": "Success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")