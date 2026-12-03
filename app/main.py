import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

class CustomerInput(BaseModel):
    age: int = Field(..., ge=18, le=100)
    job: str
    education: str
    balance: float
    campaign: int = Field(..., ge=1)
    extra_features: Optional[Dict[str, Any]] = None

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    path = os.getenv('MODEL_PATH', 'artifacts/best_model.joblib')
    if not os.path.exists(path):
        raise RuntimeError(f'Model file not found at {path}')
    model = joblib.load(path)
    yield

app = FastAPI(title='Bank Subscription API', version='1.0.0', lifespan=lifespan)

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': model is not None}

@app.post('/predict')
def predict(data: CustomerInput):
    if model is None:
        raise HTTPException(status_code=503, detail='Model not loaded')
    payload = data.model_dump(exclude={'extra_features'})
    if data.extra_features:
        payload.update(data.extra_features)
    df = pd.DataFrame([payload])
    pred = int(model.predict(df)[0])
    result = {'subscribed': 'yes' if pred == 1 else 'no', 'prediction': pred}
    if hasattr(model, 'predict_proba'):
        result['subscription_probability'] = round(float(model.predict_proba(df)[0][1]), 4)
    return result
