import os, sys
from pathlib import Path   
import pandas as pd
from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent))
from api.schema import TripRequest, TripResponse, BatchTripRequest, BatchTripResponse, HealthResponse
from predict import load_model, predict, _model

app = FastAPI(title="NYC TLC Tip Predictor")
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

@app.on_event("startup")
def startup():
        load_model(MODEL_PATH)
        
@app.get("/healthz", response_model=HealthResponse)
def health():
    from predict import _model as m
    return HealthResponse(status="ok", model_loaded=m is not None)

@app.post("/predict", response_model=TripResponse)
def predict_single(trip: TripRequest):
    try:
        df=pd.DataFrame([trip.model_dump()])
        result=predict(df)
        return TripResponse(**result[0])
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

@app.post("/predict/batch", response_model=BatchTripResponse)
def predict_batch(request: BatchTripRequest):
    try:
        df = pd.DataFrame([t.model_dump() for t in request.trips])
        results = predict(df)
        return BatchTripResponse(predictions=[TripResponse(**r) for r in results], count=len(results))
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))