import joblib
import pandas as pd
from pathlib import Path

_model = None

def load_model(path="models/model.joblib"):
    global _model
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Model file not found: {resolved}")
    _model = joblib.load(resolved)
    print(f"[predict] Pipeline loaded from {resolved}")

def predict(df):
    if _model is None:
        load_model()
    # Pipeline handles ALL feature engineering internally
    # Raw DataFrame goes in, predictions come out
    probas = _model.predict_proba(df)[:, 1]
    labels = _model.predict(df)
    return [
        {"tipped": bool(l), "tip_probability": round(float(p), 4)}
        for l, p in zip(labels, probas)
    ]