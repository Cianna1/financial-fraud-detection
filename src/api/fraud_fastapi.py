import sys
from pathlib import Path

import numpy as np
from joblib import load
from keras.models import load_model
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from tenacity import RetryError, retry, stop_after_attempt, wait_fixed

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from engine.rules import evaluate_transaction

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

xgb_pipeline = load(MODELS_DIR / "xgboost_pipeline.pkl")
xgb_threshold = load(MODELS_DIR / "xgboost_threshold.pkl")
mlp_model = load_model(MODELS_DIR / "mlp_model.keras")
scaler = load(MODELS_DIR / "mlp_scaler_v2.pkl")

from fastapi import FastAPI, Request
from pydantic import BaseModel
import uvicorn

app = FastAPI()

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

Instrumentator().instrument(app).expose(app)


class Transaction(BaseModel):
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


@retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
def safe_predict(model, data):
    return model.predict_proba(data)[:, 1]


@app.post("/predict")
@limiter.limit("10/minute")
def predict(transaction: Transaction, request: Request):
    try:
        values = [getattr(transaction, col) for col in FEATURE_COLUMNS]
        data = np.array([values])
        prob = float(safe_predict(xgb_pipeline, data)[0])
    except RetryError:
        return {"error": "模型预测失败，请稍后重试", "is_fraud": None}

    tx_dict = transaction.model_dump()
    tx_dict["__id__"] = str(np.random.randint(1e6))
    rule_result = evaluate_transaction(tx_dict)

    is_fraud = int(prob >= xgb_threshold)
    risk = "high" if prob >= 0.8 else "medium" if prob >= 0.5 else "low"

    scaled = scaler.transform(data)
    mlp_prob = float(mlp_model.predict(scaled, verbose=0)[0][0])

    return {
        "is_fraud": is_fraud,
        "fraud_probability": prob,
        "risk_level": risk,
        "rule_engine_result": rule_result,
        "mlp_probability": mlp_prob,
        "mlp_auc_threshold": 0.5,
    }


if __name__ == "__main__":
    import nest_asyncio
    import requests

    nest_asyncio.apply()
    uvicorn.run(app, host="0.0.0.0", port=8000)

    url = "http://127.0.0.1:8000/predict"
    sample = {col: 0.0 for col in FEATURE_COLUMNS}
    sample.update({"V1": -1.23, "Amount": 100.0})
    response = requests.post(url, json=sample, timeout=10)
    print(response.json())
