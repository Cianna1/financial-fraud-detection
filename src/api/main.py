import sys
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Request
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from tenacity import RetryError, retry, stop_after_attempt, wait_fixed
from tensorflow.keras.models import load_model
import uvicorn

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from engine.rules import evaluate_transaction

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

model, threshold = joblib.load(MODELS_DIR / "fraud_detector.pkl")
mlp_model = load_model(MODELS_DIR / "mlp_model.keras")
scaler = joblib.load(MODELS_DIR / "mlp_scaler_v2.pkl")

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
def safe_predict(xgb_model, data):
    return xgb_model.predict_proba(data)[:, 1]


@app.post("/predict")
@limiter.limit("10/minute")
def predict(transaction: Transaction, request: Request):
    values = [getattr(transaction, col) for col in FEATURE_COLUMNS]
    input_array = np.array([values])

    try:
        prob_xgb = float(safe_predict(model, input_array)[0])
    except RetryError:
        prob_xgb = 0.0

    input_scaled = scaler.transform(input_array)
    prob_mlp = float(mlp_model.predict(input_scaled, verbose=0)[0][0])
    final_prob = 0.7 * prob_xgb + 0.3 * prob_mlp

    transaction_dict = transaction.model_dump()
    transaction_dict["__id__"] = str(np.random.randint(1e6))
    rule_result = evaluate_transaction(transaction_dict)

    is_fraud = int(final_prob >= threshold)
    risk = "high" if final_prob >= 0.8 else "medium" if final_prob >= 0.5 else "low"

    return {
        "is_fraud": is_fraud,
        "final_fraud_probability": round(final_prob, 6),
        "risk_level": risk,
        "prob_xgb": round(prob_xgb, 6),
        "prob_mlp": round(prob_mlp, 6),
        "rule_engine_result": rule_result,
    }


def train_and_save(csv_path: Path, output_path: Path) -> None:
    import pandas as pd
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier

    data = pd.read_csv(csv_path)
    X = data.drop(columns=["Time", "Class"])
    y = data["Class"]

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=5,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    xgb.fit(X_train, y_train)
    y_pred_prob = xgb.predict_proba(X_test)[:, 1]

    best_f1 = 0.0
    best_threshold = 0.5
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_pred = (y_pred_prob >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

    y_pred_final = (y_pred_prob >= best_threshold).astype(int)
    print("Precision:", precision_score(y_test, y_pred_final))
    print("Recall:", recall_score(y_test, y_pred_final))
    print("F1-Score:", f1_score(y_test, y_pred_final))
    print("AUC-ROC:", roc_auc_score(y_test, y_pred_prob))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((xgb, best_threshold), output_path)


if __name__ == "__main__":
    import nest_asyncio

    nest_asyncio.apply()
    uvicorn.run(app, host="0.0.0.0", port=8000)
