"""A small scoring API. Loads both models at startup and scores records on request.

Run:
    uvicorn riskmodel.api:app --app-dir src --port 8000

Example:
    curl -X POST localhost:8000/score/churn -H 'content-type: application/json' \\
         -d '{"records": [{"last_auto_renew": 0, "days_until_expiry": 30, "log_active_days": 1}]}'

Fields the model expects but a record omits are treated as missing, the same way
the batch job treats them.
"""

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .model import RiskModel

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
app = FastAPI(title="Readmission and churn risk scoring")
_models: dict[str, RiskModel] = {}


def get_model(case: str) -> RiskModel:
    if case not in ("readmission", "churn"):
        raise HTTPException(404, f"unknown case '{case}'")
    if case not in _models:
        path = MODEL_DIR / f"{case}.joblib"
        if not path.exists():
            raise HTTPException(503, f"model not trained yet: run scripts/train.py {case}")
        _models[case] = RiskModel.load(path)
    return _models[case]


class ScoreRequest(BaseModel):
    records: list[dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok", "models": sorted(p.stem for p in MODEL_DIR.glob("*.joblib"))}


@app.post("/score/{case}")
def score(case: str, req: ScoreRequest):
    if not req.records:
        raise HTTPException(422, "no records")
    model = get_model(case)
    df = pd.DataFrame(req.records)
    risk = model.predict(df)
    return {
        "case": case,
        "threshold": model.threshold,
        "results": [{"risk": round(float(r), 4), "target": bool(r >= model.threshold)} for r in risk],
    }
