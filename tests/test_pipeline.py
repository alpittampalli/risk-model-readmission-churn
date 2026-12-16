"""Checks that guard the properties the README claims. Run: pytest -q"""

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from riskmodel import data_churn  # noqa: E402
from riskmodel.api import app  # noqa: E402

needs_data = pytest.mark.skipif(not (ROOT / "data/churn_clean.parquet").exists(),
                                reason="data not built")
needs_models = pytest.mark.skipif(not (ROOT / "models/churn.joblib").exists(),
                                  reason="models not trained")


@needs_data
def test_churn_population_was_active_at_decision_date():
    df = pd.read_parquet(ROOT / "data/churn_clean.parquet")
    # Every subscriber's plan runs past the decision date, so no outcome can be in the features.
    assert (df.days_until_expiry > 0).all()
    assert (df.days_until_expiry < data_churn.RENEWAL_WINDOW_DAYS).all()
    # Nobody's last transaction is on or after the decision date.
    assert (df.days_since_last_tx.dropna() > 0).all()


@needs_data
def test_churn_logs_window_is_before_decision_date():
    df = pd.read_parquet(ROOT / "data/churn_clean.parquet")
    days = (pd.Timestamp(data_churn.CLEAN_DECISION_DATE) - pd.Timestamp(data_churn.LOG_START)).days
    assert df.log_active_days.max() <= days


@needs_data
def test_readmission_excludes_death_and_hospice():
    df = pd.read_parquet(ROOT / "data/readmission.parquet")
    codes = set(df.discharge_disposition_id.astype(str))
    assert not codes & {"11", "13", "14", "19", "20", "21"}


@needs_models
def test_api_scores_partial_records():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/score/churn", json={"records": [
        {"last_auto_renew": 0, "days_until_expiry": 30, "log_active_days": 0},
        {"last_auto_renew": 1, "days_until_expiry": 30, "log_active_days": 7, "log_hours": 20},
    ]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert len(res) == 2 and all(0 <= x["risk"] <= 1 for x in res)
    assert client.post("/score/unknown", json={"records": [{}]}).status_code == 404
