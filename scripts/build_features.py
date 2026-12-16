"""Build the feature tables for every case from the raw files in data/raw/.

Usage:
    python scripts/build_features.py

Expects in data/raw/:
    diabetic_data.csv                       UCI Diabetes 130-US Hospitals (scripts/get_data.sh)
    train_v2.csv, members_v3.csv,
    transactions_v2.csv, user_logs_v2.csv   KKBox Churn Prediction Challenge (Kaggle; see README)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskmodel import data_churn, data_readmission  # noqa: E402

Path("data").mkdir(exist_ok=True)
r = data_readmission.build()
r.to_parquet("data/readmission.parquet", index=False)
print(f"readmission: {len(r):,} encounters, {r.readmit_30d.mean():.1%} readmitted within 30 days")
for version in ("clean", "leaky"):
    c = data_churn.build(version)
    c.to_parquet(f"data/churn_{version}.parquet", index=False)
    print(f"churn ({version}): {len(c):,} subscribers, {c.is_churn.mean():.1%} churned")
