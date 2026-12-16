"""Build a deliberately shifted batch for each case, to show the drift checks fire.

These batches are subsets of the held-out test set chosen to differ from the
training population. They are a demonstration of monitoring, not real new data.

    readmission: only patients aged 70 and over
    churn:       only subscribers who did not listen in the first week of March
"""

from pathlib import Path

import pandas as pd

B = Path("data/batches")
r = pd.read_parquet(B / "readmission_test.parquet")
r[r.age_years >= 70].to_parquet(B / "readmission_shifted_age70plus.parquet", index=False)
c = pd.read_parquet(B / "churn_test.parquet")
c[c.log_active_days == 0].to_parquet(B / "churn_shifted_no_listening.parquet", index=False)
print("wrote shifted demo batches")
