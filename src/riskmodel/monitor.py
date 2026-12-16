"""Drift checks run by every scoring job.

Population Stability Index (PSI) compares a new batch's distribution with the
training reference stored in the model. Common rule of thumb: below 0.1 is
stable, 0.1 to 0.25 is worth a look, above 0.25 means the batch differs enough
that the model's scores should not be trusted without review.
"""

import numpy as np
import pandas as pd

from .model import _shares_numeric

WATCH, ALERT = 0.10, 0.25


def psi(expected, actual, eps=1e-4):
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(model, batch: pd.DataFrame, scores) -> dict:
    X = model.prepare(batch)
    ref = model.reference
    rows = []
    for c, r in ref["numeric"].items():
        rows.append((c, psi(r["shares"], _shares_numeric(X[c], r["edges"]))))
    for c, r in ref["categorical"].items():
        cur = X[c].astype("string").value_counts(normalize=True).to_dict()
        keys = set(r) | set(cur)
        rows.append((c, psi([r.get(k, 0) for k in keys], [cur.get(k, 0) for k in keys])))
    score_psi = psi(ref["score"]["shares"], _shares_numeric(pd.Series(scores), ref["score"]["edges"]))
    features = sorted(rows, key=lambda x: -x[1])

    def status(v):
        return "alert" if v > ALERT else "watch" if v > WATCH else "stable"

    return dict(
        n_records=int(len(batch)),
        mean_score=float(np.mean(scores)),
        score_psi=score_psi,
        score_status=status(score_psi),
        features_alert=[c for c, v in features if v > ALERT],
        features_watch=[c for c, v in features if WATCH < v <= ALERT],
        feature_psi={c: round(v, 4) for c, v in features},
    )
