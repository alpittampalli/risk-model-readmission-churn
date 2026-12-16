"""Batch scoring job: score a table of records, flag who to target, and check
the batch for drift against the training data.

Usage:
    python scripts/score.py readmission data/batches/readmission_test.parquet
    python scripts/score.py churn path/to/new_batch.parquet --name march_week2

Writes:
    outputs/<case>/<name>_scores.parquet     one row per record: id, risk, target flag
    results/<case>/monitoring_<name>.json    drift report (PSI per feature and score)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskmodel.cases import CASES  # noqa: E402
from riskmodel.model import RiskModel  # noqa: E402
from riskmodel.monitor import drift_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["readmission", "churn"])
    ap.add_argument("input")
    ap.add_argument("--name", default=None, help="label for this batch (default: input file stem)")
    args = ap.parse_args()

    case = CASES[args.case]
    model = RiskModel.load(Path("models") / f"{args.case}.joblib")
    batch = pd.read_parquet(args.input)
    name = args.name or Path(args.input).stem

    risk = model.predict(batch)
    scores = pd.DataFrame({case.id_col: batch[case.id_col].to_numpy(), "risk": risk,
                           "target": risk >= model.threshold})
    out = Path("outputs") / args.case
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / f"{name}_scores.parquet", index=False)

    report = dict(batch=name, threshold=model.threshold, n_targeted=int(scores.target.sum()),
                  **drift_report(model, batch, risk))
    res = Path("results") / args.case
    res.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(res / f"monitoring_{name}.json", "w"), indent=2)

    print(f"{args.case}/{name}: scored {len(scores):,}; targeting {report['n_targeted']:,} "
          f"(risk >= {model.threshold:.3f})")
    print(f"score PSI {report['score_psi']:.3f} ({report['score_status']}); "
          f"alerts: {report['features_alert'] or 'none'}; watch: {report['features_watch'] or 'none'}")


if __name__ == "__main__":
    main()
