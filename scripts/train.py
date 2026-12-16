"""Train, calibrate, evaluate and set the decision threshold for one case.

Usage:
    python scripts/train.py readmission
    python scripts/train.py churn
    python scripts/train.py churn_leaky      # comparison only: metrics, no model
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskmodel import evaluate as ev  # noqa: E402
from riskmodel.cases import CASES  # noqa: E402
from riskmodel.labels import LABELS  # noqa: E402
from riskmodel.model import RiskModel, logistic_baseline  # noqa: E402

SEED = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split(df, case):
    """60% train, 20% validation (early stopping, calibration, threshold choice),
    20% test (touched once, for the reported numbers)."""
    if case.group:
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        rest_i, test_i = next(g1.split(df, groups=df[case.group]))
        rest, test = df.iloc[rest_i], df.iloc[test_i]
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
        tr_i, va_i = next(g2.split(rest, groups=rest[case.group]))
        train, valid = rest.iloc[tr_i], rest.iloc[va_i]
        assert not set(train[case.group]) & set(test[case.group]), "patient leak"
        assert not set(train[case.group]) & set(valid[case.group]), "patient leak"
    else:
        rest, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[case.target])
        train, valid = train_test_split(rest, test_size=0.25, random_state=SEED,
                                        stratify=rest[case.target])
    return train, valid, test


def drivers(model, test, case, n=20_000):
    sample = test.sample(min(n, len(test)), random_state=SEED)
    shap = model.contributions(sample)
    X = model.prepare(sample)
    rows = []
    for f in model.features:
        direction = "categorical"
        if f in case.numeric:
            ok = X[f].notna()
            rho = spearmanr(X.loc[ok, f], shap.loc[ok, f]).statistic if ok.sum() > 10 else 0
            direction = "raises risk" if rho > 0.2 else "lowers risk" if rho < -0.2 else "mixed"
        rows.append(dict(feature=f, label=LABELS.get(f, f), mean_abs_shap=float(shap[f].abs().mean()),
                         direction=direction))
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def main(name):
    case = CASES[name]
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(case.data)
    train, valid, test = split(df, case)
    log(f"{name}: {len(df):,} rows; train {len(train):,}, valid {len(valid):,}, test {len(test):,}; "
        f"base rate {df[case.target].mean():.4f}")

    ytr, yva, yte = (s[case.target].to_numpy() for s in (train, valid, test))

    lr = logistic_baseline(case.numeric, case.categorical)
    lr.fit(train[case.numeric + case.categorical], ytr)
    p_lr = lr.predict_proba(test[case.numeric + case.categorical])[:, 1]
    log("logistic baseline fitted")

    model = RiskModel(name, case.numeric, case.categorical).fit(train, ytr, valid, yva)
    p_raw, p_cal = model.raw_score(test), model.predict(test)
    log(f"gradient boosting fitted ({model.booster.best_iteration_} trees)")

    results = dict(
        case=name, title=case.title,
        rows=dict(total=len(df), train=len(train), valid=len(valid), test=len(test)),
        base_rate=float(df[case.target].mean()),
        models={
            "logistic_regression": ev.metrics(yte, p_lr),
            "gradient_boosting_raw": ev.metrics(yte, p_raw),
            "gradient_boosting_calibrated": ev.metrics(yte, p_cal),
        },
        trees=int(model.booster.best_iteration_),
    )
    for k, v in results["models"].items():
        log(f"{k}: AUC {v['auc']:.4f}, PR-AUC {v['pr_auc']:.4f}, Brier {v['brier']:.4f}")

    if case.comparison_only:
        json.dump(results, open(out / "metrics.json", "w"), indent=2)
        log("comparison case: done")
        return

    # Calibration
    tables = {"Gradient boosting, calibrated": ev.calibration_table(yte, p_cal),
              "Gradient boosting, raw": ev.calibration_table(yte, p_raw),
              "Logistic regression": ev.calibration_table(yte, p_lr)}
    pd.concat({k: v for k, v in tables.items()}, names=["model"]).to_csv(out / "calibration.csv")
    ev.plot_calibration(tables, out / "calibration.png", f"Calibration on the test set: {case.short}")

    # Decision threshold: chosen on validation, reported on test
    p_va = model.predict(valid)
    chosen = ev.best_threshold(yva, p_va, case.cost_per_intervention, case.value_per_prevented,
                               case.effect)
    model.threshold = chosen["threshold"]
    targeted = p_cal >= model.threshold
    net_test = (case.effect * case.value_per_prevented * yte[targeted].sum()
                - case.cost_per_intervention * targeted.sum())
    test_best = ev.best_threshold(yte, p_cal, case.cost_per_intervention, case.value_per_prevented,
                                  case.effect)
    everyone = (case.effect * case.value_per_prevented * yte.sum()
                - case.cost_per_intervention * len(yte))
    results["decision"] = dict(
        intervention=case.intervention, currency=case.currency,
        cost_per_intervention=case.cost_per_intervention,
        value_per_prevented=case.value_per_prevented, effect=case.effect,
        threshold_from_validation=model.threshold,
        breakeven_probability=chosen["breakeven_probability"],
        test_share_targeted=float(targeted.mean()),
        test_outcomes_reached_share=float(yte[targeted].sum() / yte.sum()),
        test_net_value=float(net_test),
        test_net_value_per_1000=float(net_test / len(yte) * 1000),
        test_net_value_treat_everyone_per_1000=float(everyone / len(yte) * 1000),
        test_best_possible_threshold=test_best,
    )
    sens = []
    curves = {}
    for v in case.value_range:
        b = ev.best_threshold(yte, p_cal, case.cost_per_intervention, v, case.effect)
        sens.append(dict(value_per_prevented=v, **b))
        label = f"{case.currency}{v:,.0f} per prevented {case.outcome_noun}"
        curves[label] = (ev.net_value_curve(yte, p_cal, case.cost_per_intervention, v, case.effect),
                         v == case.value_per_prevented)
    pd.DataFrame(sens).to_csv(out / "threshold_sensitivity.csv", index=False)
    marker = dict(share_targeted=float(targeted.mean()), threshold=model.threshold,
                  net_value_per_1000=float(net_test / len(yte) * 1000))
    ev.plot_net_value(curves, marker, out / "net_value.png",
                      f"Expected net value of {case.intervention}", case.currency)
    log(f"threshold {model.threshold:.3f}: targets {targeted.mean():.1%}, "
        f"net {net_test / len(yte) * 1000:,.0f} per 1,000")

    # Drivers
    drv = drivers(model, test, case)
    drv.to_csv(out / "drivers.csv", index=False)
    ev.plot_drivers(drv, out / "drivers.png", f"What drives predicted {case.short} risk")

    Path("models").mkdir(exist_ok=True)
    model.save(Path("models") / f"{name}.joblib")
    Path("data/batches").mkdir(parents=True, exist_ok=True)
    test.to_parquet(Path("data/batches") / f"{name}_test.parquet", index=False)
    json.dump(results, open(out / "metrics.json", "w"), indent=2)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
