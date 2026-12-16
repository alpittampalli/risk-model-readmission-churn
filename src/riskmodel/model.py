"""The deployable model: a calibrated gradient-boosted classifier plus everything
the scoring job needs (feature list, category levels, decision threshold, and
the training reference distributions used for drift checks)."""

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

LGBM_PARAMS = dict(
    n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_jobs=2, verbose=-1, random_state=42,
)


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logistic_baseline(numeric, categorical):
    """Logistic regression on one-hot categories and log-scaled, standardized numerics."""
    num = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        FunctionTransformer(signed_log1p),
        StandardScaler(),
    )
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)
    pre = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])
    return make_pipeline(pre, LogisticRegression(max_iter=3000, C=1.0))


@dataclass
class RiskModel:
    case: str
    numeric: list
    categorical: list
    levels: dict = field(default_factory=dict)
    booster: LGBMClassifier | None = None
    calibrator: IsotonicRegression | None = None
    threshold: float | None = None
    reference: dict = field(default_factory=dict)

    @property
    def features(self):
        return self.numeric + self.categorical

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce a raw record table to the training schema. Unseen categories
        become 'missing'; absent columns become missing values."""
        X = pd.DataFrame(index=df.index)
        for c in self.numeric:
            X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
        for c in self.categorical:
            vals = df[c].astype("string") if c in df else pd.Series("missing", index=df.index)
            vals = vals.fillna("missing").where(vals.isin(self.levels[c]), "missing")
            X[c] = pd.Categorical(vals, categories=self.levels[c])
        return X

    def fit(self, train: pd.DataFrame, y_train, valid: pd.DataFrame, y_valid):
        self.levels = {c: sorted(set(train[c].astype("string").fillna("missing")) | {"missing"})
                       for c in self.categorical}
        Xt, Xv = self.prepare(train), self.prepare(valid)
        self.booster = LGBMClassifier(**LGBM_PARAMS)
        self.booster.fit(Xt, y_train, eval_set=[(Xv, y_valid)], eval_metric="binary_logloss",
                         callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        # Isotonic calibration on the validation set, so a score of 0.3 means
        # about 30% of such people have the outcome. The decision step relies on it.
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.calibrator.fit(self.raw_score(valid), y_valid)
        self.reference = reference_distributions(Xt, self.predict(train), self.numeric,
                                                 self.categorical)
        return self

    def raw_score(self, df):
        return self.booster.predict_proba(self.prepare(df))[:, 1]

    def predict(self, df):
        return self.calibrator.predict(self.raw_score(df))

    def contributions(self, df):
        """Per-feature SHAP values (log-odds scale) from LightGBM's TreeSHAP."""
        out = self.booster.predict(self.prepare(df), pred_contrib=True)
        return pd.DataFrame(out[:, :-1], columns=self.features, index=df.index)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "RiskModel":
        return joblib.load(path)


def reference_distributions(X, scores, numeric, categorical, bins=10):
    """Training-time bin edges and shares for each feature and for the score,
    stored with the model so each scoring run can measure drift against them."""
    ref = {"numeric": {}, "categorical": {}}
    for c in numeric:
        v = X[c].dropna().to_numpy()
        edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1))) if len(v) else np.array([0.0])
        ref["numeric"][c] = dict(edges=edges, shares=_shares_numeric(X[c], edges))
    for c in categorical:
        ref["categorical"][c] = X[c].astype("string").value_counts(normalize=True).to_dict()
    edges = np.unique(np.quantile(scores, np.linspace(0, 1, bins + 1)))
    ref["score"] = dict(edges=edges, shares=_shares_numeric(pd.Series(scores), edges))
    return ref


def _shares_numeric(s, edges):
    v = pd.to_numeric(s, errors="coerce")
    missing = v.isna().mean()
    inner = edges[1:-1] if len(edges) > 2 else []
    idx = np.searchsorted(inner, v.dropna().to_numpy(), side="right")
    counts = np.bincount(idx, minlength=len(inner) + 1) / max(len(v), 1)
    return np.append(counts, missing)
