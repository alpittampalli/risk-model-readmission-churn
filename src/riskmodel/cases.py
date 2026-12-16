"""Per-case settings. Every number marked 'assumption' is stated in the README
and varied in the sensitivity analysis."""

from dataclasses import dataclass, field


@dataclass
class Case:
    name: str
    title: str
    short: str
    data: str
    target: str
    group: str | None  # split column that must not straddle train and test
    id_col: str
    numeric: list
    categorical: list
    intervention: str
    outcome_noun: str  # what the intervention prevents
    currency: str
    cost_per_intervention: float  # assumption
    value_per_prevented: float  # assumption
    effect: float  # assumption: share of targeted outcomes the intervention prevents
    value_range: list = field(default_factory=list)
    comparison_only: bool = False


READMISSION_NUM = [
    "age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "n_diabetes_meds", "n_med_changes",
]
READMISSION_CAT = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "medical_specialty", "payer_code", "max_glu_serum",
    "A1Cresult", "insulin", "metformin", "change", "diabetesMed",
    "diag_1_group", "diag_2_group", "diag_3_group",
]
CHURN_NUM = [
    "n_transactions", "n_cancels", "share_auto_renew", "mean_amount_paid", "mean_discount",
    "days_since_first_tx", "days_until_expiry", "days_since_last_tx", "last_list_price",
    "last_amount_paid", "last_auto_renew", "last_is_cancel", "log_active_days", "log_hours",
    "log_unique_songs", "log_plays", "log_share_completed", "log_share_skipped_early", "age",
    "days_since_registration",
]
CHURN_CAT = ["city", "gender", "registered_via", "last_payment_method", "last_plan_days"]

CASES = {
    "readmission": Case(
        name="readmission",
        title="Healthcare: 30-day hospital readmission",
        short="readmission",
        data="data/readmission.parquet",
        target="readmit_30d",
        group="patient_nbr",
        id_col="encounter_id",
        numeric=READMISSION_NUM,
        categorical=READMISSION_CAT,
        intervention="post-discharge care-transition outreach",
        outcome_noun="readmission",
        currency="$",
        cost_per_intervention=400.0,
        value_per_prevented=15_000.0,
        effect=0.20,
        value_range=[5_000, 10_000, 15_000, 20_000, 25_000],
    ),
    "churn": Case(
        name="churn",
        title="Tech: subscriber churn (KKBox, as of 2017-03-08)",
        short="churn",
        data="data/churn_clean.parquet",
        target="is_churn",
        group=None,
        id_col="msno",
        numeric=CHURN_NUM,
        categorical=CHURN_CAT,
        intervention="retention offer (one free month)",
        outcome_noun="churn",
        currency="NT$",
        cost_per_intervention=149.0,
        value_per_prevented=894.0,
        effect=0.30,
        value_range=[447, 894, 1341, 1788],
    ),
    "churn_leaky": Case(
        name="churn_leaky",
        title="Tech: subscriber churn, leaky competition-style features (comparison only)",
        short="churn (leaky)",
        data="data/churn_leaky.parquet",
        target="is_churn",
        group=None,
        id_col="msno",
        numeric=CHURN_NUM,
        categorical=CHURN_CAT,
        intervention="",
        outcome_noun="churn",
        currency="NT$",
        cost_per_intervention=149.0,
        value_per_prevented=894.0,
        effect=0.30,
        comparison_only=True,
    ),
}
