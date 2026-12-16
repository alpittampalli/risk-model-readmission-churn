"""UCI Diabetes 130-US Hospitals (1999-2008): 30-day readmission features.

Follows Strack et al. (2014) in dropping encounters that ended in death or
hospice, since those patients cannot be readmitted. The data carries no dates,
so a time-based split is impossible; the pipeline splits by patient instead,
keeping every encounter of a patient on one side of the split.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")

# Discharge dispositions: expired (11, 19, 20, 21) or hospice (13, 14).
EXCLUDED_DISPOSITIONS = {11, 13, 14, 19, 20, 21}

MEDS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

CATEGORICAL = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "medical_specialty", "payer_code", "max_glu_serum",
    "A1Cresult", "insulin", "metformin", "change", "diabetesMed",
    "diag_1_group", "diag_2_group", "diag_3_group",
]
NUMERIC = [
    "age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "n_diabetes_meds", "n_med_changes",
]


def icd9_group(code) -> str:
    """Map an ICD-9 code to a broad chapter (the grouping Strack et al. used)."""
    if pd.isna(code):
        return "missing"
    s = str(code)
    if s.startswith(("V", "E")):
        return "other"
    x = float(s)
    if int(x) == 250:
        return "diabetes"
    if 390 <= x <= 459 or int(x) == 785:
        return "circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "digestive"
    if 800 <= x <= 999:
        return "injury"
    if 710 <= x <= 739:
        return "musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "genitourinary"
    if 140 <= x <= 239:
        return "neoplasms"
    return "other"


def build() -> pd.DataFrame:
    d = pd.read_csv(RAW / "diabetic_data.csv", na_values="?", low_memory=False)
    d = d[~d.discharge_disposition_id.isin(EXCLUDED_DISPOSITIONS)].copy()

    d["readmit_30d"] = (d.readmitted == "<30").astype(int)
    d["age_years"] = d.age.str.extract(r"\[(\d+)-").astype(float)[0] + 5
    for i in (1, 2, 3):
        d[f"diag_{i}_group"] = d[f"diag_{i}"].map(icd9_group)
    d["n_diabetes_meds"] = (d[MEDS] != "No").sum(axis=1)
    d["n_med_changes"] = d[MEDS].isin(["Up", "Down"]).sum(axis=1)

    top_spec = d.medical_specialty.value_counts().index[:15]
    d["medical_specialty"] = np.where(d.medical_specialty.isin(top_spec), d.medical_specialty,
                                      np.where(d.medical_specialty.isna(), "missing", "other"))
    for c in CATEGORICAL:
        d[c] = d[c].astype("string").fillna("missing").astype("category")

    return d[["encounter_id", "patient_nbr", "readmit_30d"] + NUMERIC + CATEGORICAL].reset_index(drop=True)
