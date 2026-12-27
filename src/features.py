"""Feature engineering shared by training and the API, so the two cannot drift apart."""
import pandas as pd

EXPIRED_HOSPICE = [11, 13, 14, 19, 20, 21]
ID_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
NUM_COLS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]


def diag_group(code):
    if pd.isna(code) or code in ("?", ""):
        return "Missing"
    if str(code).startswith(("V", "E")):
        return "Other"
    x = float(code)
    if 250 <= x < 251: return "Diabetes"
    if 390 <= x < 460 or x == 785: return "Circulatory"
    if 460 <= x < 520 or x == 786: return "Respiratory"
    if 520 <= x < 580 or x == 787: return "Digestive"
    if 580 <= x < 630 or x == 788: return "Genitourinary"
    if 800 <= x < 1000: return "Injury"
    if 710 <= x < 740: return "Musculoskeletal"
    if 140 <= x < 240: return "Neoplasm"
    return "Other"


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Raw encounter rows (original column names and order) -> model features."""
    d = data.copy()
    for c in ["diag_1", "diag_2", "diag_3"]:
        d[c] = d[c].map(diag_group)
    d["age"] = d.age.str.extract(r"\[(\d+)-")[0].astype(int) + 5
    d["prior_visits"] = d.number_outpatient + d.number_emergency + d.number_inpatient
    meds = d.loc[:, "metformin":"metformin-pioglitazone"]
    d["n_diab_meds"] = (meds != "No").sum(axis=1)
    d["n_med_changes"] = meds.isin(["Up", "Down"]).sum(axis=1)
    drop = ["encounter_id", "patient_nbr", "readmitted", "target", "weight", "examide", "citoglipton"]
    d = d.drop(columns=[c for c in drop if c in d])
    numeric = NUM_COLS + ["age", "prior_visits", "n_diab_meds", "n_med_changes"]
    for c in d.columns:
        if c not in numeric:
            d[c] = d[c].astype(object).where(d[c].notna(), "Missing").astype(str)
    return d
