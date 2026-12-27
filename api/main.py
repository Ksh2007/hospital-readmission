"""FastAPI service: single-patient and batch 30-day readmission risk."""
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

from src.features import EXPIRED_HOSPICE, ID_COLS, NUM_COLS, prepare

MODELS = Path(__file__).resolve().parents[1] / "models"
bundle = joblib.load(MODELS / "readmission_model.joblib")
booster = XGBClassifier()
booster.load_model(MODELS / "xgb_model.json")
app = FastAPI(title="Readmission risk API", description="Learning project. Not for clinical use.")

# One representative ICD-9 code for each diagnosis group
DIAG_CODES = {"Circulatory": "428", "Diabetes": "250", "Respiratory": "486", "Digestive": "560",
              "Genitourinary": "599", "Injury": "820", "Musculoskeletal": "715",
              "Neoplasm": "162", "Other": "276"}


class Patient(BaseModel):
    age_group: Literal["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)",
                       "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
    gender: Literal["Female", "Male"]
    time_in_hospital: int = Field(ge=1, le=14)
    number_inpatient: int = Field(ge=0, le=30)
    number_emergency: int = Field(ge=0, le=80)
    number_outpatient: int = Field(ge=0, le=50)
    number_diagnoses: int = Field(ge=1, le=16)
    num_medications: int = Field(ge=1, le=81)
    num_lab_procedures: int = Field(ge=0, le=132)
    num_procedures: int = Field(ge=0, le=6)
    primary_diagnosis: Literal["Circulatory", "Diabetes", "Respiratory", "Digestive", "Genitourinary",
                               "Injury", "Musculoskeletal", "Neoplasm", "Other"]
    discharge_disposition_id: Literal[1, 2, 3, 6, 22]
    a1c_result: Literal["None", "Norm", ">7", ">8"]
    insulin: Literal["No", "Steady", "Up", "Down"]


def to_row(p: Patient) -> pd.DataFrame:
    row = dict(bundle["defaults"])
    data = p.model_dump()
    row.update({k: v for k, v in data.items() if k in row})
    row["age"] = p.age_group
    row["diag_1"] = DIAG_CODES[p.primary_diagnosis]
    row["A1Cresult"] = p.a1c_result
    meds = bundle["raw_columns"]
    meds = meds[meds.index("metformin"):meds.index("metformin-pioglitazone") + 1]
    row["diabetesMed"] = "Yes" if any(row[m] != "No" for m in meds) else "No"
    row["change"] = "Ch" if any(row[m] in ("Up", "Down") for m in meds) else "No"
    return pd.DataFrame([row], columns=bundle["raw_columns"])


def predict_raw(rows: pd.DataFrame) -> np.ndarray:
    return booster.predict_proba(bundle["preprocessor"].transform(prepare(rows)))[:, 1]


@app.get("/")
def root():
    return {"message": "Readmission risk API. See /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient):
    prob = float(predict_raw(to_row(patient))[0])
    percentile = int(np.searchsorted(bundle["val_quantiles"], prob, side="right")) - 1
    return {"probability": round(prob, 4), "flagged": prob >= bundle["threshold"],
            "percentile": min(max(percentile, 0), 100), "average": round(bundle["base_rate"], 4),
            "threshold": round(bundle["threshold"], 4)}


class Batch(BaseModel):
    records: list[dict] = Field(min_length=1, max_length=2000)


@app.post("/predict_batch")
def predict_batch(batch: Batch):
    df = pd.DataFrame(batch.records)
    missing = [c for c in bundle["raw_columns"] if c not in df]
    if missing:
        raise HTTPException(422, f"Missing columns: {missing}")
    ids = df["encounter_id"].tolist() if "encounter_id" in df else list(range(1, len(df) + 1))
    rows = df[bundle["raw_columns"]].replace({"?": None})
    try:
        for c in NUM_COLS + ID_COLS:
            rows[c] = pd.to_numeric(rows[c]).astype(int)
        keep = ~rows.discharge_disposition_id.isin(EXPIRED_HOSPICE)
        if not keep.any():
            raise ValueError("every row is an expired or hospice discharge")
        probs = predict_raw(rows[keep])
    except (ValueError, TypeError) as err:
        raise HTTPException(422, f"Could not read the rows: {err}")
    out = [{"encounter_id": i, "probability": round(float(p), 4), "flagged": bool(p >= bundle["threshold"])}
           for i, p in zip([i for i, k in zip(ids, keep) if k], probs)]
    return {"results": sorted(out, key=lambda r: -r["probability"]), "skipped": int((~keep).sum())}
