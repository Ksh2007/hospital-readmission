import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, bundle

client = TestClient(app)
BASE = dict(age_group="[70-80)", gender="Female", time_in_hospital=4, number_inpatient=0,
            number_emergency=0, number_outpatient=0, number_diagnoses=8, num_medications=15,
            num_lab_procedures=44, num_procedures=1, primary_diagnosis="Circulatory",
            discharge_disposition_id=1, a1c_result="None", insulin="No")


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_more_prior_admissions_raise_risk():
    low = client.post("/predict", json=BASE).json()["probability"]
    high = client.post("/predict", json={**BASE, "number_inpatient": 6}).json()["probability"]
    assert 0 < low < high < 1


def test_bad_input_rejected():
    assert client.post("/predict", json={**BASE, "time_in_hospital": 99}).status_code == 422


def test_batch():
    row = {k: ("?" if v is None else str(v)) for k, v in bundle["defaults"].items()}
    res = client.post("/predict_batch", json={"records": [row, {**row, "discharge_disposition_id": "11"}]})
    assert res.status_code == 200
    assert len(res.json()["results"]) == 1 and res.json()["skipped"] == 1
