import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Readmission risk", layout="wide")
ASSETS = Path(__file__).resolve().parents[1] / "assets"
TEAL, AMBER, DIM = "#2DD4BF", "#FBBF24", "#2A2A2A"


def api_url() -> str:
    try:
        url = st.secrets["API_URL"]
    except Exception:  # no secrets file when running locally
        url = os.getenv("API_URL", "http://localhost:8000")
    return url.rstrip("/")


def call_api(path: str, payload: dict):
    try:
        r = requests.post(api_url() + path, json=payload, timeout=90)
    except requests.RequestException:
        st.error("The model service did not respond. Check that the API is running. "
                 "A free server may need a minute to wake up.")
        return None
    if not r.ok:
        st.error(f"The service rejected the request ({r.status_code}): {r.text[:300]}")
        return None
    return r.json()


def risk_panel(p: float, average: float, threshold: float, flagged: bool) -> str:
    color = AMBER if flagged else TEAL
    n = round(p * 100)
    dots = "".join(f'<i style="background:{color if i < n else DIM}"></i>' for i in range(100))
    scale = max(0.5, p * 1.1)  # right-hand end of the bar

    def marker(value, label, top):
        return (f'<div style="position:absolute;left:{value / scale:.1%};top:-4px;height:20px;'
                f'border-left:2px solid #F2F2F2"></div><div style="position:absolute;'
                f'left:{value / scale:.1%};top:{top}px;font-size:12px;color:#A3A3A3;'
                f'white-space:nowrap">{label} {value:.0%}</div>')

    status = "Flag for follow-up" if flagged else "Below the follow-up cut-off"
    return f"""
<style>.dots{{display:grid;grid-template-columns:repeat(20,1fr);gap:5px;margin:20px 0 4px}}
.dots i{{aspect-ratio:1;border-radius:50%}}</style>
<div style="font-size:72px;font-weight:700;line-height:1;color:{color}">{p:.0%}</div>
<div style="font-size:18px;margin-top:6px">{status}</div>
<div class="dots" role="img" aria-label="{n} of 100 dots highlighted">{dots}</div>
<div style="color:#A3A3A3;font-size:13px">About {n} in 100 similar patients, if the estimate is right.</div>
<div style="position:relative;height:12px;background:{DIM};border-radius:6px;margin:28px 0 48px">
  <div style="width:{p / scale:.1%};height:100%;background:{color};border-radius:6px"></div>
  {marker(average, "average", 18)}{marker(threshold, "cut-off", 34)}
</div>"""


def follow_ups(d: dict) -> list[str]:
    """Ideas taken from the EDA findings in the notebook. They have not been tested."""
    ideas = []
    if d["number_inpatient"] or d["number_emergency"]:
        ideas.append("Nurse call within 48 to 72 hours and medication reconciliation (earlier admissions or ED visits).")
    if d["discharge_disposition_id"] != 1 and d["discharge_disposition_id"] != 6:
        ideas.append("Warm handoff and a shared care plan with the receiving facility.")
    if d["insulin"] in ("Up", "Down"):
        ideas.append("Early glucose check-in after the insulin change.")
    if d["a1c_result"] == "None":
        ideas.append("Review whether an A1C test is needed. A missing test does not mean low risk.")
    if d["age_group"] == "[20-30)":
        ideas.append("Self-management and adherence support.")
    if d["age_group"] in ("[70-80)", "[80-90)", "[90-100)"):
        ideas.append("Check caregiver support, home health needs and fall risk.")
    if d["num_medications"] >= 20:  # top quarter of the training data
        ideas.append("Pharmacist-led medication review.")
    return ideas


st.title("30-day readmission risk")
st.caption("Diabetic inpatients, estimated at discharge. A learning project trained on US data "
           "from 1999 to 2008. Not for clinical use.")

one, many, findings = st.tabs(["One patient", "Rank a list", "What the data shows"])

with one:
    left, right = st.columns([3, 2], gap="large")
    with left, st.form("patient", border=False):
        with st.container(border=True):
            st.subheader("Patient")
            a, b, c = st.columns(3)
            age = a.selectbox("Age group", [f"[{i}-{i + 10})" for i in range(0, 100, 10)], index=7,
                              format_func=lambda v: v.strip("[)").replace("-", " to "))
            gender = b.selectbox("Gender", ["Female", "Male"])
            diagnosis = c.selectbox("Primary diagnosis", [
                "Circulatory", "Diabetes", "Respiratory", "Digestive", "Genitourinary",
                "Injury", "Musculoskeletal", "Neoplasm", "Other"])
        with st.container(border=True):
            st.subheader("Visits in the past year")
            a, b, c = st.columns(3)
            inpatient = a.number_input("Inpatient", 0, 30, 0)
            emergency = b.number_input("Emergency", 0, 80, 0)
            outpatient = c.number_input("Outpatient", 0, 50, 0)
        with st.container(border=True):
            st.subheader("This hospital stay")
            a, b = st.columns(2, gap="medium")
            days = a.slider("Days in hospital", 1, 14, 4)
            diagnoses = b.slider("Number of diagnoses", 1, 16, 8)
            medications = a.slider("Number of medications", 1, 81, 15)
            labs = b.slider("Lab procedures", 0, 132, 44)
            procedures = a.slider("Other procedures", 0, 6, 1)
            discharge = b.selectbox(
                "Discharged to", [1, 6, 3, 22, 2],
                format_func={1: "Home", 6: "Home with health service", 3: "Skilled nursing facility",
                             22: "Rehab facility", 2: "Another hospital"}.get)
            a1c = a.selectbox("A1C result", ["None", "Norm", ">7", ">8"],
                              format_func={"None": "Not tested", "Norm": "Normal",
                                           ">7": "Above 7", ">8": "Above 8"}.get)
            insulin = b.selectbox("Insulin", ["No", "Steady", "Up", "Down"],
                                  format_func={"No": "Not given", "Steady": "Steady",
                                               "Up": "Dose raised", "Down": "Dose lowered"}.get)
        submitted = st.form_submit_button("Estimate risk", type="primary", width="stretch")

    with right:
        if submitted:
            data = dict(age_group=age, gender=gender, primary_diagnosis=diagnosis,
                        number_inpatient=inpatient, number_emergency=emergency,
                        number_outpatient=outpatient, time_in_hospital=days,
                        number_diagnoses=diagnoses, num_medications=medications,
                        num_lab_procedures=labs, num_procedures=procedures,
                        discharge_disposition_id=discharge, a1c_result=a1c, insulin=insulin)
            with st.spinner("Estimating risk"):
                res = call_api("/predict", data)
            if res:
                st.html(risk_panel(res["probability"], res["average"], res["threshold"], res["flagged"]))
                ideas = follow_ups(data)
                if ideas:
                    st.subheader("Follow-up ideas")
                    st.markdown("\n".join(f"- {i}" for i in ideas))
                    st.caption("Simple rules based on patterns in the data, separate from the model. "
                               "Not tested and not medical advice.")
        else:
            st.info("Fill in the discharge details, then select Estimate risk.")
        st.caption("Fields not shown in the form use their most common value in the training data.")

with many:
    st.write("Upload rows with the same columns as `diabetic_data.csv`. The first 500 rows are ranked by risk.")
    file = st.file_uploader("CSV file", type="csv")
    if file and st.button("Rank patients", type="primary"):
        df = pd.read_csv(file, keep_default_na=False, nrows=500, dtype=str)
        res = call_api("/predict_batch", {"records": df.to_dict("records")})
        if res:
            out = pd.DataFrame(res["results"])
            a, b, c = st.columns(3)
            a.metric("Patients ranked", len(out), border=True)
            b.metric("Flagged", int(out.flagged.sum()), border=True)
            c.metric("Skipped (expired or hospice)", res["skipped"], border=True)
            st.dataframe(out, hide_index=True, width="stretch", column_config={
                "encounter_id": "Encounter",
                "probability": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0,
                                                               format="percent"),
                "flagged": "Follow up"})
            st.download_button("Download ranked list", out.to_csv(index=False), "ranked_patients.csv")

with findings:
    notes = [
        ("prior_inpatient", "Earlier inpatient visits are a strong warning sign",
         "Readmission climbs from 8.6% with no inpatient visits to 36% with seven."),
        ("age_rate", "Age has an uneven pattern",
         "Ages 20 to 30 have the highest rate (14.3%), followed by patients over 70."),
        ("feature_importance", "What the model relies on",
         "Discharge destination and prior inpatient visits matter most. This is not proof of cause."),
    ]
    for name, heading, text in notes:
        st.subheader(heading)
        st.write(text)
        path = ASSETS / f"{name}.png"
        if path.exists():
            st.image(str(path), width=700)
