# Hospital Readmission Risk: who needs follow-up after discharge?

Predicts whether a diabetic inpatient will be readmitted within 30 days, so a care team with limited capacity can follow up with the highest-risk patients first.

**Live app:** https://hospital-readmission-2qlluycxsbzuimmeelbqoc.streamlit.app/  |  **API docs:** https://hospital-readmission-738e.onrender.com/

> Learning project. Not a clinical tool.

![Risk estimate](assets/app_result.png)

## Results (held-out test set, split by patient)

| Metric | Model | Reference |
|---|---|---|
| ROC-AUC | 0.67 | 0.50 = random |
| PR-AUC | 0.23 | 0.11 = base rate |
| Recall when flagging about 20% of patients | 39% | about 20% by random choice |
| Precision among flagged patients | 22% | 11% average |

The model is useful for **ranking** patients, not for deciding about one person. It misses about 6 in 10 readmissions at this threshold.

## Data
[Diabetes 130-US Hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI Machine Learning Repository): 101,766 encounters from 71,518 patients. The data is not stored in this repo.

## Key findings
Readmission rises with the number of inpatient visits in the past year, from about 9% with none to about 41% with six or more.

![Prior visits](assets/prior_inpatient.png)

| Class balance | Readmission by age |
|---|---|
| ![Classes](assets/class_balance.png) | ![Age](assets/age_rate.png) |

Discharge destination and prior inpatient visits are by far the strongest signals in the model. This is association, not cause.

![Feature importance](assets/feature_importance.png)

## Suggested actions from the analysis
These are ideas to test, not proven interventions.

| Pattern | Possible action |
|---|---|
| Earlier inpatient or emergency visits | Nurse call within 48-72 hours and medication reconciliation |
| Transfer to rehab or another facility | Warm handoff and shared care plan |
| Ages 20-30, and 70+ | Self-management support for younger adults; caregiver and fall-risk checks for older adults |
| Insulin dose changed, or no A1C test | Early glucose check-in; review missing tests |
| Many medications | Pharmacist-led medication review |

## Method
1. Removed expired and hospice discharges.
2. Grouped ICD-9 codes into clinical categories and kept "not tested" as its own value.
3. Split 60/20/20 by patient, so no patient appears in more than one set.
4. Compared a baseline, logistic regression, random forest and XGBoost. Tuning improved XGBoost only slightly.
5. Set the threshold on validation data for about 20% follow-up capacity.

## Evaluation
| Precision-recall | ROC |
|---|---|
| ![PR](assets/pr_curve.png) | ![ROC](assets/roc_curve.png) |

| Confusion matrix | Calibration |
|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![Calibration](assets/calibration.png) |

## App
| Input form | Ranked list |
|---|---|
| ![Form](assets/app_form.png) | ![Ranked list](assets/app_batch.png) |

Streamlit sends inputs to a FastAPI service, which applies the same feature code used in training (`src/features.py`).

Endpoints: `GET /health`, `POST /predict`, `POST /predict_batch`.

## Run locally
Needs Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -r app/requirements.txt
uvicorn api.main:app --reload      # terminal 1
streamlit run app/streamlit_app.py # terminal 2
python -m pytest                   # tests
```

To retrain, put `diabetic_data.csv` in `data/` and run `python train.py`.

## Limitations
- US data from 1999-2008, not validated for Indian hospitals or current practice.
- The model uses race, gender and payer code. It needs a proper fairness review before any real use.
- Recall is lower for some small groups (for example, ages 90+).
- The single-patient form fills unasked fields with common values, so its estimates are rougher than full-row predictions.
