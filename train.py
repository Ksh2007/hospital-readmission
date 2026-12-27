"""Train the final model, then write the model bundle, metrics and README charts."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             average_precision_score, brier_score_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from src.features import EXPIRED_HOSPICE, prepare

SEED = 42
raw = pd.read_csv("data/diabetic_data.csv", na_values=["?"], keep_default_na=False, low_memory=False)
df = raw[~raw.discharge_disposition_id.isin(EXPIRED_HOSPICE) & (raw.gender != "Unknown/Invalid")].copy()
y = (df.readmitted == "<30").astype(int).to_numpy()
X = prepare(df)
groups = df.patient_nbr.to_numpy()

folds = [t for _, t in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups)]
test, val, train = folds[0], folds[1], np.concatenate(folds[2:])

cat = X.select_dtypes(exclude="number").columns.tolist()
num = [c for c in X if c not in cat]
model = Pipeline([
    ("pre", ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cat)])),
    ("model", XGBClassifier(max_depth=5, learning_rate=0.02, n_estimators=600, min_child_weight=1,
                            reg_lambda=5, subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", random_state=SEED, n_jobs=-1))])
model.fit(X.iloc[train], y[train])

p_val = model.predict_proba(X.iloc[val])[:, 1]
threshold = float(np.quantile(p_val, 0.80))
p = model.predict_proba(X.iloc[test])[:, 1]
pred = (p >= threshold).astype(int)
top10 = np.argsort(p)[::-1][:len(p) // 10]
metrics = {
    "roc_auc": roc_auc_score(y[test], p), "pr_auc": average_precision_score(y[test], p),
    "brier": brier_score_loss(y[test], p), "base_rate": y.mean(),
    "recall": pred[y[test] == 1].mean(), "precision": y[test][pred == 1].mean(),
    "flagged": pred.mean(), "recall_top10": y[test][top10].sum() / y[test].sum()}
metrics = {k: round(float(v), 4) for k, v in metrics.items()}
print(metrics)
json.dump(metrics, open("models/metrics.json", "w"), indent=2)

# Defaults for fields the form does not ask for: the most common training value
raw_cols = [c for c in raw.columns if c not in ("encounter_id", "patient_nbr", "readmitted")]
defaults = {}
for c in raw_cols:
    mode = df.iloc[train][c].mode(dropna=False).iloc[0]
    defaults[c] = None if pd.isna(mode) else getattr(mode, "item", lambda: mode)()
model.named_steps["model"].save_model("models/xgb_model.json")
joblib.dump({"preprocessor": model.named_steps["pre"], "threshold": threshold, "raw_columns": raw_cols, "defaults": defaults,
             "val_quantiles": np.quantile(p_val, np.linspace(0, 1, 101)).tolist(),
             "base_rate": float(y[train].mean())}, "models/readmission_model.joblib", compress=3)

BLUE = "#1F5F8B"
def save(name):
    plt.tight_layout(); plt.savefig(f"assets/{name}.png", dpi=150); plt.close()

df.readmitted.value_counts().plot.bar(color=BLUE, rot=0, title="Encounters by readmission class"); save("class_balance")
g = pd.Series(y, index=df.index).groupby(df.number_inpatient.clip(upper=6)).mean()
g.index = [str(i) for i in g.index[:-1]] + ["6+"]
g.plot.bar(color=BLUE, rot=0, title="30-day readmission rate by prior inpatient visits"); save("prior_inpatient")
df.assign(t=y).groupby("age").t.mean().plot.bar(color=BLUE, title="30-day readmission rate by age"); save("age_rate")
PrecisionRecallDisplay.from_predictions(y[test], p, plot_chance_level=True); plt.title("Precision-recall (test)"); save("pr_curve")
RocCurveDisplay.from_predictions(y[test], p, plot_chance_level=True); plt.title("ROC curve (test)"); save("roc_curve")
ConfusionMatrixDisplay.from_predictions(y[test], pred, cmap="Blues", colorbar=False); plt.title("Top ~20% flagged (test)"); save("confusion_matrix")
CalibrationDisplay.from_predictions(y[test], p, n_bins=10, strategy="quantile"); plt.title("Calibration (test)"); save("calibration")
s = X.iloc[test].sample(5000, random_state=SEED)
ys = pd.Series(y, index=X.index).loc[s.index]
imp = permutation_importance(model, s, ys, scoring="average_precision", n_repeats=3, random_state=SEED)
top = pd.Series(imp.importances_mean, index=X.columns).nlargest(12)
top[::-1].plot.barh(color=BLUE, figsize=(8, 5), title="Permutation importance (drop in PR-AUC)"); save("feature_importance")
print(top.round(4))
