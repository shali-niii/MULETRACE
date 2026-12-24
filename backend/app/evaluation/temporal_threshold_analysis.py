import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)
from xgboost import XGBClassifier

BASE_PATH = Path("datasets/processed/amlsim/temporal/ml_dataset")
MODEL_PATH = Path("backend/models")

X_val = pd.read_csv(BASE_PATH / "X_val.csv")
y_val = pd.read_csv(BASE_PATH / "y_val.csv").values.ravel()

rf = joblib.load(MODEL_PATH / "temporal_random_forest_baseline.joblib")

xgb = XGBClassifier()
xgb.load_model(str(MODEL_PATH / "temporal_xgboost_baseline.json"))

models = {
    "Random Forest": rf,
    "XGBoost": xgb
}

thresholds = np.arange(0.1, 1.0, 0.05)

results = []

for model_name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(y_val, predictions, zero_division=0)
        recall = recall_score(y_val, predictions, zero_division=0)
        f1 = f1_score(y_val, predictions, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "Model": model_name,
            "Threshold": round(threshold, 2),
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn
        })

df = pd.DataFrame(results)

output_path = Path(
    "datasets/processed/amlsim/temporal/temporal_threshold_analysis.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

for model_name in models:

    model_results = df[df["Model"] == model_name]

    best = model_results.loc[model_results["F1 Score"].idxmax()]

    print(f"\n{model_name}")
    print("-" * 40)
    print(best.to_string())

print(f"\nFull results saved to: {output_path}")