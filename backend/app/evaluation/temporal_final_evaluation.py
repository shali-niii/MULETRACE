import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Paths
DATA_PATH = Path("datasets/processed/amlsim/temporal/ml_dataset")
MODEL_PATH = Path("backend/models")
OUTPUT_PATH = Path("datasets/processed/amlsim/temporal")

# Load test data
X_test = pd.read_csv(DATA_PATH / "X_test.csv")
y_test = pd.read_csv(DATA_PATH / "y_test.csv").values.ravel()

# Load trained models
rf = joblib.load(MODEL_PATH / "temporal_random_forest_baseline.joblib")

xgb = XGBClassifier()
xgb.load_model(str(MODEL_PATH / "temporal_xgboost_baseline.json"))

models = {
    "Random Forest": (rf, 0.65),
    "XGBoost": (xgb, 0.85)
}

results = []

for name, (model, threshold) in models.items():

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    accuracy = accuracy_score(y_test, predictions)
    pr_auc = average_precision_score(y_test, probabilities)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Model": name,
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc,
        "Accuracy": accuracy,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    })

    print(f"\n{name}")
    print("-" * 45)
    print(f"Threshold: {threshold}")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, predictions)}")

# Save results
df = pd.DataFrame(results)

output_file = OUTPUT_PATH / "temporal_final_evaluation.csv"
df.to_csv(output_file, index=False)

print("\nFINAL TEST COMPARISON")
print(df.to_string(index=False))

print(f"\nResults saved to: {output_file}")