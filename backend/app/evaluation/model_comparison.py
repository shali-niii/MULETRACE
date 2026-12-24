
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
ML_DIR = DATA_DIR / "ml_dataset"
MODEL_DIR = BASE_DIR / "backend" / "models"


def evaluate(name, model, X, y, threshold):

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "threshold": threshold,
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
        "PR_AUC": average_precision_score(y, probabilities),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


def main():

    X_val = pd.read_csv(ML_DIR / "X_val.csv")
    y_val = pd.read_csv(ML_DIR / "y_val.csv").squeeze()

    rf = joblib.load(MODEL_DIR / "random_forest_baseline.joblib")

    xgb = XGBClassifier()
    xgb.load_model(MODEL_DIR / "xgboost_baseline.json")

    results = []

    configurations = [
        ("Random Forest", rf, 0.5),
        ("Random Forest", rf, 0.6),
        ("XGBoost", xgb, 0.5),
        ("XGBoost", xgb, 0.9)
    ]

    for name, model, threshold in configurations:
        results.append(
            evaluate(name, model, X_val, y_val, threshold)
        )

    report = pd.DataFrame(results)

    output_path = DATA_DIR / "model_comparison.csv"
    report.to_csv(output_path, index=False)

    print("\nMODEL COMPARISON")
    print(report.to_string(index=False))

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
