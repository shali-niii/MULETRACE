
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
ML_DIR = DATA_DIR / "ml_dataset"
MODEL_DIR = BASE_DIR / "backend" / "models"


def evaluate(name, model, X_test, y_test, threshold):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    print(f"\n{'=' * 50}")
    print(f"{name} | Threshold: {threshold}")
    print("=" * 50)

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Non-fraud", "Fraud"],
        zero_division=0
    ))

    return {
        "model": name,
        "threshold": threshold,
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "PR_AUC": average_precision_score(
            y_test, probabilities
        ),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


def main():

    print("Loading untouched test dataset...")

    X_test = pd.read_csv(ML_DIR / "X_test.csv")
    y_test = pd.read_csv(ML_DIR / "y_test.csv").squeeze()

    print("Test accounts:", len(X_test))

    rf = joblib.load(
        MODEL_DIR / "random_forest_baseline.joblib"
    )

    xgb = XGBClassifier()
    xgb.load_model(
        MODEL_DIR / "xgboost_baseline.json"
    )

    configurations = [
        ("Random Forest", rf, 0.5),
        ("Random Forest", rf, 0.6),
        ("XGBoost", xgb, 0.5),
        ("XGBoost", xgb, 0.9)
    ]

    results = []

    for name, model, threshold in configurations:

        result = evaluate(
            name, model, X_test, y_test, threshold
        )

        results.append(result)

    report = pd.DataFrame(results)

    output_path = DATA_DIR / "final_test_results.csv"

    report.to_csv(output_path, index=False)

    print("\nFINAL TEST COMPARISON")
    print(report.to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
