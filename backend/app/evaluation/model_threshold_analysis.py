
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
ML_DIR = DATA_DIR / "ml_dataset"
MODEL_DIR = BASE_DIR / "backend" / "models"


def main():

    print("Loading validation data...")

    X_val = pd.read_csv(ML_DIR / "X_val.csv")
    y_val = pd.read_csv(ML_DIR / "y_val.csv").squeeze()

    print("Loading trained models...")

    rf_model = joblib.load(
        MODEL_DIR / "random_forest_baseline.joblib"
    )

    xgb_model = XGBClassifier()
    xgb_model.load_model(
        MODEL_DIR / "xgboost_baseline.json"
    )

    models = {
        "Random Forest": rf_model,
        "XGBoost": xgb_model
    }

    thresholds = np.arange(0.1, 1.0, 0.1)

    results = []

    for model_name, model in models.items():

        print(f"\nAnalysing {model_name}...")

        probabilities = model.predict_proba(X_val)[:, 1]

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            precision = precision_score(
                y_val, predictions, zero_division=0
            )

            recall = recall_score(
                y_val, predictions, zero_division=0
            )

            f1 = f1_score(
                y_val, predictions, zero_division=0
            )

            results.append({
                "model": model_name,
                "threshold": round(threshold, 2),
                "precision": precision,
                "recall": recall,
                "f1_score": f1
            })

    results_df = pd.DataFrame(results)

    output_path = DATA_DIR / "model_threshold_analysis.csv"

    results_df.to_csv(output_path, index=False)

    print("\nTHRESHOLD ANALYSIS")
    print(results_df.to_string(index=False))

    print("\nBEST THRESHOLD BY F1-SCORE")

    best_results = results_df.loc[
        results_df.groupby("model")["f1_score"].idxmax()
    ]

    print(best_results.to_string(index=False))

    print("\nPR-AUC COMPARISON")

    for model_name, model in models.items():

        probabilities = model.predict_proba(X_val)[:, 1]

        score = average_precision_score(
            y_val, probabilities
        )

        print(f"{model_name}: {score:.4f}")

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
