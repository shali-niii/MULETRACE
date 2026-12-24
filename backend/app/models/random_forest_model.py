
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)


# Project paths
BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
ML_DIR = DATA_DIR / "ml_dataset"

MODEL_DIR = BASE_DIR / "backend" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_training_data():

    print("Loading training and validation datasets...")

    X_train = pd.read_csv(ML_DIR / "X_train.csv")
    y_train = pd.read_csv(ML_DIR / "y_train.csv").squeeze()

    X_val = pd.read_csv(ML_DIR / "X_val.csv")
    y_val = pd.read_csv(ML_DIR / "y_val.csv").squeeze()

    return X_train, y_train, X_val, y_val


def train_model(X_train, y_train):

    print("\nTraining Random Forest Classifier...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Model training completed.")

    return model


def evaluate_model(model, X_val, y_val):

    print("\nEvaluating on validation data...")

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_val,
            predictions,
            target_names=["Non-fraud", "Fraud"],
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_val, predictions))

    print("\nVALIDATION METRICS")
    print("Precision:", round(precision_score(y_val, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_val, predictions, zero_division=0), 4))
    print("F1-score:", round(f1_score(y_val, predictions, zero_division=0), 4))
    print("PR-AUC (Average Precision):", round(average_precision_score(y_val, probabilities), 4))


def save_model(model):

    model_path = MODEL_DIR / "random_forest_baseline.joblib"

    joblib.dump(model, model_path)

    print("\nModel saved to:", model_path)


def main():

    X_train, y_train, X_val, y_val = load_training_data()

    model = train_model(X_train, y_train)

    evaluate_model(model, X_val, y_val)

    save_model(model)

    print("\nRANDOM FOREST BASELINE COMPLETED")


if __name__ == "__main__":
    main()
