import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    accuracy_score,
    confusion_matrix
)

from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets/processed/amlsim/temporal/ml_dataset"
MODEL_DIR = BASE_DIR / "backend/models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets():

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_val = pd.read_csv(DATA_DIR / "X_val.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
    y_val = pd.read_csv(DATA_DIR / "y_val.csv").values.ravel()

    return X_train, X_val, y_train, y_val


def evaluate_model(name, model, X_val, y_val):

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    print(f"\n{name} VALIDATION RESULTS")

    print("Precision:", precision_score(y_val, predictions))
    print("Recall:", recall_score(y_val, predictions))
    print("F1:", f1_score(y_val, predictions))
    print("PR-AUC:", average_precision_score(y_val, probabilities))
    print("Accuracy:", accuracy_score(y_val, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))


def main():

    print("Loading temporal datasets...")

    X_train, X_val, y_train, y_val = load_datasets()

    print("Training accounts:", len(X_train))
    print("Validation accounts:", len(X_val))
    print("Features:", X_train.shape[1])

    # Random Forest
    print("\nTraining Temporal Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    joblib.dump(
        rf,
        MODEL_DIR / "temporal_random_forest_baseline.joblib"
    )

    evaluate_model("TEMPORAL RANDOM FOREST", rf, X_val, y_val)

    # XGBoost
    print("\nTraining Temporal XGBoost...")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    xgb.fit(X_train, y_train)

    xgb.save_model(
        MODEL_DIR / "temporal_xgboost_baseline.json"
    )

    evaluate_model("TEMPORAL XGBOOST", xgb, X_val, y_val)

    print("\nTEMPORAL MODEL TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
    