
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
ML_DIR = DATA_DIR / "ml_dataset"
MODEL_DIR = BASE_DIR / "backend" / "models"

OUTPUT_DIR = DATA_DIR / "shap_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    print("Loading validation dataset...")

    X_val = pd.read_csv(ML_DIR / "X_val.csv")

    # Use a manageable sample for SHAP analysis.
    X_sample = X_val.sample(
        n=min(300, len(X_val)),
        random_state=42
    )

    return X_val, X_sample


def get_positive_class_values(values):

    # Handle different SHAP output shapes.
    if isinstance(values, list):
        return values[1]

    if values.ndim == 3:
        return values[:, :, 1]

    return values


def analyse_model(model_name, model, X_background, X_sample):

    print(f"\nAnalyzing {model_name}...")

    explainer = shap.TreeExplainer(
        model,
        data=X_background,
        model_output="probability",
        feature_perturbation="interventional"
    )

    explanation = explainer(X_sample)

    positive_values = get_positive_class_values(
        explanation.values
    )

    if explanation.base_values.ndim == 2:
        base_values = explanation.base_values[:, 1]
    else:
        base_values = explanation.base_values

    positive_explanation = shap.Explanation(
        values=positive_values,
        base_values=base_values,
        data=X_sample.values,
        feature_names=X_sample.columns.tolist()
    )

    # Global importance
    importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_absolute_shap": np.abs(
            positive_values
        ).mean(axis=0)
    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / f"{model_name}_shap_importance.csv",
        index=False
    )

    print("\nTOP SHAP FEATURES")
    print(importance.head(10).to_string(index=False))

    # Summary plot
    plt.figure()

    shap.plots.beeswarm(
        positive_explanation,
        max_display=13,
        show=False
    )

    plt.title(f"{model_name} SHAP Summary")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Bar plot
    plt.figure()

    shap.plots.bar(
        positive_explanation,
        max_display=13,
        show=False
    )

    plt.title(f"{model_name} SHAP Feature Importance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Explain the account with the highest predicted fraud probability
    probabilities = model.predict_proba(X_sample)[:, 1]

    selected_index = int(np.argmax(probabilities))

    account_explanation = positive_explanation[selected_index]

    print("\nINDIVIDUAL ACCOUNT EXPLANATION")
    print("Sample row index:", X_sample.index[selected_index])
    print("Predicted fraud probability:",
          round(probabilities[selected_index], 4))

    print("\nTop contributing features:")

    contributions = pd.DataFrame({
        "feature": X_sample.columns,
        "shap_value": positive_values[selected_index]
    })

    contributions["absolute_shap"] = (
        contributions["shap_value"].abs()
    )

    print(
        contributions.sort_values(
            "absolute_shap",
            ascending=False
        ).head(10).to_string(index=False)
    )

    plt.figure()

    shap.plots.waterfall(
        account_explanation,
        max_display=13,
        show=False
    )

    plt.title(f"{model_name} Individual Account Explanation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"{model_name} SHAP analysis completed.")


def main():

    X_val, X_sample = load_data()

    # A separate background sample helps explain predictions.
    X_background = X_val.sample(
        n=min(100, len(X_val)),
        random_state=42
    )

    print("\nLoading trained models...")

    rf_model = joblib.load(
        MODEL_DIR / "random_forest_baseline.joblib"
    )

    xgb_model = XGBClassifier()
    xgb_model.load_model(
        MODEL_DIR / "xgboost_baseline.json"
    )

    analyse_model(
        "random_forest",
        rf_model,
        X_background,
        X_sample
    )

    analyse_model(
        "xgboost",
        xgb_model,
        X_background,
        X_sample
    )

    print("\nSHAP ANALYSIS COMPLETED")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
