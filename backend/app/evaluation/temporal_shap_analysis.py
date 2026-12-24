import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBClassifier

# Paths
DATA_PATH = Path("datasets/processed/amlsim/temporal/ml_dataset")
MODEL_PATH = Path("backend/models")
OUTPUT_PATH = Path("datasets/processed/amlsim/temporal/shap_analysis")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Load validation data
X_val = pd.read_csv(DATA_PATH / "X_val.csv")
ids_val = pd.read_csv(DATA_PATH / "ids_val.csv").iloc[:, 0]

# Select reproducible samples
sample_indices = X_val.sample(
    n=min(300, len(X_val)),
    random_state=42
).index

X_sample = X_val.loc[sample_indices]
account_ids = ids_val.loc[sample_indices]

# Background dataset
X_background = X_val.sample(
    n=min(100, len(X_val)),
    random_state=42
)

# Load models
rf = joblib.load(
    MODEL_PATH / "temporal_random_forest_baseline.joblib"
)

xgb = XGBClassifier()
xgb.load_model(
    str(MODEL_PATH / "temporal_xgboost_baseline.json")
)

models = {
    "Random Forest": rf,
    "XGBoost": xgb
}

for model_name, model in models.items():

    print(f"\nRunning SHAP for {model_name}...")

    explainer = shap.TreeExplainer(
        model,
        data=X_background,
        feature_perturbation="interventional",
        model_output="probability"
    )

    shap_values = explainer.shap_values(X_sample)

    # Handle possible output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # Mean absolute SHAP importance
    importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Mean_Absolute_SHAP": importance
    }).sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    # Save feature importance
    model_folder = OUTPUT_PATH / model_name.lower().replace(" ", "_")
    model_folder.mkdir(parents=True, exist_ok=True)

    importance_df.to_csv(
        model_folder / "feature_importance.csv",
        index=False
    )

    # Save individual account explanations
    explanation_df = pd.DataFrame(
        shap_values,
        columns=X_sample.columns
    )

    explanation_df.insert(
        0,
        "nodeid",
        account_ids.to_numpy()
    )

    explanation_df.to_csv(
        model_folder / "account_shap_values.csv",
        index=False
    )

    # Summary plot
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )

    plt.title(f"{model_name} - Temporal SHAP Summary")
    plt.tight_layout()

    plt.savefig(
        model_folder / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Bar plot
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False
    )

    plt.title(f"{model_name} - Temporal Feature Importance")
    plt.tight_layout()

    plt.savefig(
        model_folder / "shap_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string(index=False))

print("\nTemporal SHAP analysis completed.")
print(f"Results saved to: {OUTPUT_PATH}")