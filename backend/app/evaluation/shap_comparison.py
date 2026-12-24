import pandas as pd
from pathlib import Path

# Paths
BASE_PATH = Path("datasets/processed/amlsim")

FULL_PATH = BASE_PATH / "shap_analysis"
TEMPORAL_PATH = BASE_PATH / "temporal/shap_analysis"

OUTPUT_PATH = TEMPORAL_PATH / "comparison"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def compare_shap(model_name, full_file, temporal_file):

    # Load full-history importance
    full = pd.read_csv(FULL_PATH / full_file)

    full = full.rename(columns={
        "feature": "Feature",
        "mean_absolute_shap": "Full_History_SHAP"
    })

    # Load temporal importance
    temporal = pd.read_csv(
        TEMPORAL_PATH / model_name / "feature_importance.csv"
    )

    temporal = temporal.rename(columns={
        "Mean_Absolute_SHAP": "Temporal_SHAP"
    })

    # Merge feature importance
    comparison = pd.merge(
        full[["Feature", "Full_History_SHAP"]],
        temporal[["Feature", "Temporal_SHAP"]],
        on="Feature",
        how="outer"
    ).fillna(0)

    # Calculate change
    comparison["SHAP_Change"] = (
        comparison["Temporal_SHAP"] -
        comparison["Full_History_SHAP"]
    )

    comparison["Absolute_Change"] = comparison[
        "SHAP_Change"
    ].abs()

    comparison = comparison.sort_values(
        by="Temporal_SHAP",
        ascending=False
    )

    # Save CSV
    output_file = OUTPUT_PATH / f"{model_name}_shap_comparison.csv"
    comparison.to_csv(output_file, index=False)

    print(f"\n{model_name.upper()} SHAP COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    return comparison


# Random Forest
rf_comparison = compare_shap(
    "random_forest",
    "random_forest_shap_importance.csv",
    "random_forest/feature_importance.csv"
)

# XGBoost
xgb_comparison = compare_shap(
    "xgboost",
    "xgboost_shap_importance.csv",
    "xgboost/feature_importance.csv"
)

print("\nSHAP comparison completed successfully.")
print(f"Results saved in: {OUTPUT_PATH}")