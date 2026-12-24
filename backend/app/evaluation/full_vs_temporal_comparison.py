import pandas as pd
from pathlib import Path

# Project paths
BASE_PATH = Path("datasets/processed/amlsim")
TEMPORAL_PATH = BASE_PATH / "temporal"

# Full-history test results
full_history = pd.DataFrame([
    {
        "Model": "Random Forest",
        "Dataset": "Full History",
        "Threshold": 0.60,
        "Precision": 0.928571,
        "Recall": 0.625926,
        "F1 Score": 0.747788,
        "PR-AUC": 0.781102,
        "Accuracy": (169 + 2717) / 3000
    },
    {
        "Model": "XGBoost",
        "Dataset": "Full History",
        "Threshold": 0.90,
        "Precision": 0.994083,
        "Recall": 0.622222,
        "F1 Score": 0.765376,
        "PR-AUC": 0.773830,
        "Accuracy": (168 + 2729) / 3000
    }
])

# Load temporal test results
temporal = pd.read_csv(
    TEMPORAL_PATH / "temporal_final_evaluation.csv"
)

temporal["Dataset"] = "Historical Snapshot"

# Combine results
comparison = pd.concat(
    [full_history, temporal],
    ignore_index=True
)

comparison = comparison[
    [
        "Model",
        "Dataset",
        "Threshold",
        "Precision",
        "Recall",
        "F1 Score",
        "PR-AUC",
        "Accuracy"
    ]
]

# Save comparison
output_file = TEMPORAL_PATH / "full_vs_temporal_comparison.csv"
comparison.to_csv(output_file, index=False)

# Display results
print("\nFULL-HISTORY VS HISTORICAL-SNAPSHOT COMPARISON")
print("=" * 65)

print(
    comparison.to_string(
        index=False,
        formatters={
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format,
            "PR-AUC": "{:.4f}".format,
            "Accuracy": "{:.4f}".format
        }
    )
)

print(f"\nComparison saved to: {output_file}")