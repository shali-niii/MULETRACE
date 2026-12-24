import pandas as pd
from pathlib import Path

results = [
    {
        "Model": "Random Forest",
        "Precision": 0.6607143,
        "Recall": 0.4095941,
        "F1 Score": 0.5056948,
        "PR-AUC": 0.5270441,
        "Accuracy": 0.9276667
    },
    {
        "Model": "XGBoost",
        "Precision": 0.3633880,
        "Recall": 0.4907749,
        "F1 Score": 0.4175824,
        "PR-AUC": 0.5315140,
        "Accuracy": 0.8763333
    }
]

df = pd.DataFrame(results)

output_path = Path(
    "datasets/processed/amlsim/temporal/temporal_model_comparison.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("\nTemporal Model Comparison:")
print(df.to_string(index=False))
print(f"\nSaved to: {output_path}")