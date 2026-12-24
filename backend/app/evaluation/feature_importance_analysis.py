
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = BASE_DIR / "backend" / "models" / "random_forest_baseline.joblib"
OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"

def main():

    print("Loading trained Random Forest model...")

    model = joblib.load(MODEL_PATH)

    importance = pd.DataFrame({
        "feature": model.feature_names_in_,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="importance",
        ascending=False
    )

    print("\nFEATURE IMPORTANCE")
    print(importance.to_string(index=False))

    output_path = OUTPUT_DIR / "random_forest_feature_importance.csv"
    importance.to_csv(output_path, index=False)

    print("\nFeature importance saved to:", output_path)

    plt.figure(figsize=(10, 7))

    plt.barh(
        importance["feature"],
        importance["importance"]
    )

    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.title("Random Forest Feature Importance")

    plt.gca().invert_yaxis()
    plt.tight_layout()

    plot_path = OUTPUT_DIR / "random_forest_feature_importance.png"
    plt.savefig(plot_path, dpi=300)
    plt.show()

    print("\nGraph saved to:", plot_path)


if __name__ == "__main__":
    main()
