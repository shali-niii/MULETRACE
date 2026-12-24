
import pandas as pd
from pathlib import Path


# Project paths
DATA_DIR = Path("datasets/processed/amlsim")

FEATURES_FILE = DATA_DIR / "node_features.csv"
FAN_IN_FILE = DATA_DIR / "fan_in_results.csv"
FAN_OUT_FILE = DATA_DIR / "fan_out_results.csv"


def load_data():
    """Load account features and detection results."""

    features = pd.read_csv(FEATURES_FILE)
    fan_in = pd.read_csv(FAN_IN_FILE)
    fan_out = pd.read_csv(FAN_OUT_FILE)

    return features, fan_in, fan_out


def get_detected_accounts(fan_in, fan_out):
    """Combine unique account IDs detected by both rules."""

    fan_in_ids = set(fan_in["targetNodeId"])
    fan_out_ids = set(fan_out["sourceNodeId"])

    detected_ids = fan_in_ids.union(fan_out_ids)

    return detected_ids


def compare_true_false_positives(features, detected_ids):
    """Separate detected accounts using AMLSim labels."""

    detected = features[
        features["nodeid"].isin(detected_ids)
    ].copy()

    detected["detection_result"] = detected["isFraud"].map({
        1: "True Positive",
        0: "False Positive"
    })

    comparison = detected[
        detected["isFraud"].isin([0, 1])
    ].copy()

    return comparison


def generate_summary(comparison):
    """Calculate descriptive statistics for both groups."""

    selected_features = [
        "total_incoming",
        "total_outgoing",
        "unique_senders",
        "unique_receivers",
        "total_transactions",
        "net_flow"
    ]

    summary = comparison.groupby("detection_result")[
        selected_features
    ].agg(["mean", "median", "std", "min", "max"])

    return summary


def main():

    print("Loading MULETRACE data...")

    features, fan_in, fan_out = load_data()

    print("Combining detected account IDs...")

    detected_ids = get_detected_accounts(fan_in, fan_out)

    print("Comparing true positives and false positives...")

    comparison = compare_true_false_positives(
        features, detected_ids
    )

    print("\nDETECTION GROUP COUNTS")
    print(comparison["detection_result"].value_counts())

    summary = generate_summary(comparison)

    print("\nTRUE POSITIVE VS FALSE POSITIVE SUMMARY")
    print(summary)

    comparison.to_csv(
        DATA_DIR / "true_false_positive_comparison.csv",
        index=False
    )

    summary.to_csv(
        DATA_DIR / "true_false_positive_summary.csv"
    )

    print("\nAnalysis completed successfully.")
    print("Output files saved in:", DATA_DIR)


if __name__ == "__main__":
    main()
