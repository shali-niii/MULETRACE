
from pathlib import Path
import pandas as pd


# Locate the project root
BASE_DIR = Path(__file__).resolve().parents[3]

PROCESSED_DIR = (
    BASE_DIR
    / "datasets"
    / "processed"
    / "amlsim"
)

# Input files
FAN_IN_PATH = PROCESSED_DIR / "fan_in_results.csv"
FAN_OUT_PATH = PROCESSED_DIR / "fan_out_results.csv"
FEATURES_PATH = PROCESSED_DIR / "node_features.csv"

# Output file
OUTPUT_PATH = PROCESSED_DIR / "false_positive_analysis.csv"


def load_data():
    """Load existing detection results and account features."""

    fan_in = pd.read_csv(FAN_IN_PATH)
    fan_out = pd.read_csv(FAN_OUT_PATH)
    features = pd.read_csv(FEATURES_PATH)

    return fan_in, fan_out, features


def identify_flagged_accounts(fan_in, fan_out):
    """Combine fan-in and fan-out account IDs."""

    fan_in_ids = set(fan_in["targetNodeId"])
    fan_out_ids = set(fan_out["sourceNodeId"])

    all_flagged = fan_in_ids | fan_out_ids

    results = pd.DataFrame({
        "nodeid": list(all_flagged)
    })

    results["fan_in_flag"] = (
        results["nodeid"].isin(fan_in_ids)
    )

    results["fan_out_flag"] = (
        results["nodeid"].isin(fan_out_ids)
    )

    return results


def analyze_false_positives(fan_in, fan_out, features):
    """Identify and categorize false-positive accounts."""

    flagged = identify_flagged_accounts(fan_in, fan_out)

    # Attach account-level features and simulator labels
    analysis = flagged.merge(
        features,
        on="nodeid",
        how="left",
        validate="one_to_one"
    )

    # False positives are flagged accounts with isFraud = 0
    false_positives = analysis[
        analysis["isFraud"] == 0
    ].copy()

    # Classify the detection pattern
    false_positives["detection_type"] = "Both"

    false_positives.loc[
        false_positives["fan_in_flag"]
        & ~false_positives["fan_out_flag"],
        "detection_type"
    ] = "Fan-in only"

    false_positives.loc[
        ~false_positives["fan_in_flag"]
        & false_positives["fan_out_flag"],
        "detection_type"
    ] = "Fan-out only"

    return false_positives


def main():

    print("Loading detection results and account features...")

    fan_in, fan_out, features = load_data()

    print("Analyzing flagged accounts...")

    false_positives = analyze_false_positives(
        fan_in,
        fan_out,
        features
    )

    # Save results
    false_positives.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nFalse-positive analysis completed.")

    print("\nDetection category breakdown:")

    print(
        false_positives["detection_type"]
        .value_counts()
        .to_string()
    )

    print("\nTotal false-positive accounts:",
          len(false_positives))

    print("\nResults saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
