
from pathlib import Path
import pandas as pd

from app.detection.pattern_detector import (
    detect_fan_in,
    detect_fan_out
)

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "synthetic" / "combined" / "20K_fanin200cycle200"
OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"

TRANSACTIONS_PATH = DATA_DIR / "transactions.csv"
NODES_PATH = DATA_DIR / "nodes.csv"

THRESHOLDS = [5, 10, 20, 30, 50, 100]


def calculate_metrics(actual_fraud, predicted_accounts, all_accounts):
    """
    Calculate binary classification metrics.
    """

    actual_fraud = set(actual_fraud)
    predicted_accounts = set(predicted_accounts)
    all_accounts = set(all_accounts)

    tp = len(actual_fraud & predicted_accounts)
    fp = len(predicted_accounts - actual_fraud)
    fn = len(actual_fraud - predicted_accounts)
    tn = len(all_accounts - actual_fraud - predicted_accounts)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Detected": len(predicted_accounts)
    }


def main():

    print("Loading transaction and account data...")

    tx = pd.read_csv(TRANSACTIONS_PATH)
    nodes = pd.read_csv(NODES_PATH)

    fraud_accounts = set(
        nodes.loc[nodes["isFraud"] == 1, "nodeid"]
    )

    all_accounts = set(nodes["nodeid"])

    results = []

    for threshold in THRESHOLDS:

        print(f"\nEvaluating threshold: {threshold}")

        fan_in = detect_fan_in(tx, threshold=threshold)
        fan_out = detect_fan_out(tx, threshold=threshold)

        fan_in_accounts = set(fan_in["targetNodeId"])
        fan_out_accounts = set(fan_out["sourceNodeId"])

        combined_accounts = fan_in_accounts | fan_out_accounts

        for pattern_name, predicted in [
            ("Fan-in", fan_in_accounts),
            ("Fan-out", fan_out_accounts),
            ("Combined", combined_accounts)
        ]:

            metrics = calculate_metrics(
                fraud_accounts,
                predicted,
                all_accounts
            )

            results.append({
                "Threshold": threshold,
                "Pattern": pattern_name,
                **metrics
            })

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "threshold_analysis.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== THRESHOLD ANALYSIS ==========")
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
