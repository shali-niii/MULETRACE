
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
NODES_PATH = (
    BASE_DIR / "datasets" / "synthetic" / "combined"
    / "20K_fanin200cycle200" / "nodes.csv"
)


def calculate_metrics(actual, predicted):

    actual = set(actual)
    predicted = set(predicted)

    tp = len(actual & predicted)
    fp = len(predicted - actual)
    fn = len(actual - predicted)
    tn = 20000 - tp - fp - fn

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (tp + tn) / 20000

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "Accuracy": round(accuracy, 4)
    }


def main():

    print("Loading AMLSim labels and detection results...")

    nodes = pd.read_csv(NODES_PATH)
    fan_in = pd.read_csv(DATA_DIR / "fan_in_results.csv")
    fan_out = pd.read_csv(DATA_DIR / "fan_out_results.csv")

    actual_fraud = set(
        nodes.loc[nodes["isFraud"] == 1, "nodeid"]
    )

    fan_in_accounts = set(fan_in["targetNodeId"])
    fan_out_accounts = set(fan_out["sourceNodeId"])

    # Combine fan-in and fan-out detections
    combined = fan_in_accounts | fan_out_accounts

    results = {
        "Fan-in": calculate_metrics(
            actual_fraud, fan_in_accounts
        ),
        "Fan-out": calculate_metrics(
            actual_fraud, fan_out_accounts
        ),
        "Combined": calculate_metrics(
            actual_fraud, combined
        )
    }

    print("\n========== DETECTION EVALUATION ==========")

    for method, metrics in results.items():

        print(f"\n{method} Detection")

        for name, value in metrics.items():
            print(f"{name}: {value}")

    print("\n========== OVERLAP ANALYSIS ==========")

    print("Fan-in accounts:", len(fan_in_accounts))
    print("Fan-out accounts:", len(fan_out_accounts))
    print("Common accounts:", len(fan_in_accounts & fan_out_accounts))
    print("Combined unique accounts:", len(combined))
    print("Fraud-labelled accounts:", len(actual_fraud))

    # Save evaluation results
    summary = pd.DataFrame(results).T
    summary.index.name = "Detection_Method"

    output_path = DATA_DIR / "pattern_evaluation.csv"
    summary.to_csv(output_path)

    print("\nEvaluation saved to:", output_path)


if __name__ == "__main__":
    main()
