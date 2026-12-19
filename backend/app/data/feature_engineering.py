
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = (
    BASE_DIR / "datasets" / "synthetic" /
    "combined" / "20K_fanin200cycle200"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_features():

    print("Loading AMLSim data...")

    nodes = pd.read_csv(DATA_DIR / "nodes.csv")
    tx = pd.read_csv(DATA_DIR / "transactions.csv")

    print("Calculating outgoing features...")

    outgoing = tx.groupby("sourceNodeId").agg(
        out_degree=("targetNodeId", "size"),
        unique_receivers=("targetNodeId", "nunique"),
        total_outgoing=("value", "sum"),
        avg_outgoing=("value", "mean"),
        max_outgoing=("value", "max")
    )

    print("Calculating incoming features...")

    incoming = tx.groupby("targetNodeId").agg(
        in_degree=("sourceNodeId", "size"),
        unique_senders=("sourceNodeId", "nunique"),
        total_incoming=("value", "sum"),
        avg_incoming=("value", "mean"),
        max_incoming=("value", "max")
    )

    features = nodes.set_index("nodeid").copy()

    features = features.join(outgoing).join(incoming)

    columns = [
        "out_degree", "unique_receivers",
        "total_outgoing", "avg_outgoing", "max_outgoing",
        "in_degree", "unique_senders",
        "total_incoming", "avg_incoming", "max_incoming"
    ]

    features[columns] = features[columns].fillna(0)

    features["total_transactions"] = (
        features["in_degree"] + features["out_degree"]
    )

    features["net_flow"] = (
        features["total_incoming"] - features["total_outgoing"]
    )

    features["total_amount"] = (
        features["total_incoming"] + features["total_outgoing"]
    )

    features = features.reset_index()

    output_path = OUTPUT_DIR / "node_features.csv"
    features.to_csv(output_path, index=False)

    print("\n========== FEATURE STATISTICS ==========")
    print("Accounts:", len(features))
    print("Columns:", len(features.columns))

    print("\nTop accounts by incoming transactions:")
    print(
        features.nlargest(10, "in_degree")[
            ["nodeid", "in_degree", "unique_senders",
             "total_incoming", "isFraud"]
        ].to_string(index=False)
    )

    print("\nTop accounts by outgoing transactions:")
    print(
        features.nlargest(10, "out_degree")[
            ["nodeid", "out_degree", "unique_receivers",
             "total_outgoing", "isFraud"]
        ].to_string(index=False)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    generate_features()
