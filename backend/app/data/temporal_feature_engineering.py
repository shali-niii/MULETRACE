import pandas as pd
from pathlib import Path


BASE_DIR = Path("datasets/synthetic/combined/20K_fanin200cycle200")

OUTPUT_DIR = Path("datasets/processed/amlsim/temporal")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OBSERVATION_START = 1
OBSERVATION_END = 104


def build_temporal_features():

    print("Loading dataset...")

    transactions = pd.read_csv(BASE_DIR / "transactions.csv")
    nodes = pd.read_csv(BASE_DIR / "nodes.csv")

    # Keep only transactions available during the observation window
    transactions = transactions[
        transactions["time"].between(
            OBSERVATION_START,
            OBSERVATION_END
        )
    ].copy()

    print("Observation transactions:", len(transactions))

    # Incoming transaction features
    incoming = transactions.groupby("targetNodeId").agg(
        in_degree=("sourceNodeId", "size"),
        unique_senders=("sourceNodeId", "nunique"),
        total_incoming=("value", "sum"),
        avg_incoming=("value", "mean"),
        max_incoming=("value", "max")
    )

    # Outgoing transaction features
    outgoing = transactions.groupby("sourceNodeId").agg(
        out_degree=("targetNodeId", "size"),
        unique_receivers=("targetNodeId", "nunique"),
        total_outgoing=("value", "sum"),
        avg_outgoing=("value", "mean"),
        max_outgoing=("value", "max")
    )

    # Preserve every account, including accounts with no observed transactions
    features = nodes[["nodeid", "isFraud", "init_balance"]].copy()

    features = features.merge(
        incoming,
        left_on="nodeid",
        right_index=True,
        how="left"
    )

    features = features.merge(
        outgoing,
        left_on="nodeid",
        right_index=True,
        how="left"
    )

    # Fill missing transaction features with zero
    feature_columns = [
        "in_degree",
        "unique_senders",
        "total_incoming",
        "avg_incoming",
        "max_incoming",
        "out_degree",
        "unique_receivers",
        "total_outgoing",
        "avg_outgoing",
        "max_outgoing"
    ]

    features[feature_columns] = features[feature_columns].fillna(0)

    # Derived features
    features["total_transactions"] = (
        features["in_degree"] + features["out_degree"]
    )

    features["net_flow"] = (
        features["total_incoming"] - features["total_outgoing"]
    )

    features["total_amount"] = (
        features["total_incoming"] + features["total_outgoing"]
    )

    # Save temporal features
    output_path = OUTPUT_DIR / "temporal_node_features.csv"

    features.to_csv(output_path, index=False)

    print("\nTemporal feature engineering completed!")
    print("Output shape:", features.shape)
    print("Output file:", output_path)

    print("\nFraud label distribution:")
    print(features["isFraud"].value_counts())

    print("\nFeature preview:")
    print(features.head())


if __name__ == "__main__":
    build_temporal_features()