import pandas as pd
import networkx as nx
from pathlib import Path

TRANSACTIONS_PATH = Path(
    "datasets/synthetic/combined/20K_fanin200cycle200/transactions.csv"
)

GRAPH_PATH = Path(
    "datasets/processed/amlsim/amlsim_graph.graphml"
)


def validate_graph():

    print("Loading original transactions...")
    df = pd.read_csv(TRANSACTIONS_PATH)

    print("Loading transaction graph...")
    graph = nx.read_graphml(GRAPH_PATH)

    graph_records = []

    for source, target, key, data in graph.edges(
        keys=True, data=True
    ):
        graph_records.append({
            "sourceNodeId": int(source),
            "targetNodeId": int(target),
            "value": round(float(data["amount"]), 2),
            "time": int(data["time"])
        })

    graph_df = pd.DataFrame(graph_records)

    # Normalize both datasets
    df["sourceNodeId"] = df["sourceNodeId"].astype(int)
    df["targetNodeId"] = df["targetNodeId"].astype(int)
    df["value"] = df["value"].round(2)
    df["time"] = df["time"].astype(int)

    columns = [
        "sourceNodeId",
        "targetNodeId",
        "value",
        "time"
    ]

    original_counts = df[columns].value_counts().sort_index()
    graph_counts = graph_df[columns].value_counts().sort_index()

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    print("Original transactions:", len(df))
    print("Graph transactions:", len(graph_df))

    print(
        "Matching transaction records:",
        int(original_counts.eq(graph_counts).sum())
    )

    print(
        "Mismatched transaction records:",
        int((original_counts != graph_counts).sum())
    )

    print(
        "Original records missing from graph:",
        int((original_counts - graph_counts).clip(lower=0).sum())
    )

    print(
        "Unexpected graph records:",
        int((graph_counts - original_counts).clip(lower=0).sum())
    )


if __name__ == "__main__":
    validate_graph()