
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = (
    BASE_DIR
    / "datasets"
    / "synthetic"
    / "combined"
    / "20K_fanin200cycle200"
)

nodes = pd.read_csv(DATA_DIR / "nodes.csv")
transactions = pd.read_csv(DATA_DIR / "transactions.csv")

node_ids = set(nodes["nodeid"])

fraud_ids = set(
    nodes.loc[nodes["isFraud"] == 1, "nodeid"]
)

involved_fraud = (
    fraud_ids & set(transactions["sourceNodeId"])
) | (
    fraud_ids & set(transactions["targetNodeId"])
)

results = {
    "Account records": len(nodes),
    "Transaction records": len(transactions),
    "Duplicate accounts": nodes["nodeid"].duplicated().sum(),
    "Duplicate transactions": transactions.duplicated().sum(),
    "Invalid source IDs": (
        ~transactions["sourceNodeId"].isin(node_ids)
    ).sum(),
    "Invalid target IDs": (
        ~transactions["targetNodeId"].isin(node_ids)
    ).sum(),
    "Fraud-labelled accounts": len(fraud_ids),
    "Fraud accounts involved in transactions": len(involved_fraud),
    "Missing transaction values": transactions.isnull().sum().sum(),
}

print("\n========== AMLSim Validation ==========\n")

for key, value in results.items():
    print(f"{key}: {value}")

print("\n========== Validation Complete ==========")
