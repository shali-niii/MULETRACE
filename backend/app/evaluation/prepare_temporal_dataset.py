import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"

INPUT_FILE = DATA_DIR / "temporal" / "temporal_node_features.csv"

OUTPUT_DIR = DATA_DIR / "temporal" / "ml_dataset"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


FEATURES = [
    "init_balance",
    "in_degree",
    "unique_senders",
    "total_incoming",
    "avg_incoming",
    "max_incoming",
    "out_degree",
    "unique_receivers",
    "total_outgoing",
    "avg_outgoing",
    "max_outgoing",
    "total_transactions",
    "net_flow"
]

TARGET = "isFraud"


def main():

    print("Loading temporal features...")

    df = pd.read_csv(INPUT_FILE)

    # Keep account IDs for traceability
    account_ids = df["nodeid"]

    X = df[FEATURES]
    y = df[TARGET]

    # Reproduce the original stratified split
    X_train, X_temp, y_train, y_temp, id_train, id_temp = (
        train_test_split(
            X,
            y,
            account_ids,
            test_size=0.30,
            stratify=y,
            random_state=42
        )
    )

    X_val, X_test, y_val, y_test, id_val, id_test = (
        train_test_split(
            X_temp,
            y_temp,
            id_temp,
            test_size=0.50,
            stratify=y_temp,
            random_state=42
        )
    )

    # Save datasets with account IDs
    datasets = {
        "X_train.csv": X_train,
        "X_val.csv": X_val,
        "X_test.csv": X_test,
        "y_train.csv": y_train,
        "y_val.csv": y_val,
        "y_test.csv": y_test,
        "ids_train.csv": id_train,
        "ids_val.csv": id_val,
        "ids_test.csv": id_test
    }

    for filename, data in datasets.items():
        data.to_csv(OUTPUT_DIR / filename, index=False)

    print("\nTEMPORAL DATASET SPLIT COMPLETED")

    for name, labels in [
        ("Training", y_train),
        ("Validation", y_val),
        ("Testing", y_test)
    ]:
        print(f"\n{name}")
        print("Accounts:", len(labels))
        print("Fraud:", int(labels.sum()))
        print("Non-fraud:", int((labels == 0).sum()))

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()