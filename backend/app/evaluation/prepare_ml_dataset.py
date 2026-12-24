
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split


# Project paths
BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"

INPUT_FILE = DATA_DIR / "node_features.csv"

OUTPUT_DIR = DATA_DIR / "ml_dataset"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Candidate model features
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


def load_data():

    print("Loading account features...")

    df = pd.read_csv(INPUT_FILE)

    return df


def prepare_features(df):

    print("Selecting model features...")

    X = df[FEATURES].copy()

    y = df[TARGET].copy()

    return X, y


def split_dataset(X, y):

    print("Creating stratified train/validation/test splits...")

    # First: 70% training, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=42
    )

    # Second: divide remaining 30% into 15% validation and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42
    )

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


def save_datasets(splits):

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = splits

    datasets = {
        "X_train.csv": X_train,
        "X_val.csv": X_val,
        "X_test.csv": X_test,
        "y_train.csv": y_train,
        "y_val.csv": y_val,
        "y_test.csv": y_test
    }

    for filename, data in datasets.items():

        data.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    print("\nAll dataset splits saved successfully!")


def print_split_statistics(splits):

    X_train, X_val, X_test, y_train, y_val, y_test = splits

    datasets = {
        "Training": y_train,
        "Validation": y_val,
        "Testing": y_test
    }

    print("\nDATASET SPLIT SUMMARY")

    for name, labels in datasets.items():

        print(f"\n{name}")
        print("Total accounts:", len(labels))
        print("Fraud accounts:", int(labels.sum()))
        print("Non-fraud accounts:", int((labels == 0).sum()))

        print(
            "Fraud percentage:",
            round(labels.mean() * 100, 2), "%"
        )


def main():

    df = load_data()

    X, y = prepare_features(df)

    splits = split_dataset(X, y)

    print_split_statistics(splits)

    save_datasets(splits)

    print("\nML DATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
