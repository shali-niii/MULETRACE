
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# Project paths
DATA_DIR = Path("datasets/processed/amlsim")
OUTPUT_DIR = DATA_DIR / "visualizations"

INPUT_FILE = DATA_DIR / "node_features.csv"


# Columns that should not be used as model features
IDENTIFIER_COLUMNS = ["nodeid"]

TARGET_COLUMN = "isFraud"

LABEL_DERIVED_COLUMNS = ["fraudStep"]


# Candidate numerical features
CANDIDATE_FEATURES = [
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
    "net_flow",
    "total_amount"
]


def load_data():
    """Load account-level feature dataset."""

    df = pd.read_csv(INPUT_FILE)

    return df


def inspect_dataset(df):
    """Inspect dataset dimensions, data types and missing values."""

    print("\nDATASET OVERVIEW")
    print("-------------------------")

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nDATA TYPES")
    print(df.dtypes)

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    print("\nDUPLICATE ACCOUNT IDs")
    print(df["nodeid"].duplicated().sum())

    print("\nTARGET DISTRIBUTION")
    print(df[TARGET_COLUMN].value_counts())


def audit_features(df):
    """Classify columns according to their modelling role."""

    audit = []

    for column in df.columns:

        if column in IDENTIFIER_COLUMNS:
            role = "Identifier - exclude"

        elif column == TARGET_COLUMN:
            role = "Target - not an input feature"

        elif column in LABEL_DERIVED_COLUMNS:
            role = "Label-derived - exclude initially"

        else:
            role = "Candidate model feature"

        audit.append({
            "feature": column,
            "data_type": str(df[column].dtype),
            "missing_values": df[column].isnull().sum(),
            "unique_values": df[column].nunique(),
            "role": role
        })

    audit_df = pd.DataFrame(audit)

    print("\nFEATURE AUDIT")
    print(audit_df.to_string(index=False))

    audit_df.to_csv(
        DATA_DIR / "feature_audit.csv",
        index=False
    )

    return audit_df


def calculate_class_statistics(df):
    """Compare feature statistics across target classes."""

    summary = df.groupby(TARGET_COLUMN)[
        CANDIDATE_FEATURES
    ].agg(["mean", "median", "std"])

    print("\nCLASS-WISE FEATURE STATISTICS")
    print(summary.to_string())

    summary.to_csv(
        DATA_DIR / "class_feature_statistics.csv"
    )



 
def plot_class_comparison(df):
    """Generate separate box plots for each account feature."""

    selected_features = [
        "total_transactions",
        "unique_senders",
        "unique_receivers",
        "total_incoming",
        "total_outgoing",
        "net_flow"
    ]

    for feature in selected_features:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="isFraud",
            y=feature,
            hue="isFraud",
            showfliers=False,
            legend=False
        )

        plt.title(f"{feature}: Fraud vs Non-Fraud Accounts")
        plt.xlabel("isFraud (0 = Non-Fraud, 1 = Fraud)")
        plt.ylabel(feature)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{feature}_class_boxplot.png",
            dpi=300
        )

        plt.close()

    print("Generated six individual feature box plots.")


    # Convert features to long format
    plot_data = df.melt(
        id_vars=TARGET_COLUMN,
        value_vars=selected_features,
        var_name="Feature",
        value_name="Value"
    )

    plt.figure(figsize=(13, 7))

    sns.boxplot(
        data=plot_data,
        x="Feature",
        y="Value",
        hue=TARGET_COLUMN,
        showfliers=False
    )

    plt.title("Feature Distribution by AMLSim Class")
    plt.xlabel("Account Feature")
    plt.ylabel("Feature Value")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_feature_comparison.png",
        dpi=300
    )

    plt.close()


def main():

    print("Loading account feature dataset...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print("\nRunning dataset inspection...")
    inspect_dataset(df)

    print("\nRunning feature audit...")
    audit_features(df)

    print("\nCalculating class-wise statistics...")
    calculate_class_statistics(df)

    print("\nGenerating feature comparison visualization...")
    plot_class_comparison(df)

    print("\nFEATURE SELECTION AUDIT COMPLETED")
    print("Results saved in:", DATA_DIR)


if __name__ == "__main__":
    main()
