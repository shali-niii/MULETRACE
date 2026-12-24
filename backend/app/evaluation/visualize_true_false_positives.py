
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# Paths
DATA_DIR = Path("datasets/processed/amlsim")
OUTPUT_DIR = DATA_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "true_false_positive_comparison.csv"


def load_data():
    """Load the TP vs FP comparison dataset."""

    df = pd.read_csv(INPUT_FILE)

    return df


def plot_boxplots(df):
    """Compare feature distributions using box plots."""

    features = [
        "total_incoming",
        "total_outgoing",
        "unique_senders",
        "unique_receivers",
        "total_transactions",
        "net_flow"
    ]

    for feature in features:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="detection_result",
            y=feature
        )

        plt.title(f"TP vs FP: {feature}")
        plt.xlabel("Detection Result")
        plt.ylabel(feature)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{feature}_boxplot.png",
            dpi=300
        )

        plt.close()


def plot_scatter(df):
    """Compare incoming and outgoing transaction amounts."""

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=df,
        x="total_incoming",
        y="total_outgoing",
        hue="detection_result",
        alpha=0.6
    )

    plt.title("Incoming vs Outgoing Transaction Amounts")
    plt.xlabel("Total Incoming")
    plt.ylabel("Total Outgoing")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "incoming_vs_outgoing_scatter.png",
        dpi=300
    )

    plt.close()


def plot_transaction_distribution(df):
    """Compare transaction count distributions."""

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="total_transactions",
        hue="detection_result",
        bins=30,
        kde=True,
        element="step",
        stat="density",
        common_norm=False
    )

    plt.title("Transaction Count Distribution: TP vs FP")
    plt.xlabel("Total Transactions")
    plt.ylabel("Density")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "transaction_distribution.png",
        dpi=300
    )

    plt.close()


def main():

    print("Loading comparison dataset...")

    df = load_data()

    print("Generating box plots...")
    plot_boxplots(df)

    print("Generating scatter plot...")
    plot_scatter(df)

    print("Generating transaction distribution...")
    plot_transaction_distribution(df)

    print("\nVisual analysis completed successfully!")
    print("Graphs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
