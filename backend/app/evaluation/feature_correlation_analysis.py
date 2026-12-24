
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# Define paths
DATA_DIR = Path("datasets/processed/amlsim")
OUTPUT_DIR = DATA_DIR / "visualizations"

INPUT_FILE = DATA_DIR / "true_false_positive_comparison.csv"


def load_data():
    """Load the true positive vs false positive dataset."""

    df = pd.read_csv(INPUT_FILE)

    return df


def calculate_correlations(df):
    """Calculate Pearson and Spearman correlations."""

    features = [
        "total_incoming",
        "total_outgoing",
        "unique_senders",
        "unique_receivers",
        "total_transactions",
        "net_flow"
    ]

    feature_data = df[features]

    pearson_corr = feature_data.corr(method="pearson")
    spearman_corr = feature_data.corr(method="spearman")

    return pearson_corr, spearman_corr


def plot_correlation_heatmap(correlation, method):
    """Generate and save a correlation heatmap."""

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title(f"{method} Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{method.lower()}_correlation_heatmap.png",
        dpi=300
    )

    plt.close()


def main():

    print("Loading comparison dataset...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print("Calculating correlations...")

    pearson_corr, spearman_corr = calculate_correlations(df)

    print("\nPEARSON CORRELATION MATRIX")
    print(pearson_corr.round(3).to_string())

    print("\nSPEARMAN CORRELATION MATRIX")
    print(spearman_corr.round(3).to_string())

    # Save correlation matrices
    pearson_corr.to_csv(
        DATA_DIR / "pearson_correlation.csv"
    )

    spearman_corr.to_csv(
        DATA_DIR / "spearman_correlation.csv"
    )

    # Generate visualizations
    plot_correlation_heatmap(pearson_corr, "Pearson")
    plot_correlation_heatmap(spearman_corr, "Spearman")

    print("\nFeature correlation analysis completed!")
    print("Results saved in:", DATA_DIR)


if __name__ == "__main__":
    main()
