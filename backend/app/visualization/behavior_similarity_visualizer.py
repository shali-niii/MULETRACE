import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from pathlib import Path


class BehaviorSimilarityVisualizer:

    def __init__(self):

        self.input_dir = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        self.output_dir = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def plot_similarity(self, cluster_id):

        input_file = (
            self.input_dir
            / f"behavior_similarity_{cluster_id}.csv"
        )

        similarity_df = pd.read_csv(
            input_file,
            index_col=0
        )

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            similarity_df,
            annot=True,
            cmap="YlGnBu",
            fmt=".2f",
            vmin=-1,
            vmax=1,
            linewidths=0.5
        )

        plt.title(
            f"Behavioural Similarity - {cluster_id}"
        )

        plt.xlabel("Account ID")
        plt.ylabel("Account ID")

        plt.tight_layout()

        output_file = (
            self.output_dir
            / f"behavior_similarity_heatmap_{cluster_id}.png"
        )

        plt.savefig(
            output_file,
            dpi=300
        )

        plt.show()

        print("\nHeatmap saved to:", output_file)


if __name__ == "__main__":

    visualizer = BehaviorSimilarityVisualizer()

    visualizer.plot_similarity("CLUSTER_1")