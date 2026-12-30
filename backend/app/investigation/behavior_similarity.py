import pandas as pd
import numpy as np
import networkx as nx

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


class BehaviorSimilarity:

    def __init__(self):

        self.graph_path = Path(
            "datasets/processed/amlsim/amlsim_graph.graphml"
        )

        self.cluster_path = Path(
            "datasets/processed/amlsim/temporal/investigations/"
            "suspicious_cluster_membership.csv"
        )

        self.output_dir = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\nInitializing Behaviour Similarity Analyzer...")

        # Load transaction graph
        self.graph = nx.read_graphml(
            self.graph_path
        )

        # Load cluster membership
        self.cluster_data = pd.read_csv(
            self.cluster_path,
            dtype={"account_id": str}
        )

        print("Graph loaded successfully.")
        print("Cluster members:", len(self.cluster_data))

    # --------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------

    def extract_account_features(self, account_ids):

        feature_records = []

        for account_id in account_ids:

            if account_id not in self.graph:
                print(
                    f"Warning: Account {account_id} not found."
                )
                continue

            incoming = list(
                self.graph.in_edges(
                    account_id,
                    keys=True,
                    data=True
                )
            )

            outgoing = list(
                self.graph.out_edges(
                    account_id,
                    keys=True,
                    data=True
                )
            )

            incoming_amounts = [
                float(data.get("amount", 0))
                for _, _, _, data in incoming
            ]

            outgoing_amounts = [
                float(data.get("amount", 0))
                for _, _, _, data in outgoing
            ]

            incoming_senders = {
                str(source)
                for source, _, _, _ in incoming
            }

            outgoing_receivers = {
                str(target)
                for _, target, _, _ in outgoing
            }

            total_received = sum(incoming_amounts)

            total_sent = sum(outgoing_amounts)

            # Repeated outgoing amount frequency
            amount_counts = pd.Series(
                outgoing_amounts,
                dtype=float
            ).value_counts()

            repeated_amount_frequency = (
                amount_counts[amount_counts > 1].sum()
                if not amount_counts.empty
                else 0
            )

            feature_records.append({

                "account_id": account_id,

                "incoming_transactions": len(incoming),

                "outgoing_transactions": len(outgoing),

                "total_received": total_received,

                "total_sent": total_sent,

                "average_incoming_amount": (
                    np.mean(incoming_amounts)
                    if incoming_amounts else 0
                ),

                "average_outgoing_amount": (
                    np.mean(outgoing_amounts)
                    if outgoing_amounts else 0
                ),

                "unique_senders": len(incoming_senders),

                "unique_receivers": len(outgoing_receivers),

                "repeated_outgoing_amount_frequency": (
                    repeated_amount_frequency
                )

            })

        return pd.DataFrame(feature_records)

    # --------------------------------------------------
    # COSINE SIMILARITY
    # --------------------------------------------------

    def calculate_similarity(self, features):

        print("\nCalculating behavioural similarity...")

        if features.empty:
            raise ValueError(
                "No account features available for similarity analysis."
            )

        account_ids = features["account_id"].tolist()

        # Remove account IDs before numerical processing
        numerical_features = features.drop(
            columns=["account_id"]
        )

        # Standardise features
        scaler = StandardScaler()

        scaled_features = scaler.fit_transform(
            numerical_features
        )

        # Calculate cosine similarity
        similarity_matrix = cosine_similarity(
            scaled_features
        )

        similarity_df = pd.DataFrame(
            similarity_matrix,
            index=account_ids,
            columns=account_ids
        )

        print("\nCOSINE SIMILARITY MATRIX")

        print(
            similarity_df.round(4)
        )

        return similarity_df

    # --------------------------------------------------
    # MAIN EXECUTION
    # --------------------------------------------------

    def run(self):

        for cluster_id in self.cluster_data[
            "cluster_id"
        ].dropna().unique():

            print(f"\nAnalysing {cluster_id}...")

            account_ids = self.cluster_data[
                self.cluster_data["cluster_id"] == cluster_id
            ]["account_id"].tolist()

            # Extract behavioural features
            features = self.extract_account_features(
                account_ids
            )

            print("\nBEHAVIOURAL FEATURE MATRIX")

            print(
                features.to_string(index=False)
            )

            # Save feature matrix
            output_file = (
                self.output_dir
                / f"behavior_features_{cluster_id}.csv"
            )

            features.to_csv(
                output_file,
                index=False
            )

            print(
                "\nFeature matrix saved to:",
                output_file
            )

            # Calculate similarity
            similarity = self.calculate_similarity(
                features
            )

            # Save similarity matrix
            similarity_file = (
                self.output_dir
                / f"behavior_similarity_{cluster_id}.csv"
            )

            similarity.to_csv(
                similarity_file
            )

            print(
                "\nSimilarity matrix saved to:",
                similarity_file
            )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    analyzer = BehaviorSimilarity()

    analyzer.run()