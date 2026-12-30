import pandas as pd
import networkx as nx
import json

from pathlib import Path


class SuspiciousClusterDetector:

    def __init__(self):

        print("\nInitializing Suspicious Cluster Detector...")

        # ---------------------------------------------
        # FILE PATHS
        # ---------------------------------------------

        self.graph_path = Path(
            "datasets/processed/amlsim/amlsim_graph.graphml"
        )

        self.risk_path = Path(
            "datasets/processed/amlsim/temporal/investigations/"
            "connected_account_risk_assessment.csv"
        )

        self.output_dir = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ---------------------------------------------
        # LOAD TRANSACTION GRAPH
        # ---------------------------------------------

        print("\nLoading transaction graph...")

        self.graph = nx.read_graphml(
            self.graph_path
        )

        print("Graph nodes:", self.graph.number_of_nodes())
        print("Graph edges:", self.graph.number_of_edges())

        # ---------------------------------------------
        # LOAD ACCOUNT RISK ASSESSMENT
        # ---------------------------------------------

        print("\nLoading account risk assessment...")

        self.risk_data = pd.read_csv(
            self.risk_path,
            dtype={"account_id": str}
        )

        print(
            "Accounts assessed:",
            len(self.risk_data)
        )

        print("\nSuspicious Cluster Detector initialized.")

    # --------------------------------------------------
    # IDENTIFY ACCOUNTS FLAGGED BY BOTH MODELS
    # --------------------------------------------------

    def get_suspicious_accounts(self):

        suspicious_accounts = self.risk_data[
            (
                self.risk_data["rf_classification"]
                == "FLAGGED"
            )
            &
            (
                self.risk_data["xgb_classification"]
                == "FLAGGED"
            )
        ]

        account_ids = set(
            suspicious_accounts["account_id"].astype(str)
        )

        print("\nACCOUNTS FLAGGED BY BOTH MODELS")
        print("-" * 60)

        print(
            "Total suspicious accounts:",
            len(account_ids)
        )

        print(sorted(account_ids))

        return suspicious_accounts, account_ids

    # --------------------------------------------------
    # DETECT CONNECTED SUSPICIOUS CLUSTERS
    # --------------------------------------------------

    def detect_clusters(self):

        print("\nDetecting suspicious network clusters...")

        suspicious_data, suspicious_accounts = (
            self.get_suspicious_accounts()
        )

        # Keep only suspicious accounts present in graph
        available_accounts = {
            str(node)
            for node in self.graph.nodes()
        }

        suspicious_accounts = (
            suspicious_accounts & available_accounts
        )

        # Extract transactions between suspicious accounts
        suspicious_subgraph = self.graph.subgraph(
            suspicious_accounts
        ).copy()

        # Ignore transaction direction for connectivity
        undirected_graph = suspicious_subgraph.to_undirected()

        # Find connected components
        components = list(
            nx.connected_components(undirected_graph)
        )

        # Sort largest clusters first
        components.sort(
            key=len,
            reverse=True
        )

        cluster_records = []

        cluster_summaries = []

        cluster_number = 0

        print("\nCLUSTER DETECTION RESULTS")
        print("-" * 60)

        for component in components:

            # Ignore isolated accounts for cluster numbering
            if len(component) < 2:
                continue

            cluster_number += 1

            cluster_id = f"CLUSTER_{cluster_number}"

            cluster_graph = suspicious_subgraph.subgraph(
                component
            )

            transaction_count = (
                cluster_graph.number_of_edges()
            )

            cluster_summary = {
                "cluster_id": cluster_id,
                "account_count": len(component),
                "transaction_count": transaction_count,
                "accounts": sorted(component)
            }

            cluster_summaries.append(
                cluster_summary
            )

            for account_id in component:

                account_risk = suspicious_data[
                    suspicious_data["account_id"]
                    == account_id
                ]

                if account_risk.empty:
                    continue

                account_risk = account_risk.iloc[0]

                cluster_records.append({

                    "cluster_id": cluster_id,

                    "account_id": account_id,

                    "rf_risk_probability": float(
                        account_risk["rf_risk_probability"]
                    ),

                    "xgb_risk_probability": float(
                        account_risk["xgb_risk_probability"]
                    ),

                    "transaction_count_in_cluster": (
                        transaction_count
                    )
                })

            print(f"\n{cluster_id}")

            print(
                "Accounts:",
                len(component)
            )

            print(
                "Transactions:",
                transaction_count
            )

            print(
                "Account IDs:",
                sorted(component)
            )

        # ---------------------------------------------
        # HANDLE ISOLATED SUSPICIOUS ACCOUNTS
        # ---------------------------------------------

        clustered_accounts = {
            account_id
            for component in components
            if len(component) >= 2
            for account_id in component
        }

        isolated_accounts = (
            suspicious_accounts - clustered_accounts
        )

        print("\nSUMMARY")
        print("-" * 60)

        print(
            "Accounts flagged by both models:",
            len(suspicious_accounts)
        )

        print(
            "Connected suspicious clusters:",
            cluster_number
        )

        print(
            "Accounts belonging to clusters:",
            len(clustered_accounts)
        )

        print(
            "Isolated suspicious accounts:",
            len(isolated_accounts)
        )

        # ---------------------------------------------
        # SAVE CLUSTER MEMBERSHIP CSV
        # ---------------------------------------------

        cluster_df = pd.DataFrame(
            cluster_records
        )

        csv_path = (
            self.output_dir
            / "suspicious_cluster_membership.csv"
        )

        cluster_df.to_csv(
            csv_path,
            index=False
        )

        # ---------------------------------------------
        # SAVE CLUSTER SUMMARY JSON
        # ---------------------------------------------

        summary = {

            "total_accounts_flagged_by_both_models": (
                len(suspicious_accounts)
            ),

            "total_connected_clusters": cluster_number,

            "accounts_in_clusters": len(
                clustered_accounts
            ),

            "isolated_suspicious_accounts": sorted(
                isolated_accounts
            ),

            "clusters": cluster_summaries,

            "interpretation": (
                "Clusters represent groups of accounts flagged by "
                "both models and connected through observed transactions. "
                "They are investigation candidates, not confirmed "
                "money-mule networks."
            )
        }

        json_path = (
            self.output_dir
            / "suspicious_cluster_summary.json"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        print("\nCluster membership saved to:")
        print(csv_path)

        print("\nCluster summary saved to:")
        print(json_path)

        return cluster_df, summary


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    detector = SuspiciousClusterDetector()

    cluster_df, summary = detector.detect_clusters()