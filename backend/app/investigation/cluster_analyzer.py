import json
import networkx as nx
import pandas as pd

from pathlib import Path
from collections import Counter
from itertools import islice


# Dense clusters can hold millions of cycles, which exhausts memory.
MAX_CYCLES = 1000


class ClusterAnalyzer:

    def __init__(self, account_id=None):

        self.account_id = (
            str(account_id) if account_id is not None
            else "unscoped"
        )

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

        print("\nInitializing Cluster Analyzer...")
        print("Investigation Account:", self.account_id)

        self.graph = nx.read_graphml(
            self.graph_path
        )

        self.cluster_data = pd.read_csv(
            self.cluster_path,
            dtype={"account_id": str}
        )

        print(
            "Clusters loaded:",
            self.cluster_data["cluster_id"].nunique()
        )

        print(
            "Cluster members:",
            len(self.cluster_data)
        )

    # --------------------------------------------------
    # GET CLUSTER TRANSACTIONS
    # --------------------------------------------------

    def get_cluster_transactions(self, cluster_id):

        cluster_accounts = set(
            self.cluster_data[
                self.cluster_data["cluster_id"] == cluster_id
            ]["account_id"]
        )

        transactions = []

        for source, target, key, data in self.graph.edges(
            keys=True,
            data=True
        ):

            source = str(source)
            target = str(target)

            if (
                source in cluster_accounts
                or target in cluster_accounts
            ):

                transactions.append({
                    "source": source,
                    "target": target,
                    "amount": float(data.get("amount", 0)),
                    "time": int(data.get("time", 0)),
                    "transaction_id": str(
                        data.get("transaction_id", key)
                    ),
                    "internal": (
                        source in cluster_accounts
                        and target in cluster_accounts
                    )
                })

        return cluster_accounts, pd.DataFrame(transactions)

    # --------------------------------------------------
    # ACCOUNT-LEVEL ANALYSIS
    # --------------------------------------------------

    def analyse_accounts(
        self,
        cluster_accounts,
        transactions
    ):

        account_results = []

        for account_id in sorted(cluster_accounts):

            incoming = transactions[
                transactions["target"] == account_id
            ]

            outgoing = transactions[
                transactions["source"] == account_id
            ]

            incoming_amounts = incoming["amount"].tolist()
            outgoing_amounts = outgoing["amount"].tolist()

            repeated_amounts = {
                str(amount): count
                for amount, count in Counter(
                    outgoing_amounts
                ).items()
                if count > 1
            }

            unique_incoming = incoming["source"].nunique()
            unique_outgoing = outgoing["target"].nunique()

            account_results.append({

                "account_id": account_id,

                "incoming_transactions": len(incoming),

                "outgoing_transactions": len(outgoing),

                "total_received": round(
                    sum(incoming_amounts), 2
                ),

                "total_sent": round(
                    sum(outgoing_amounts), 2
                ),

                "unique_senders": unique_incoming,

                "unique_receivers": unique_outgoing,

                "repeated_outgoing_amounts": repeated_amounts

            })

        return pd.DataFrame(account_results)

    # --------------------------------------------------
    # ACCOUNT ROLE ANALYSIS
    # --------------------------------------------------

    def identify_account_roles(self, account_results):

        roles = {}

        for _, row in account_results.iterrows():

            account_id = row["account_id"]

            incoming = row["incoming_transactions"]
            outgoing = row["outgoing_transactions"]

            if incoming > 0 and outgoing > 0:

                role = "INTERMEDIATE"

            elif outgoing > 0:

                role = "SOURCE"

            elif incoming > 0:

                role = "RECIPIENT"

            else:

                role = "NO_ACTIVITY"

            roles[account_id] = role

        return roles

    # --------------------------------------------------
    # TRANSACTION TIMELINE
    # --------------------------------------------------

    def analyse_timeline(self, transactions):

        timeline = []

        if transactions.empty:
            return timeline

        grouped = transactions.groupby("time")

        for time, group in grouped:

            timeline.append({

                "time": int(time),

                "transaction_count": len(group),

                "total_amount": round(
                    group["amount"].sum(), 2
                )

            })

        return timeline

    # --------------------------------------------------
    # CLUSTER STRUCTURE
    # --------------------------------------------------

    def analyse_cluster_structure(
        self,
        cluster_accounts,
        transactions
    ):

        internal = transactions[
            transactions["internal"] == True
        ]

        external = transactions[
            transactions["internal"] == False
        ]

        internal_graph = nx.DiGraph()

        internal_graph.add_nodes_from(cluster_accounts)

        for _, row in internal.iterrows():

            internal_graph.add_edge(
                row["source"],
                row["target"]
            )

        cycles = list(
            islice(nx.simple_cycles(internal_graph), MAX_CYCLES + 1)
        )
        truncated = len(cycles) > MAX_CYCLES
        cycles = cycles[:MAX_CYCLES]

        return {

            "cluster_account_count": len(cluster_accounts),

            "internal_transaction_count": len(internal),

            "external_transaction_count": len(external),

            "internal_transaction_amount": round(
                internal["amount"].sum(), 2
            ),

            "external_transaction_amount": round(
                external["amount"].sum(), 2
            ),

            "directed_cycle_count": len(cycles),

            # True means the count above is a lower bound
            "directed_cycles_truncated": truncated,

            "directed_cycles": cycles

        }

    # --------------------------------------------------
    # COMPLETE CLUSTER ANALYSIS
    # --------------------------------------------------

    def analyse_cluster(self, cluster_id):

        print(
            f"\nAnalysing cluster {cluster_id} "
            f"for account {self.account_id}..."
        )

        cluster_accounts, transactions = (
            self.get_cluster_transactions(cluster_id)
        )

        if transactions.empty:

            print("No transactions found.")

            return None

        account_results = self.analyse_accounts(
            cluster_accounts,
            transactions
        )

        roles = self.identify_account_roles(
            account_results
        )

        timeline = self.analyse_timeline(
            transactions
        )

        structure = self.analyse_cluster_structure(
            cluster_accounts,
            transactions
        )

        account_results["account_role"] = (
            account_results["account_id"].map(roles)
        )

        report = {

            "investigation_account_id": self.account_id,

            "cluster_id": cluster_id,

            "accounts": account_results.to_dict(
                orient="records"
            ),

            "cluster_structure": structure,

            "transaction_timeline": timeline,

            "interpretation": (
                "This analysis describes observed transaction "
                "behaviour among cluster members and their external "
                "counterparties. Account roles are heuristic "
                "descriptions, not confirmed criminal roles."
            )

        }

        # --------------------------------------------------
        # SAVE ACCOUNT-SPECIFIC JSON REPORT
        # --------------------------------------------------

        output_file = (
            self.output_dir
            / (
                f"cluster_analysis_{self.account_id}_"
                f"{cluster_id}.json"
            )
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        # --------------------------------------------------
        # SAVE ACCOUNT-SPECIFIC CSV
        # --------------------------------------------------

        csv_file = (
            self.output_dir
            / (
                f"cluster_account_analysis_{self.account_id}_"
                f"{cluster_id}.csv"
            )
        )

        account_results.to_csv(
            csv_file,
            index=False
        )

        print("\nCLUSTER ANALYSIS SUMMARY")

        print(
            "Investigation account:",
            self.account_id
        )

        print(
            "Accounts:",
            len(cluster_accounts)
        )

        print(
            "Internal transactions:",
            structure["internal_transaction_count"]
        )

        print(
            "External transactions:",
            structure["external_transaction_count"]
        )

        print("\nAccount-level results:")

        print(
            account_results.to_string(index=False)
        )

        print(
            "\nDirected cycles:",
            structure["directed_cycle_count"]
        )

        print(
            "\nJSON saved to:",
            output_file
        )

        print(
            "CSV saved to:",
            csv_file
        )

        return report

    # --------------------------------------------------
    # MAIN EXECUTION
    # --------------------------------------------------

    def run(self):

        cluster_ids = (
            self.cluster_data["cluster_id"]
            .dropna()
            .unique()
        )

        for cluster_id in cluster_ids:

            self.analyse_cluster(
                cluster_id
            )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    analyzer = ClusterAnalyzer()

    analyzer.run()