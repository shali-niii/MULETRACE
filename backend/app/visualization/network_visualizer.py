import json
import pandas as pd
import networkx as nx

from pathlib import Path
from pyvis.network import Network


class NetworkVisualizer:

    def __init__(self, account_id):

        self.account_id = str(account_id)

        # --------------------------------------------------
        # FILE PATHS
        # --------------------------------------------------

        self.base_dir = Path(__file__).resolve().parents[3]

        self.graph_path = (
            self.base_dir
            / "datasets/processed/amlsim/amlsim_graph.graphml"
        )

        self.investigation_dir = (
            self.base_dir
            / "datasets/processed/amlsim/temporal/investigations"
        )

        self.risk_path = (
            self.investigation_dir
            / "connected_account_risk_assessment.csv"
        )

        self.cluster_path = (
            self.investigation_dir
            / "suspicious_cluster_membership.csv"
        )

        self.output_dir = self.investigation_dir

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\nInitializing MULETRACE Intelligence Network...")

        # --------------------------------------------------
        # LOAD TRANSACTION GRAPH
        # --------------------------------------------------

        if not self.graph_path.exists():
            raise FileNotFoundError(
                f"Graph file not found: {self.graph_path}"
            )

        self.graph = nx.read_graphml(self.graph_path)

        # --------------------------------------------------
        # LOAD MODEL RISK PREDICTIONS
        # --------------------------------------------------

        if not self.risk_path.exists():
            raise FileNotFoundError(
                f"Risk assessment file not found: {self.risk_path}"
            )

        self.risk_data = pd.read_csv(
            self.risk_path,
            dtype={"account_id": str}
        )

        if not self.risk_data.empty:

            required_risk_columns = {
                "account_id",
                "rf_classification",
                "xgb_classification",
                "rf_risk_probability",
                "xgb_risk_probability"
            }

            missing_columns = (
                required_risk_columns - set(self.risk_data.columns)
            )

            if missing_columns:
                raise ValueError(
                    f"Missing columns in risk CSV: {missing_columns}"
                )

            self.risk_data["account_id"] = (
                self.risk_data["account_id"].astype(str)
            )

        self.risk_lookup = (
            self.risk_data.set_index("account_id").to_dict(
                orient="index"
            )
            if not self.risk_data.empty
            else {}
        )

        # --------------------------------------------------
        # LOAD SUSPICIOUS CLUSTERS SAFELY
        # --------------------------------------------------

        try:

            self.cluster_data = pd.read_csv(
                self.cluster_path,
                dtype={"account_id": str}
            )

        except (pd.errors.EmptyDataError, FileNotFoundError):

            print("No suspicious cluster memberships found.")

            self.cluster_data = pd.DataFrame(
                columns=["account_id", "cluster_id"]
            )

        # Handle an empty CSV that contains no column headers
        if self.cluster_data.empty and len(
            self.cluster_data.columns
        ) == 0:

            self.cluster_data = pd.DataFrame(
                columns=["account_id", "cluster_id"]
            )

        # Validate cluster columns
        if not self.cluster_data.empty:

            required_cluster_columns = {
                "account_id",
                "cluster_id"
            }

            missing_columns = (
                required_cluster_columns
                - set(self.cluster_data.columns)
            )

            if missing_columns:
                raise ValueError(
                    f"Missing columns in cluster CSV: {missing_columns}"
                )

            self.cluster_data["account_id"] = (
                self.cluster_data["account_id"].astype(str)
            )

        self.cluster_lookup = dict(
            zip(
                self.cluster_data["account_id"],
                self.cluster_data["cluster_id"]
            )
        )

        print(
            "Graph loaded:",
            self.graph.number_of_nodes(),
            "accounts"
        )

        print(
            "Transactions loaded:",
            self.graph.number_of_edges()
        )

        print(
            "Risk-assessed accounts:",
            len(self.risk_data)
        )

        print(
            "Cluster members:",
            len(self.cluster_lookup)
        )

    # --------------------------------------------------
    # TRANSACTION AMOUNT HELPER
    # --------------------------------------------------

    @staticmethod
    def get_transaction_amount(data):

        amount = data.get(
            "amount",
            data.get("value", 0)
        )

        try:
            return float(amount)

        except (TypeError, ValueError):
            return 0.0

    # --------------------------------------------------
    # NODE COLOUR
    # --------------------------------------------------

    def get_node_colour(self, account_id):

        if account_id == self.account_id:
            return "#2589FF"

        account = self.risk_lookup.get(account_id)

        if account is None:
            return "#8993A4"

        rf_flagged = (
            account["rf_classification"] == "FLAGGED"
        )

        xgb_flagged = (
            account["xgb_classification"] == "FLAGGED"
        )

        if rf_flagged and xgb_flagged:
            return "#FF405D"

        elif rf_flagged or xgb_flagged:
            return "#FF9F43"

        return "#42D392"

    # --------------------------------------------------
    # NODE BORDER
    # --------------------------------------------------

    def get_node_border(self, account_id):

        if account_id in self.cluster_lookup:

            return {
                "color": "#B66CFF",
                "width": 5
            }

        return {
            "color": "#354052",
            "width": 2
        }

    # --------------------------------------------------
    # NODE SIZE
    # --------------------------------------------------

    def get_node_size(self, account_id):

        if account_id == self.account_id:
            return 42

        degree = (
            self.graph.in_degree(account_id)
            + self.graph.out_degree(account_id)
        )

        return min(
            18 + degree * 0.08,
            34
        )

    # --------------------------------------------------
    # NODE INFORMATION
    # --------------------------------------------------

    def get_node_information(self, account_id):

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

        total_received = sum(
            self.get_transaction_amount(data)
            for _, _, _, data in incoming
        )

        total_sent = sum(
            self.get_transaction_amount(data)
            for _, _, _, data in outgoing
        )

        information = [
            f"ACCOUNT: {account_id}",
            "",
            f"Incoming transactions: {len(incoming)}",
            f"Outgoing transactions: {len(outgoing)}",
            f"Total received: {total_received:,.2f}",
            f"Total sent: {total_sent:,.2f}"
        ]

        if account_id == self.account_id:

            information.append("")
            information.append("INVESTIGATED ACCOUNT")

        account = self.risk_lookup.get(account_id)

        if account is not None:

            information.extend([
                "",
                "MODEL RISK ASSESSMENT",
                f"Random Forest: {float(account['rf_risk_probability']):.2%}",
                f"XGBoost: {float(account['xgb_risk_probability']):.2%}",
                f"RF Classification: {account['rf_classification']}",
                f"XGB Classification: {account['xgb_classification']}"
            ])

        if account_id in self.cluster_lookup:

            information.extend([
                "",
                f"Suspicious Cluster: {self.cluster_lookup[account_id]}"
            ])

        return "\n".join(information)

    # --------------------------------------------------
    # EDGE INFORMATION
    # --------------------------------------------------

    def get_edge_information(self, source, target, key, data):

        transaction_id = data.get(
            "transaction_id",
            key
        )

        amount = self.get_transaction_amount(data)

        time = data.get(
            "time",
            "Unknown"
        )

        return (
            f"TRANSACTION\n"
            f"From: {source}\n"
            f"To: {target}\n"
            f"Transaction ID: {transaction_id}\n"
            f"Amount: {amount:,.2f}\n"
            f"Time: {time}"
        )

    # --------------------------------------------------
    # INVESTIGATION SUMMARY
    # --------------------------------------------------

    def get_investigation_summary(self, subgraph):

        account_ids = {
            str(node)
            for node in subgraph.nodes()
        }

        connected_accounts = account_ids - {
            self.account_id
        }

        cluster_members = (
            connected_accounts & set(self.cluster_lookup.keys())
        )

        # Count model classifications
        flagged_by_both = 0
        flagged_by_one = 0
        not_flagged = 0
        unassessed = 0

        for account_id in connected_accounts:

            account = self.risk_lookup.get(account_id)

            if account is None:
                unassessed += 1
                continue

            rf_flagged = (
                account["rf_classification"] == "FLAGGED"
            )

            xgb_flagged = (
                account["xgb_classification"] == "FLAGGED"
            )

            if rf_flagged and xgb_flagged:
                flagged_by_both += 1

            elif rf_flagged or xgb_flagged:
                flagged_by_one += 1

            else:
                not_flagged += 1

        # Count unique suspicious clusters represented
        cluster_ids = {
            self.cluster_lookup[account_id]
            for account_id in cluster_members
        }

        # Total transaction amount in displayed subgraph
        total_transaction_amount = sum(
            self.get_transaction_amount(data)
            for _, _, _, data in subgraph.edges(
                keys=True,
                data=True
            )
        )

        return {

            "investigated_account": self.account_id,

            "connected_accounts": len(connected_accounts),

            "transactions": subgraph.number_of_edges(),

            "suspicious_clusters": len(cluster_ids),

            "cluster_members": len(cluster_members),

            "flagged_by_both": flagged_by_both,

            "flagged_by_one": flagged_by_one,

            "not_flagged": not_flagged,

            "unassessed": unassessed,

            "total_transaction_amount": total_transaction_amount

        }

    # --------------------------------------------------
    # BUILD NETWORK
    # --------------------------------------------------

    # Drawing every connected account produces an unreadable mass, so the
    # picture shows only the most important direct counterparties.
    MAX_PER_SIDE = 12

    def rank_counterparties(self, edges, position):

        totals = {}

        for edge in edges:
            other = str(edge[position])
            if other == self.account_id:
                continue
            totals[other] = (
                totals.get(other, 0) + self.get_transaction_amount(edge[2])
            )

        def priority(item):
            colour = self.get_node_colour(item[0])
            flags = {"#FF405D": 2, "#FF9F43": 1}.get(colour, 0)
            return (flags, item[1])

        return sorted(totals.items(), key=priority, reverse=True)

    def build_network(self):

        if self.account_id not in self.graph:
            raise ValueError(
                f"Investigated account {self.account_id} "
                "does not exist in the transaction graph."
            )

        senders = self.rank_counterparties(
            self.graph.in_edges(self.account_id, data=True), 0
        )
        receivers = self.rank_counterparties(
            self.graph.out_edges(self.account_id, data=True), 1
        )

        shown_in = dict(senders[:self.MAX_PER_SIDE])
        shown_out = {
            account: amount
            for account, amount in receivers
            if account not in shown_in
        }
        shown_out = dict(list(shown_out.items())[:self.MAX_PER_SIDE])

        network = Network(
            height="600px",
            width="100%",
            directed=True,
            bgcolor="#FFFFFF",
            font_color="#131C26",
            cdn_resources="in_line"
        )

        network.set_options(json.dumps({
            "physics": {"enabled": False},
            "interaction": {"hover": True, "zoomView": False}
        }))

        def add(account_id, x, y, size):
            colour = self.get_node_colour(account_id)
            in_cluster = account_id in self.cluster_lookup
            network.add_node(
                account_id,
                label=account_id,
                title=self.get_node_information(account_id),
                x=x,
                y=y,
                physics=False,
                shape="dot",
                size=size,
                color={
                    "background": colour,
                    "border": "#7B3FC4" if in_cluster else colour
                },
                borderWidth=4 if in_cluster else 1,
                font={"size": 18, "color": "#131C26"}
            )

        add(self.account_id, 0, 0, 34)

        largest = max(
            list(shown_in.values()) + list(shown_out.values()) + [1]
        )

        for group, x, incoming in ((shown_in, -450, True),
                                   (shown_out, 450, False)):

            for index, (account_id, amount) in enumerate(group.items()):

                add(account_id, x, (index - (len(group) - 1) / 2) * 55, 13)

                source, target = (
                    (account_id, self.account_id) if incoming
                    else (self.account_id, account_id)
                )

                network.add_edge(
                    source,
                    target,
                    title=f"{source} to {target}: {amount:,.2f} in total",
                    width=1 + 5 * amount / largest,
                    color="#9AA8B6"
                )

        sender_total = len(senders)
        receiver_total = len(receivers)

        header = f"""
        <style>
            body {{ margin: 0; font-family: Arial, sans-serif; color: #131C26; }}
            .card {{ border: 0; }}
            #mynetwork {{ border: 0 !important; }}
            .key {{ padding: 10px 14px; font-size: 13px; line-height: 1.7; }}
            .dot {{ display: inline-block; width: 10px; height: 10px;
                    border-radius: 50%; margin: 0 5px 0 14px; }}
        </style>
        <div class="key">
            <b>Account {self.account_id}</b>: showing
            {len(shown_in)} of {sender_total} senders (left) and
            {len(shown_out)} of {receiver_total} receivers (right).
            Flagged accounts are picked first, then the largest amounts.<br>
            <span class="dot" style="background:#2589FF;margin-left:0"></span>Investigated
            <span class="dot" style="background:#FF405D"></span>Flagged by both models
            <span class="dot" style="background:#FF9F43"></span>Flagged by one
            <span class="dot" style="background:#42D392"></span>Not flagged
            <span class="dot" style="background:#8993A4"></span>Not assessed
            <span class="dot" style="border:2px solid #7B3FC4;width:8px;height:8px"></span>In a suspicious cluster
        </div>
        """

        output_file = (
            self.output_dir
            / f"network_visualization_{self.account_id}.html"
        )

        html_content = network.generate_html().replace(
            "<body>", "<body>" + header, 1
        )

        output_file.write_text(html_content, encoding="utf-8")

        print("Saved to:", output_file)

        return output_file


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    account_id = input(
        "\nEnter account ID to visualise: "
    ).strip()

    visualizer = NetworkVisualizer(
        account_id
    )

    visualizer.build_network()