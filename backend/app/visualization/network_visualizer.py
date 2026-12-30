import pandas as pd
import networkx as nx
from pathlib import Path
from pyvis.network import Network


class NetworkVisualizer:

    def __init__(self, account_id):

        self.account_id = str(account_id)

        # File paths
        self.graph_path = Path(
            "datasets/processed/amlsim/amlsim_graph.graphml"
        )

        self.risk_path = Path(
            "datasets/processed/amlsim/temporal/investigations/"
            "connected_account_risk_assessment.csv"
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

        print("\nInitializing MULETRACE Network Visualizer...")

        # Load transaction graph
        print("\nLoading transaction graph...")

        self.graph = nx.read_graphml(
            self.graph_path
        )

        print("Graph nodes:", self.graph.number_of_nodes())
        print("Graph edges:", self.graph.number_of_edges())

        # Load connected account risk assessment
        print("\nLoading connected account risk assessment...")

        self.risk_data = pd.read_csv(
            self.risk_path,
            dtype={"account_id": str}
        )

        print(
            "Risk-assessed accounts:",
            len(self.risk_data)
        )

        # Load suspicious cluster membership
        print("\nLoading suspicious cluster membership...")

        self.cluster_data = pd.read_csv(
            self.cluster_path,
            dtype={"account_id": str}
        )

        self.cluster_lookup = dict(
            zip(
                self.cluster_data["account_id"],
                self.cluster_data["cluster_id"]
            )
        )

        print(
            "Accounts belonging to suspicious clusters:",
            len(self.cluster_lookup)
        )

        print("\nNetwork Visualizer initialized successfully.")

    # --------------------------------------------------
    # NODE COLOUR
    # --------------------------------------------------

    def get_node_colour(self, account_id):

        if account_id == self.account_id:
            return "#2196F3"

        account = self.risk_data[
            self.risk_data["account_id"] == account_id
        ]

        if account.empty:
            return "#9E9E9E"

        account = account.iloc[0]

        rf_flagged = (
            account["rf_classification"] == "FLAGGED"
        )

        xgb_flagged = (
            account["xgb_classification"] == "FLAGGED"
        )

        if rf_flagged and xgb_flagged:
            return "#E53935"

        elif rf_flagged or xgb_flagged:
            return "#FB8C00"

        return "#43A047"

    # --------------------------------------------------
    # NODE BORDER
    # --------------------------------------------------

    def get_node_border(self, account_id):

        if account_id in self.cluster_lookup:
            return {
                "color": "#8E24AA",
                "width": 6
            }

        return {
            "color": "#444444",
            "width": 2
        }

    # --------------------------------------------------
    # NODE INFORMATION
    # --------------------------------------------------

    def get_node_information(self, account_id):

        if account_id == self.account_id:

            return (
                f"Account ID: {account_id}\n"
                "Investigated Account"
            )

        account = self.risk_data[
            self.risk_data["account_id"] == account_id
        ]

        if account.empty:

            return f"Account ID: {account_id}"

        account = account.iloc[0]

        information = (
            f"Account ID: {account_id}\n"
            f"Random Forest Risk: "
            f"{account['rf_risk_probability']:.2%}\n"
            f"XGBoost Risk: "
            f"{account['xgb_risk_probability']:.2%}\n"
            f"Random Forest: "
            f"{account['rf_classification']}\n"
            f"XGBoost: "
            f"{account['xgb_classification']}"
        )

        # Add cluster information
        if account_id in self.cluster_lookup:

            cluster_id = self.cluster_lookup[account_id]

            information += (
                f"\n\nSuspicious Cluster: {cluster_id}"
                "\nConnected to other jointly flagged accounts"
            )

        return information

    # --------------------------------------------------
    # BUILD NETWORK
    # --------------------------------------------------

    def build_network(self):

        print("\nBuilding investigation network...")

        # Select investigated account and assessed accounts
        selected_accounts = set(
            self.risk_data["account_id"].astype(str)
        )

        selected_accounts.add(self.account_id)

        selected_nodes = [
            node
            for node in self.graph.nodes()
            if str(node) in selected_accounts
        ]

        subgraph = self.graph.subgraph(
            selected_nodes
        ).copy()

        print(
            "Accounts in visualisation:",
            subgraph.number_of_nodes()
        )

        print(
            "Transactions in visualisation:",
            subgraph.number_of_edges()
        )

        # Create interactive PyVis network
        network = Network(
            height="100vh",
            width="100%",
            directed=True,
            bgcolor="#FFFFFF",
            font_color="#222222",
            notebook=False,
            cdn_resources="in_line"
        )

        # Graph physics
        network.barnes_hut(
            gravity=-30000,
            central_gravity=0.3,
            spring_length=150,
            spring_strength=0.05,
            damping=0.09
        )

        # Add nodes
        for node in subgraph.nodes():

            account_id = str(node)

            colour = self.get_node_colour(
                account_id
            )

            information = self.get_node_information(
                account_id
            )

            border = self.get_node_border(
                account_id
            )

            network.add_node(
                account_id,
                label=account_id,
                title=information,
                color={
                    "background": colour,
                    "border": border["color"]
                },
                size=38 if account_id == self.account_id else 22,
                font={
                    "size": 16,
                    "color": "#222222",
                    "face": "Arial"
                },
                borderWidth=border["width"],
                labelHighlightBold=True
            )

        # --------------------------------------------------
        # ADD TRANSACTION EDGES
        # --------------------------------------------------

        for source, target, key, data in subgraph.edges(
            keys=True,
            data=True
        ):

            amount = data.get(
                "amount",
                "Unknown"
            )

            time = data.get(
                "time",
                "Unknown"
            )

            transaction_id = data.get(
                "transaction_id",
                key
            )

            edge_information = (
                f"Transaction ID: {transaction_id}\n"
                f"Amount: {amount}\n"
                f"Time: {time}"
            )

            network.add_edge(
                str(source),
                str(target),
                title=edge_information,
                label=str(amount),
                arrows="to"
            )

        # --------------------------------------------------
        # SAVE HTML
        # --------------------------------------------------

        output_file = (
            self.output_dir
            / f"network_visualization_{self.account_id}.html"
        )

        network.save_graph(
            str(output_file)
        )

        # --------------------------------------------------
        # CUSTOM TITLE AND MINIMAL LEGEND
        # --------------------------------------------------

        custom_ui = """
        <style>

            body {
                margin: 0;
                overflow: hidden;
                font-family: Arial, sans-serif;
            }

            #mynetwork {
                width: 100%;
                height: 100vh;
                border: none;
            }

            .muletrace-title {
                position: fixed;
                top: 18px;
                left: 25px;
                z-index: 9999;
                font-family: Arial, sans-serif;
                font-size: 27px;
                font-weight: 600;
                color: #252525;
                background: rgba(255,255,255,0.85);
                padding: 8px 12px;
                border-radius: 5px;
                pointer-events: none;
            }

            .muletrace-legend {
                position: fixed;
                bottom: 25px;
                right: 25px;
                z-index: 9999;
                font-family: Arial, sans-serif;
                font-size: 13px;
                color: #333333;
                line-height: 1.9;
                background: rgba(255,255,255,0.88);
                padding: 10px 14px;
                border-radius: 6px;
                pointer-events: none;
            }

            .legend-item {
                white-space: nowrap;
            }

            .legend-dot {
                font-size: 17px;
                margin-right: 6px;
            }

            .legend-border {
                display: inline-block;
                width: 11px;
                height: 11px;
                border: 3px solid #8E24AA;
                border-radius: 50%;
                margin-right: 7px;
                vertical-align: middle;
            }

        </style>

        <div class="muletrace-title">
            MULETRACE | Investigation Network
        </div>

        <div class="muletrace-legend">

            <div class="legend-item">
                <span class="legend-dot" style="color:#2196F3;">●</span>
                Investigated Account
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="color:#E53935;">●</span>
                Flagged by Both Models
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="color:#FB8C00;">●</span>
                Flagged by One Model
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="color:#43A047;">●</span>
                Not Flagged by Either Model
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="color:#9E9E9E;">●</span>
                No Risk Assessment
            </div>

            <div class="legend-item">
                <span class="legend-border"></span>
                Suspicious Cluster Member
            </div>

            <div style="font-size:11px; color:#777777; margin-top:5px;">
                → Transaction direction
            </div>

        </div>
        """

        # Insert custom interface into HTML
        with open(
            output_file,
            "r",
            encoding="utf-8"
        ) as file:

            html_content = file.read()

        html_content = html_content.replace(
            "</body>",
            custom_ui + "\n</body>"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(html_content)

        # --------------------------------------------------
        # FINAL OUTPUT
        # --------------------------------------------------

        print("\nNetwork visualisation generated successfully!")

        print("Nodes:", subgraph.number_of_nodes())
        print("Edges:", subgraph.number_of_edges())

        print(
            "Cluster members visualised:",
            sum(
                str(node) in self.cluster_lookup
                for node in subgraph.nodes()
            )
        )

        print("\nSaved to:", output_file)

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