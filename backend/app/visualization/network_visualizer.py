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

    def build_network(self):

        print("\nBuilding intelligence network...")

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

        if self.account_id not in {
            str(node) for node in selected_nodes
        }:

            raise ValueError(
                f"Investigated account {self.account_id} "
                "does not exist in the transaction graph."
            )

        subgraph = self.graph.subgraph(
            selected_nodes
        ).copy()

        print(
            "Selected accounts:",
            subgraph.number_of_nodes()
        )

        print(
            "Selected transactions:",
            subgraph.number_of_edges()
        )

        # Calculate actual investigation summary
        summary = self.get_investigation_summary(
            subgraph
        )

        # --------------------------------------------------
        # CREATE DARK NETWORK
        # --------------------------------------------------

        network = Network(
            height="100vh",
            width="100%",
            directed=True,
            bgcolor="#090D16",
            font_color="#E5EAF3",
            notebook=False,
            cdn_resources="in_line",
            select_menu=False,
            filter_menu=False
        )

        # --------------------------------------------------
        # NETWORK PHYSICS AND APPEARANCE
        # --------------------------------------------------

        options = {

            "nodes": {

                "shape": "dot",

                "borderWidth": 2,

                "borderWidthSelected": 5,

                "font": {
                    "size": 14,
                    "color": "#E5EAF3",
                    "face": "Arial",
                    "strokeWidth": 0
                },

                "shadow": {
                    "enabled": True,
                    "color": "rgba(0,0,0,0.65)",
                    "size": 18,
                    "x": 0,
                    "y": 0
                },

                "scaling": {
                    "min": 15,
                    "max": 45
                }
            },

            "edges": {

                "width": 1.2,

                "color": {
                    "color": "rgba(125,145,175,0.30)",
                    "highlight": "#62A8FF",
                    "hover": "#62A8FF",
                    "inherit": False
                },

                "arrows": {
                    "to": {
                        "enabled": True,
                        "scaleFactor": 0.5
                    }
                },

                "smooth": {
                    "enabled": True,
                    "type": "curvedCW",
                    "roundness": 0.15
                },

                "selectionWidth": 2,
                "hoverWidth": 2
            },

            "physics": {

                "enabled": True,

                "barnesHut": {
                    "gravitationalConstant": -45000,
                    "centralGravity": 0.25,
                    "springLength": 180,
                    "springConstant": 0.025,
                    "damping": 0.12,
                    "avoidOverlap": 0.5
                },

                "minVelocity": 0.75,

                "stabilization": {
                    "enabled": True,
                    "iterations": 1000,
                    "updateInterval": 100
                }
            },

            "interaction": {

                "hover": True,

                "tooltipDelay": 150,

                "navigationButtons": False,

                "keyboard": True,

                "multiselect": True,

                "hideEdgesOnDrag": True,

                "zoomView": True,

                "dragView": True
            }
        }

        network.set_options(
            json.dumps(options)
        )

        # --------------------------------------------------
        # ADD NODES
        # --------------------------------------------------

        for node in subgraph.nodes():

            account_id = str(node)

            colour = self.get_node_colour(
                account_id
            )

            border = self.get_node_border(
                account_id
            )

            information = self.get_node_information(
                account_id
            )

            size = self.get_node_size(
                account_id
            )

            network.add_node(

                account_id,

                label=account_id,

                title=information,

                size=size,

                color={
                    "background": colour,
                    "border": border["color"],
                    "highlight": {
                        "background": colour,
                        "border": "#FFFFFF"
                    },
                    "hover": {
                        "background": colour,
                        "border": "#FFFFFF"
                    }
                },

                borderWidth=border["width"],

                font={
                    "size": 13,
                    "color": "#E5EAF3",
                    "face": "Arial",
                    "strokeWidth": 0
                },

                shadow={
                    "enabled": True,
                    "color": colour,
                    "size": 20,
                    "x": 0,
                    "y": 0
                },

                labelHighlightBold=True
            )

        # --------------------------------------------------
        # ADD TRANSACTION EDGES
        # --------------------------------------------------

        for source, target, key, data in subgraph.edges(
            keys=True,
            data=True
        ):

            edge_information = self.get_edge_information(
                source,
                target,
                key,
                data
            )

            network.add_edge(

                str(source),

                str(target),

                title=edge_information,

                arrows="to",

                color={
                    "color": "rgba(125,145,175,0.30)",
                    "highlight": "#62A8FF",
                    "hover": "#62A8FF"
                },

                width=1,

                smooth={
                    "enabled": True,
                    "type": "curvedCW",
                    "roundness": 0.15
                }
            )

        # --------------------------------------------------
        # CUSTOM DARK DASHBOARD INTERFACE
        # --------------------------------------------------

        custom_ui = f"""

        <style>

            html, body {{
                margin: 0;
                padding: 0;
                width: 100%;
                height: 100%;
                overflow: hidden;
                background: #090D16;
                font-family: Arial, sans-serif;
            }}

            #mynetwork {{
                width: 100%;
                height: 100vh;
                background: #090D16;
                border: none;
            }}

            .muletrace-header {{
                position: fixed;
                top: 22px;
                left: 25px;
                z-index: 9999;
                background: rgba(17,24,39,0.97);
                border: 1px solid #28364B;
                border-radius: 10px;
                padding: 14px 20px;
                color: #E5EAF3;
                box-shadow: 0 5px 25px rgba(0,0,0,0.4);
                pointer-events: none;
            }}

            .muletrace-header h2 {{
                margin: 0;
                font-size: 22px;
                letter-spacing: 1.5px;
                color: #62A8FF;
            }}

            .muletrace-header p {{
                margin: 6px 0 0;
                font-size: 11px;
                color: #8B9BB4;
                letter-spacing: 1px;
            }}

            .investigation-summary {{
                position: fixed;
                top: 22px;
                right: 25px;
                z-index: 9999;
                width: 255px;
                padding: 17px 20px;
                background: rgba(17,24,39,0.97);
                border: 1px solid #28364B;
                border-radius: 10px;
                color: #E5EAF3;
                box-shadow: 0 5px 25px rgba(0,0,0,0.4);
                pointer-events: none;
            }}

            .summary-heading {{
                color: #8293AD;
                font-size: 11px;
                font-weight: bold;
                letter-spacing: 1.5px;
                margin-bottom: 12px;
            }}

            .summary-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 12px;
                padding: 9px 0;
                border-bottom: 1px solid #28364B;
                font-size: 11px;
            }}

            .summary-row strong {{
                color: #62A8FF;
                text-align: right;
            }}

            .muletrace-legend {{
                position: fixed;
                bottom: 25px;
                right: 25px;
                z-index: 9999;
                background: rgba(17,24,39,0.97);
                border: 1px solid #28364B;
                border-radius: 10px;
                padding: 15px 20px;
                color: #DCE5F2;
                font-size: 12px;
                line-height: 2;
                box-shadow: 0 5px 25px rgba(0,0,0,0.4);
                pointer-events: none;
            }}

            .legend-heading {{
                font-size: 11px;
                color: #8293AD;
                letter-spacing: 1.5px;
                margin-bottom: 8px;
                font-weight: bold;
            }}

            .legend-item {{
                white-space: nowrap;
            }}

            .legend-dot {{
                display: inline-block;
                width: 9px;
                height: 9px;
                border-radius: 50%;
                margin-right: 9px;
            }}

            .legend-border {{
                display: inline-block;
                width: 9px;
                height: 9px;
                border: 2px solid #B66CFF;
                border-radius: 50%;
                margin-right: 9px;
            }}

            .muletrace-footer {{
                position: fixed;
                bottom: 20px;
                left: 25px;
                z-index: 9999;
                color: #68768C;
                font-size: 11px;
                letter-spacing: 1px;
                pointer-events: none;
            }}

        </style>

        <div class="muletrace-header">
            <h2>MULETRACE</h2>
            <p>FINANCIAL CRIME INTELLIGENCE NETWORK</p>
        </div>

        <div class="investigation-summary">

            <div class="summary-heading">
                INVESTIGATION SUMMARY
            </div>

            <div class="summary-row">
                <span>Investigated Account</span>
                <strong>{summary['investigated_account']}</strong>
            </div>

            <div class="summary-row">
                <span>Connected Accounts</span>
                <strong>{summary['connected_accounts']}</strong>
            </div>

            <div class="summary-row">
                <span>Transactions</span>
                <strong>{summary['transactions']}</strong>
            </div>

            <div class="summary-row">
                <span>Suspicious Clusters</span>
                <strong>{summary['suspicious_clusters']}</strong>
            </div>

            <div class="summary-row">
                <span>Cluster Members</span>
                <strong>{summary['cluster_members']}</strong>
            </div>

            <div class="summary-row">
                <span>Flagged by Both Models</span>
                <strong>{summary['flagged_by_both']}</strong>
            </div>

            <div class="summary-row">
                <span>Flagged by One Model</span>
                <strong>{summary['flagged_by_one']}</strong>
            </div>

            <div class="summary-row">
                <span>Total Transaction Amount</span>
                <strong>{summary['total_transaction_amount']:,.2f}</strong>
            </div>

        </div>

        <div class="muletrace-legend">

            <div class="legend-heading">
                NETWORK LEGEND
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="background:#2589FF;"></span>
                Investigated Account
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="background:#FF405D;"></span>
                Flagged by Both Models
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="background:#FF9F43;"></span>
                Flagged by One Model
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="background:#42D392;"></span>
                Not Flagged
            </div>

            <div class="legend-item">
                <span class="legend-dot" style="background:#8993A4;"></span>
                No Risk Assessment
            </div>

            <div class="legend-item">
                <span class="legend-border"></span>
                Suspicious Cluster Member
            </div>

            <div style="
                margin-top:8px;
                border-top:1px solid #28364B;
                padding-top:8px;
                color:#8293AD;
                font-size:10px;
            ">
                → Transaction direction
            </div>

        </div>

        <div class="muletrace-footer">
            MULETRACE / NETWORK INVESTIGATION / AMLSIM
        </div>

        """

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

        print("\nMULETRACE Intelligence Network generated!")

        print("Nodes:", subgraph.number_of_nodes())
        print("Edges:", subgraph.number_of_edges())

        print("\nINVESTIGATION SUMMARY")

        for key, value in summary.items():
            print(f"{key}: {value}")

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