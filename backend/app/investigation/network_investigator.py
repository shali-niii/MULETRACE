import pandas as pd
import json

from pathlib import Path

from backend.app.investigation.account_explainer import AccountExplainer
from backend.app.investigation.flow_tracer import FlowTracer

from backend.app.detection.pattern_detector import (
    detect_fan_in,
    detect_fan_out
)


BASE_PATH = Path("datasets/synthetic/combined/20K_fanin200cycle200")
TRANSACTION_PATH = BASE_PATH / "transactions.csv"


class NetworkInvestigator:

    def __init__(self):

        print("\nInitializing MULETRACE Network Investigator...")

        # 1. Initialize ML account explainer
        self.account_explainer = AccountExplainer()

        # 2. Initialize transaction flow tracer
        self.flow_tracer = FlowTracer()

        # 3. Load transaction dataset
        print("\nLoading transaction dataset...")

        self.transactions = pd.read_csv(TRANSACTION_PATH)

        self.transactions["sourceNodeId"] = (
            self.transactions["sourceNodeId"].astype(str)
        )

        self.transactions["targetNodeId"] = (
            self.transactions["targetNodeId"].astype(str)
        )

        print("Transactions loaded:", len(self.transactions))

        # 4. Detect fan-in patterns
        print("\nDetecting fan-in patterns...")

        self.fan_in = detect_fan_in(
            self.transactions,
            threshold=10
        )

        # 5. Detect fan-out patterns
        print("Detecting fan-out patterns...")

        self.fan_out = detect_fan_out(
            self.transactions,
            threshold=10
        )

        print("Fan-in accounts:", len(self.fan_in))
        print("Fan-out accounts:", len(self.fan_out))

        print("\nNetwork Investigator initialized successfully.")

    # --------------------------------------------------
    # ACCOUNT PATTERN ANALYSIS
    # --------------------------------------------------

    def analyse_patterns(self, account_id):

        account_id = str(account_id)

        fan_in_account = self.fan_in[
            self.fan_in["targetNodeId"] == account_id
        ]

        fan_out_account = self.fan_out[
            self.fan_out["sourceNodeId"] == account_id
        ]

        fan_in_detected = not fan_in_account.empty
        fan_out_detected = not fan_out_account.empty

        result = {
            "account_id": account_id,
            "fan_in_detected": fan_in_detected,
            "fan_out_detected": fan_out_detected,

            "fan_in_details": (
                fan_in_account.iloc[0].to_dict()
                if fan_in_detected else None
            ),

            "fan_out_details": (
                fan_out_account.iloc[0].to_dict()
                if fan_out_detected else None
            )
        }

        print("\nACCOUNT PATTERN ANALYSIS")
        print("-" * 60)

        print("Account ID:", account_id)
        print("Fan-in detected:", fan_in_detected)
        print("Fan-out detected:", fan_out_detected)

        if fan_in_detected:
            print("\nFan-in details:")
            print(fan_in_account.to_string(index=False))

        if fan_out_detected:
            print("\nFan-out details:")
            print(fan_out_account.to_string(index=False))

        return result

    # --------------------------------------------------
    # CONNECTED ACCOUNT ANALYSIS
    # --------------------------------------------------

    def analyse_connected_accounts(
        self,
        account_id,
        forward_paths,
        backward_paths
    ):

        connections = {}

        path_groups = [
            ("forward", forward_paths),
            ("backward", backward_paths)
        ]

        for direction, paths in path_groups:

            for path_result in paths:

                path_accounts = set(
                    path_result["Path"][1:]
                )

                for connected_id in path_accounts:

                    if connected_id not in connections:

                        connections[connected_id] = {
                            "account_id": connected_id,
                            "forward_paths": 0,
                            "backward_paths": 0
                        }

                    connections[connected_id][
                        f"{direction}_paths"
                    ] += 1

        connected_df = pd.DataFrame(
            list(connections.values())
        )

        if connected_df.empty:

            print("\nNo connected accounts found.")

            return connected_df

        connected_df["appears_forward"] = (
            connected_df["forward_paths"] > 0
        )

        connected_df["appears_backward"] = (
            connected_df["backward_paths"] > 0
        )

        connected_df = connected_df.sort_values(
            by=["forward_paths", "backward_paths"],
            ascending=False
        ).reset_index(drop=True)

        print("\n========== CONNECTED ACCOUNT ANALYSIS ==========")

        print("Investigated Account:", account_id)

        print(
            "Total Unique Connected Accounts:",
            len(connected_df)
        )

        print(connected_df.to_string(index=False))

        return connected_df

    # --------------------------------------------------
    # NETWORK-LEVEL RISK SUMMARY
    # --------------------------------------------------

    def generate_network_summary(
        self,
        account_id,
        account_results,
        pattern_results,
        forward_paths,
        backward_paths,
        connected_accounts,
        connected_account_risk
    ):

        print("\n[7] GENERATING NETWORK-LEVEL SUMMARY")

        original_models = account_results["models"]

        # Connected account risk statistics
        if not connected_account_risk.empty:

            total_connected = len(connected_account_risk)

            rf_flagged = int(
                (
                    connected_account_risk["rf_classification"]
                    == "FLAGGED"
                ).sum()
            )

            xgb_flagged = int(
                (
                    connected_account_risk["xgb_classification"]
                    == "FLAGGED"
                ).sum()
            )

            both_flagged = int(
                connected_account_risk["flagged_by_both"].sum()
            )

            either_flagged = int(
                connected_account_risk["flagged_by_either"].sum()
            )

            top_accounts = connected_account_risk.head(10)[
                [
                    "account_id",
                    "rf_risk_probability",
                    "xgb_risk_probability",
                    "rf_classification",
                    "xgb_classification"
                ]
            ].to_dict(orient="records")

        else:

            total_connected = 0
            rf_flagged = 0
            xgb_flagged = 0
            both_flagged = 0
            either_flagged = 0
            top_accounts = []

        # Build network summary
        summary = {

            "investigated_account": account_id,

            "original_account_assessment": {
                model: {
                    "risk_probability": values["risk_probability"],
                    "threshold": values["threshold"],
                    "classification": values["classification"]
                }
                for model, values in original_models.items()
            },

            "transaction_patterns": {
                "fan_in_detected": pattern_results["fan_in_detected"],
                "fan_out_detected": pattern_results["fan_out_detected"]
            },

            "transaction_flow": {
                "forward_paths": len(forward_paths),
                "backward_paths": len(backward_paths)
            },

            "connected_account_statistics": {
                "total_connected_accounts": total_connected,
                "random_forest_flagged": rf_flagged,
                "xgboost_flagged": xgb_flagged,
                "flagged_by_both": both_flagged,
                "flagged_by_either": either_flagged
            },

            "highest_risk_connected_accounts": top_accounts,

            "interpretation": (
                "Model predictions and structural transaction patterns "
                "are investigation indicators, not proof of money-mule activity."
            )
        }

        # Save JSON report
        output_path = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        output_path.mkdir(
            parents=True,
            exist_ok=True
        )

        report_file = (
            output_path / f"network_summary_{account_id}.json"
        )

        with open(report_file, "w") as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        print("\nNETWORK SUMMARY")
        print("-" * 60)

        print(
            json.dumps(
                summary,
                indent=4
            )
        )

        print("\nNetwork summary saved to:", report_file)

        return summary

    # --------------------------------------------------
    # COMPLETE ACCOUNT INVESTIGATION
    # --------------------------------------------------

    def investigate(self, account_id, max_hops=3):

        account_id = str(account_id)

        print("\n" + "=" * 80)
        print("          MULETRACE NETWORK INVESTIGATION")
        print("=" * 80)

        print("Investigating account:", account_id)

        # 1. ML risk assessment and SHAP
        print("\n[1] ACCOUNT RISK ASSESSMENT")

        account_results = self.account_explainer.investigate(
            account_id
        )

        if account_results is None:

            print("Account investigation could not be completed.")

            return None

        # 2. Fan-in and fan-out analysis
        print("\n[2] TRANSACTION PATTERN ANALYSIS")

        pattern_results = self.analyse_patterns(
            account_id
        )

        # 3. Forward transaction tracing
        print("\n[3] FORWARD TRANSACTION FLOW")

        forward_paths, forward_truncated = (
            self.flow_tracer.trace_forward(
                account_id,
                max_hops=max_hops
            )
        )

        self.flow_tracer.display_results(
            forward_paths,
            "forward",
            forward_truncated
        )

        # 4. Backward transaction tracing
        print("\n[4] BACKWARD TRANSACTION FLOW")

        backward_paths, backward_truncated = (
            self.flow_tracer.trace_backward(
                account_id,
                max_hops=max_hops
            )
        )

        self.flow_tracer.display_results(
            backward_paths,
            "backward",
            backward_truncated
        )

        # 5. Connected account extraction
        print("\n[5] CONNECTED ACCOUNT ANALYSIS")

        connected_accounts = self.analyse_connected_accounts(
            account_id,
            forward_paths,
            backward_paths
        )

        # 6. Connected account ML risk assessment
        print("\n[6] CONNECTED ACCOUNT RISK ASSESSMENT")

        connected_account_risk = (
            self.account_explainer.score_connected_accounts(
                connected_accounts["account_id"].tolist()
            )
            if not connected_accounts.empty
            else pd.DataFrame()
        )

        # 7. Generate network-level risk summary
        network_summary = self.generate_network_summary(
            account_id=account_id,
            account_results=account_results,
            pattern_results=pattern_results,
            forward_paths=forward_paths,
            backward_paths=backward_paths,
            connected_accounts=connected_accounts,
            connected_account_risk=connected_account_risk
        )

        # 8. Consolidated investigation report
        investigation_report = {

            "account_id": account_id,

            "account_assessment": account_results,

            "pattern_analysis": pattern_results,

            "connected_accounts": connected_accounts,

            "connected_account_risk": connected_account_risk,

            "network_summary": network_summary,

            "forward_flow": {
                "paths": forward_paths,
                "truncated": forward_truncated
            },

            "backward_flow": {
                "paths": backward_paths,
                "truncated": backward_truncated
            }
        }

        print("\n" + "=" * 80)
        print("INVESTIGATION COMPLETED")
        print("=" * 80)

        return investigation_report


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    investigator = NetworkInvestigator()

    account_id = input("\nEnter Account ID: ").strip()

    investigator.investigate(
        account_id,
        max_hops=3
    )