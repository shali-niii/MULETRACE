import json
import pandas as pd

from pathlib import Path


class ClusterRiskProfiler:

    def __init__(self, cluster_id="CLUSTER_1"):

        self.cluster_id = cluster_id

        self.base_dir = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        print("\nInitializing Cluster Risk Profiler...")

        # --------------------------------------------------
        # INPUT FILES
        # --------------------------------------------------

        self.cluster_membership_file = (
            self.base_dir / "suspicious_cluster_membership.csv"
        )

        self.model_risk_file = (
            self.base_dir / "connected_account_risk_assessment.csv"
        )

        self.cluster_analysis_file = (
            self.base_dir / f"cluster_analysis_{cluster_id}.json"
        )

        self.behavior_similarity_file = (
            self.base_dir / f"behavior_similarity_{cluster_id}.csv"
        )

        # --------------------------------------------------
        # LOAD CLUSTER MEMBERSHIP
        # --------------------------------------------------

        self.cluster_membership = pd.read_csv(
            self.cluster_membership_file,
            dtype={"account_id": str}
        )

        # --------------------------------------------------
        # LOAD MODEL RISK PREDICTIONS
        # --------------------------------------------------

        self.model_risk = pd.read_csv(
            self.model_risk_file,
            dtype={"account_id": str}
        )

        # --------------------------------------------------
        # LOAD TRANSACTION ANALYSIS
        # --------------------------------------------------

        with open(
            self.cluster_analysis_file,
            "r"
        ) as file:

            self.cluster_analysis = json.load(file)

        # --------------------------------------------------
        # LOAD BEHAVIOURAL SIMILARITY
        # --------------------------------------------------

        self.behavior_similarity = pd.read_csv(
            self.behavior_similarity_file,
            index_col=0
        )

        print("Cluster membership loaded.")
        print("Model risk predictions loaded.")
        print("Transaction analysis loaded.")
        print("Behavioural similarity loaded.")

        print("\nCluster:", self.cluster_id)

        cluster_accounts = self.cluster_membership[
            self.cluster_membership["cluster_id"]
            == self.cluster_id
        ]

        print(
            "Number of cluster members:",
            len(cluster_accounts)
        )

    # --------------------------------------------------
    # MODEL RISK ASSESSMENT
    # --------------------------------------------------

    def analyse_model_risk(self):

        print("\nANALYSING MODEL RISK...")

        # Get cluster account IDs
        account_ids = self.cluster_membership[
            self.cluster_membership["cluster_id"]
            == self.cluster_id
        ]["account_id"].tolist()

        # Filter model predictions
        cluster_risk = self.model_risk[
            self.model_risk["account_id"].isin(account_ids)
        ].copy()

        if cluster_risk.empty:

            raise ValueError(
                f"No model predictions found for {self.cluster_id}"
            )

        # Sort accounts by highest predicted risk
        cluster_risk = cluster_risk.sort_values(
            by="highest_risk_probability",
            ascending=False
        )

        # Calculate model agreement
        total_accounts = len(cluster_risk)

        flagged_by_both = int(
            cluster_risk["flagged_by_both"].sum()
        )

        flagged_by_either = int(
            cluster_risk["flagged_by_either"].sum()
        )

        model_agreement = (
            flagged_by_both / total_accounts * 100
            if total_accounts > 0
            else 0
        )

        # Prepare results
        results = {

            "total_accounts": total_accounts,

            "flagged_by_both_models": flagged_by_both,

            "flagged_by_either_model": flagged_by_either,

            "model_agreement_percentage": model_agreement,

            "highest_risk_account": str(
                cluster_risk.iloc[0]["account_id"]
            ),

            "accounts": cluster_risk[
                [
                    "account_id",
                    "rf_risk_probability",
                    "rf_threshold",
                    "rf_classification",
                    "xgb_risk_probability",
                    "xgb_threshold",
                    "xgb_classification"
                ]
            ].to_dict(orient="records")

        }

        # Display results
        print("\nMODEL RISK SUMMARY")

        print("-" * 45)

        print(
            f"Total accounts: {total_accounts}"
        )

        print(
            f"Flagged by both models: {flagged_by_both}"
        )

        print(
            f"Flagged by either model: {flagged_by_either}"
        )

        print(
            f"Model agreement: {model_agreement:.2f}%"
        )

        print(
            f"Highest risk account: {results['highest_risk_account']}"
        )

        print("\nINDIVIDUAL ACCOUNT RISK")

        print(
            cluster_risk[
                [
                    "account_id",
                    "rf_risk_probability",
                    "xgb_risk_probability"
                ]
            ].to_string(index=False)
        )

        return results


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    profiler = ClusterRiskProfiler()

    model_risk = profiler.analyse_model_risk()