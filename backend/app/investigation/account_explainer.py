import pandas as pd
import numpy as np
import shap
import joblib

from pathlib import Path
from xgboost import XGBClassifier


BASE_PATH = Path("datasets/processed/amlsim")
TEMPORAL_PATH = BASE_PATH / "temporal"

FEATURE_PATH = TEMPORAL_PATH / "temporal_node_features.csv"
DATA_PATH = TEMPORAL_PATH / "ml_dataset"

MODEL_PATH = Path("backend/models")
OUTPUT_PATH = TEMPORAL_PATH / "investigations"

THRESHOLDS = {
    "Random Forest": 0.65,
    "XGBoost": 0.85
}

FEATURES = [
    "init_balance",
    "in_degree",
    "unique_senders",
    "total_incoming",
    "avg_incoming",
    "max_incoming",
    "out_degree",
    "unique_receivers",
    "total_outgoing",
    "avg_outgoing",
    "max_outgoing",
    "total_transactions",
    "net_flow"
]


class AccountExplainer:

    def __init__(self):

        print("Loading MULETRACE investigation engine...")

        self.accounts = pd.read_csv(FEATURE_PATH)
        self.accounts["nodeid"] = self.accounts["nodeid"].astype(str)

        X_val = pd.read_csv(DATA_PATH / "X_val.csv")

        self.background = X_val[FEATURES].sample(
            n=min(100, len(X_val)),
            random_state=42
        )

        rf = joblib.load(
            MODEL_PATH / "temporal_random_forest_baseline.joblib"
        )

        xgb = XGBClassifier()
        xgb.load_model(
            str(MODEL_PATH / "temporal_xgboost_baseline.json")
        )

        self.models = {
            "Random Forest": rf,
            "XGBoost": xgb
        }

        self.explainers = {}

        for name, model in self.models.items():

            self.explainers[name] = shap.TreeExplainer(
                model,
                data=self.background,
                feature_perturbation="interventional",
                model_output="probability"
            )

        OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

        print("Both models loaded successfully.")

    # --------------------------------------------------
    # INDIVIDUAL ACCOUNT INVESTIGATION WITH SHAP
    # --------------------------------------------------

    def investigate(self, account_id):

        account_id = str(account_id)

        account = self.accounts[
            self.accounts["nodeid"] == account_id
        ]

        if account.empty:
            print(f"Account {account_id} not found.")
            return None

        X_account = account[FEATURES]

        print("\n" + "=" * 60)
        print("          MULETRACE ACCOUNT INVESTIGATION")
        print("=" * 60)

        print(f"\nAccount ID: {account_id}")

        model_results = {}
        explanations = {}

        for name, model in self.models.items():

            threshold = THRESHOLDS[name]

            probability = float(
                model.predict_proba(X_account)[0][1]
            )

            classification = (
                "FLAGGED"
                if probability >= threshold
                else "NOT FLAGGED"
            )

            shap_values = self.explainers[name].shap_values(
                X_account
            )

            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]

            contributions = shap_values[0]

            explanation = pd.DataFrame({
                "Feature": FEATURES,
                "Feature_Value": X_account.iloc[0].values,
                "SHAP_Contribution": contributions
            })

            explanation["Impact"] = np.where(
                explanation["SHAP_Contribution"] > 0,
                "Increases risk",
                "Decreases risk"
            )

            explanation["Absolute_Impact"] = (
                explanation["SHAP_Contribution"].abs()
            )

            explanation = explanation.sort_values(
                by="Absolute_Impact",
                ascending=False
            )

            model_results[name] = {
                "risk_probability": probability,
                "threshold": threshold,
                "classification": classification
            }

            explanations[name] = (
                explanation.head(10).to_dict(orient="records")
            )

            print(f"\n{name}")
            print("-" * 50)

            print(f"Risk Probability: {probability:.2%}")
            print(f"Decision Threshold: {threshold:.2f}")
            print(f"Classification: {classification}")

            print("\nTOP SHAP CONTRIBUTIONS")

            print(
                explanation[
                    [
                        "Feature",
                        "Feature_Value",
                        "SHAP_Contribution",
                        "Impact"
                    ]
                ].head(10).to_string(index=False)
            )

            model_file = (
                name.lower().replace(" ", "_")
                + "_explanation.csv"
            )

            explanation.to_csv(
                OUTPUT_PATH / f"account_{account_id}_{model_file}",
                index=False
            )

        # Transaction statistics

        statistics_features = [
            "in_degree",
            "out_degree",
            "unique_senders",
            "unique_receivers",
            "total_incoming",
            "total_outgoing",
            "total_transactions"
        ]

        statistics = {
            feature: float(account.iloc[0][feature])
            for feature in statistics_features
        }

        print("\nTRANSACTION STATISTICS")
        print("-" * 50)

        for feature, value in statistics.items():
            print(f"{feature}: {value}")

        # Model comparison

        results_df = pd.DataFrame([
            {
                "Model": name,
                "Risk_Probability": values["risk_probability"],
                "Threshold": values["threshold"],
                "Classification": values["classification"]
            }
            for name, values in model_results.items()
        ])

        results_df.to_csv(
            OUTPUT_PATH / f"account_{account_id}_model_comparison.csv",
            index=False
        )

        print("\nMODEL COMPARISON")
        print("-" * 50)
        print(results_df.to_string(index=False))

        print("\nInvestigation reports saved successfully.")

        return {
            "account_id": account_id,
            "models": model_results,
            "shap_explanations": explanations,
            "transaction_statistics": statistics
        }

    # --------------------------------------------------
    # BATCH RISK SCORING FOR CONNECTED ACCOUNTS
    # --------------------------------------------------

    def score_connected_accounts(self, account_ids):

        print("\n" + "=" * 70)
        print("       CONNECTED ACCOUNT RISK ASSESSMENT")
        print("=" * 70)

        # Convert IDs to strings and remove duplicates

        account_ids = list(
            dict.fromkeys(str(account_id) for account_id in account_ids)
        )

        if not account_ids:

            print("No connected accounts available.")

            return pd.DataFrame()

        # Retrieve features for connected accounts

        connected_data = self.accounts[
            self.accounts["nodeid"].isin(account_ids)
        ].copy()

        missing_ids = set(account_ids) - set(
            connected_data["nodeid"]
        )

        if missing_ids:

            print(
                "\nAccounts missing from feature dataset:",
                sorted(missing_ids)
            )

        if connected_data.empty:

            print("No matching accounts found in feature dataset.")

            return pd.DataFrame()

        X_connected = connected_data[FEATURES]

        results = pd.DataFrame({
            "account_id": connected_data["nodeid"].values
        })

        # Generate predictions using both models

        for name, model in self.models.items():

            probabilities = model.predict_proba(
                X_connected
            )[:, 1]

            threshold = THRESHOLDS[name]

            prefix = (
                "rf" if name == "Random Forest" else "xgb"
            )

            results[f"{prefix}_risk_probability"] = probabilities

            results[f"{prefix}_threshold"] = threshold

            results[f"{prefix}_classification"] = np.where(
                probabilities >= threshold,
                "FLAGGED",
                "NOT FLAGGED"
            )

        # Identify agreement between models

        results["flagged_by_both"] = (
            (results["rf_classification"] == "FLAGGED")
            &
            (results["xgb_classification"] == "FLAGGED")
        )

        results["flagged_by_either"] = (
            (results["rf_classification"] == "FLAGGED")
            |
            (results["xgb_classification"] == "FLAGGED")
        )

        # Calculate highest individual model probability

        results["highest_risk_probability"] = results[
            [
                "rf_risk_probability",
                "xgb_risk_probability"
            ]
        ].max(axis=1)

        # Rank accounts by highest predicted probability

        results = results.sort_values(
            by="highest_risk_probability",
            ascending=False
        ).reset_index(drop=True)

        results.insert(
            0,
            "risk_rank",
            range(1, len(results) + 1)
        )

        # Save results

        output_file = (
            OUTPUT_PATH / "connected_account_risk_assessment.csv"
        )

        results.to_csv(
            output_file,
            index=False
        )

        # Summary

        total = len(results)

        rf_flagged = (
            results["rf_classification"] == "FLAGGED"
        ).sum()

        xgb_flagged = (
            results["xgb_classification"] == "FLAGGED"
        ).sum()

        both_flagged = results["flagged_by_both"].sum()

        either_flagged = results["flagged_by_either"].sum()

        print("\nRISK ASSESSMENT SUMMARY")
        print("-" * 60)

        print("Total connected accounts assessed:", total)
        print("Random Forest flagged:", rf_flagged)
        print("XGBoost flagged:", xgb_flagged)
        print("Flagged by both models:", both_flagged)
        print("Flagged by either model:", either_flagged)

        print("\nTOP 10 HIGHEST-RISK CONNECTED ACCOUNTS")
        print("-" * 60)

        print(results.head(10).to_string(index=False))

        print("\nResults saved to:", output_file)

        return results


if __name__ == "__main__":

    investigator = AccountExplainer()

    account_id = input("\nEnter Account ID: ").strip()

    investigator.investigate(account_id)