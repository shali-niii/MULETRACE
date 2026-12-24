import pandas as pd
import numpy as np
import shap
import joblib

from pathlib import Path
from xgboost import XGBClassifier


# Project paths
BASE_PATH = Path("datasets/processed/amlsim")
TEMPORAL_PATH = BASE_PATH / "temporal"

FEATURE_PATH = TEMPORAL_PATH / "temporal_node_features.csv"
DATA_PATH = TEMPORAL_PATH / "ml_dataset"

MODEL_PATH = Path("backend/models")

OUTPUT_PATH = TEMPORAL_PATH / "investigations"

# Validation-selected thresholds
THRESHOLDS = {
    "Random Forest": 0.65,
    "XGBoost": 0.85
}

# Features used during training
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

        # Load account features
        self.accounts = pd.read_csv(FEATURE_PATH)

        # Load validation background data
        X_val = pd.read_csv(DATA_PATH / "X_val.csv")

        self.background = X_val.sample(
            n=min(100, len(X_val)),
            random_state=42
        )

        # Load Random Forest
        rf = joblib.load(
            MODEL_PATH / "temporal_random_forest_baseline.joblib"
        )

        # Load XGBoost
        xgb = XGBClassifier()
        xgb.load_model(
            str(MODEL_PATH / "temporal_xgboost_baseline.json")
        )

        self.models = {
            "Random Forest": rf,
            "XGBoost": xgb
        }

        # Initialize SHAP explainers
        self.explainers = {}

        for name, model in self.models.items():

            self.explainers[name] = shap.TreeExplainer(
                model,
                data=self.background,
                feature_perturbation="interventional",
                model_output="probability"
            )

        print("Both models loaded successfully.")

    def investigate(self, account_id):

        # Find account
        account = self.accounts[
            self.accounts["nodeid"] == account_id
        ]

        if account.empty:
            print(f"Account {account_id} not found.")
            return

        X_account = account[FEATURES]

        print("\n" + "=" * 60)
        print("          MULETRACE ACCOUNT INVESTIGATION")
        print("=" * 60)

        print(f"\nAccount ID: {account_id}")

        results = []

        for name, model in self.models.items():

            threshold = THRESHOLDS[name]

            # Predict probability
            probability = model.predict_proba(
                X_account
            )[0][1]

            classification = (
                "FLAGGED"
                if probability >= threshold
                else "NOT FLAGGED"
            )

            # SHAP explanation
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

            # Store results
            results.append({
                "Model": name,
                "Risk_Probability": probability,
                "Threshold": threshold,
                "Classification": classification
            })

            # Display model results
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

            # Save explanation
            OUTPUT_PATH.mkdir(
                parents=True,
                exist_ok=True
            )

            model_file = (
                name.lower().replace(" ", "_")
                + "_explanation.csv"
            )

            explanation.to_csv(
                OUTPUT_PATH /
                f"account_{account_id}_{model_file}",
                index=False
            )

        # Display transaction statistics
        print("\nTRANSACTION STATISTICS")
        print("-" * 50)

        statistics = [
            "in_degree",
            "out_degree",
            "unique_senders",
            "unique_receivers",
            "total_incoming",
            "total_outgoing",
            "total_transactions"
        ]

        for feature in statistics:
            print(
                f"{feature}: "
                f"{account.iloc[0][feature]}"
            )

        # Save model comparison
        results_df = pd.DataFrame(results)

        results_df.to_csv(
            OUTPUT_PATH /
            f"account_{account_id}_model_comparison.csv",
            index=False
        )

        print("\nMODEL COMPARISON")
        print("-" * 50)
        print(results_df.to_string(index=False))

        print("\nInvestigation reports saved successfully.")


if __name__ == "__main__":

    investigator = AccountExplainer()

    account_id = int(input("\nEnter Account ID: "))

    investigator.investigate(account_id)