import json
import ast
from pathlib import Path

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


class InvestigationReportGenerator:

    def __init__(self, account_id):

        self.account_id = str(account_id)

        self.base_dir = Path(
            "datasets/processed/amlsim/temporal/investigations"
        )

        self.output_dir = Path(
            "datasets/reports"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.output_file = (
            self.output_dir
            / f"investigation_report_{self.account_id}.pdf"
        )

        print("\nInitializing Investigation Report Generator...")

    # --------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------

    def load_json(self, filename):

        path = self.base_dir / filename

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def load_csv(self, filename):

        path = self.base_dir / filename

        return pd.read_csv(path)

    def load_investigation_data(self):

        print("Loading investigation data...")

        self.network_data = self.load_json(
            f"network_summary_{self.account_id}.json"
        )

        self.cluster_data = self.load_json(
            "cluster_analysis_CLUSTER_1.json"
        )

        self.cluster_summary = self.load_json(
            "suspicious_cluster_summary.json"
        )

        self.model_comparison = self.load_csv(
            f"account_{self.account_id}_model_comparison.csv"
        )

        self.rf_explanation = self.load_csv(
            f"account_{self.account_id}_random_forest_explanation.csv"
        )

        self.xgb_explanation = self.load_csv(
            f"account_{self.account_id}_xgboost_explanation.csv"
        )

        self.cluster_accounts = self.load_csv(
            "cluster_account_analysis_CLUSTER_1.csv"
        )

        print("All investigation data loaded successfully.")

    # --------------------------------------------------
    # PDF STYLES
    # --------------------------------------------------

    def create_styles(self):

        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=23,
            leading=29,
            textColor=colors.HexColor("#17365D"),
            alignment=TA_CENTER,
            spaceAfter=12
        ))

        styles.add(ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=15,
            spaceAfter=9
        ))

        styles.add(ParagraphStyle(
            name="BodyCustom",
            parent=styles["BodyText"],
            fontSize=9,
            leading=14,
            spaceAfter=7
        ))

        styles.add(ParagraphStyle(
            name="SmallCustom",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11
        ))

        styles.add(ParagraphStyle(
            name="Disclaimer",
            parent=styles["BodyText"],
            fontSize=8,
            leading=12,
            textColor=colors.HexColor("#8B4513"),
            backColor=colors.HexColor("#FFF4E5"),
            borderPadding=8,
            spaceBefore=8,
            spaceAfter=8
        ))

        self.styles = styles

    # --------------------------------------------------
    # TABLE GENERATOR
    # --------------------------------------------------

    def create_table(self, data, widths=None):

        table = Table(
            data,
            colWidths=widths,
            repeatRows=1
        )

        table.setStyle(TableStyle([

            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#17365D")),

            ("TEXTCOLOR", (0, 0), (-1, 0),
             colors.white),

            ("FONTNAME", (0, 0), (-1, 0),
             "Helvetica-Bold"),

            ("FONTNAME", (0, 1), (-1, -1),
             "Helvetica"),

            ("FONTSIZE", (0, 0), (-1, -1), 8),

            ("GRID", (0, 0), (-1, -1),
             0.4, colors.HexColor("#D6DEE8")),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [
                 colors.white,
                 colors.HexColor("#F1F5F9")
             ]),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

            ("LEFTPADDING", (0, 0), (-1, -1), 7),

            ("RIGHTPADDING", (0, 0), (-1, -1), 7),

            ("TOPPADDING", (0, 0), (-1, -1), 7),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)

        ]))

        return table

    # --------------------------------------------------
    # INVESTIGATION OVERVIEW
    # --------------------------------------------------

    def add_overview(self, story):

        story.append(Paragraph(
            "1. Investigation Overview",
            self.styles["SectionHeading"]
        ))

        stats = self.network_data["connected_account_statistics"]

        data = [
            ["Parameter", "Value"],

            ["Investigated Account", self.account_id],

            ["Connected Accounts",
             stats["total_connected_accounts"]],

            ["Forward Transaction Paths",
             self.network_data["transaction_flow"]["forward_paths"]],

            ["Backward Transaction Paths",
             self.network_data["transaction_flow"]["backward_paths"]],

            ["Fan-in Detected",
             str(self.network_data["transaction_patterns"]["fan_in_detected"])],

            ["Fan-out Detected",
             str(self.network_data["transaction_patterns"]["fan_out_detected"])]

        ]

        story.append(self.create_table(
            data,
            widths=[85 * mm, 75 * mm]
        ))

        story.append(Spacer(1, 8))

        story.append(Paragraph(
            "This report consolidates account-level model predictions, "
            "transaction-flow observations and connected-account "
            "investigation results.",
            self.styles["BodyCustom"]
        ))

    # --------------------------------------------------
    # MODEL RISK ASSESSMENT
    # --------------------------------------------------

    def add_model_assessment(self, story):

        story.append(Paragraph(
            "2. Model Risk Assessment",
            self.styles["SectionHeading"]
        ))

        data = [[
            "Model",
            "Risk Probability",
            "Threshold",
            "Classification"
        ]]

        for _, row in self.model_comparison.iterrows():

            data.append([

                row["Model"],

                f"{row['Risk_Probability']:.2%}",

                f"{row['Threshold']:.2f}",

                row["Classification"]

            ])

        story.append(self.create_table(
            data,
            widths=[42 * mm, 38 * mm, 30 * mm, 45 * mm]
        ))

        story.append(Spacer(1, 8))

        story.append(Paragraph(
            "Both models classified the investigated account as NOT FLAGGED. "
            "The probabilities represent model outputs on the synthetic "
            "AMLSim dataset and should not be interpreted as real-world "
            "money-mule probabilities.",
            self.styles["BodyCustom"]
        ))

    # --------------------------------------------------
    # SHAP EXPLANATION
    # --------------------------------------------------

    def add_shap_explanation(self, story, dataframe, model_name):

        story.append(Paragraph(
            f"{model_name} Feature Contributions",
            self.styles["Heading3"]
        ))

        data = [[
            "Feature",
            "Feature Value",
            "SHAP Contribution",
            "Impact"
        ]]

        for _, row in dataframe.head(10).iterrows():

            data.append([

                str(row["Feature"]),

                f"{row['Feature_Value']:.2f}",

                f"{row['SHAP_Contribution']:.4f}",

                str(row["Impact"])

            ])

        story.append(self.create_table(
            data,
            widths=[42 * mm, 32 * mm, 38 * mm, 43 * mm]
        ))

        story.append(Spacer(1, 8))

    def add_explainability(self, story):

        story.append(Paragraph(
            "3. Model Explainability (SHAP)",
            self.styles["SectionHeading"]
        ))

        story.append(Paragraph(
            "SHAP contributions indicate how individual features influenced "
            "the model output for the investigated account. Positive "
            "contributions increase the prediction, while negative "
            "contributions decrease it.",
            self.styles["BodyCustom"]
        ))

        self.add_shap_explanation(
            story,
            self.rf_explanation,
            "Random Forest"
        )

        self.add_shap_explanation(
            story,
            self.xgb_explanation,
            "XGBoost"
        )

        story.append(Paragraph(
            "SHAP contributions explain model behaviour; they do not "
            "establish that an account participated in financial crime.",
            self.styles["SmallCustom"]
        ))

    # --------------------------------------------------
    # CONNECTED ACCOUNT ANALYSIS
    # --------------------------------------------------

    def add_connected_account_analysis(self, story):

        story.append(Paragraph(
            "4. Connected Account Analysis",
            self.styles["SectionHeading"]
        ))

        stats = self.network_data["connected_account_statistics"]

        data = [
            ["Metric", "Count"],

            ["Total Connected Accounts",
             stats["total_connected_accounts"]],

            ["Random Forest Flagged",
             stats["random_forest_flagged"]],

            ["XGBoost Flagged",
             stats["xgboost_flagged"]],

            ["Flagged by Both Models",
             stats["flagged_by_both"]],

            ["Flagged by Either Model",
             stats["flagged_by_either"]]

        ]

        story.append(self.create_table(
            data,
            widths=[90 * mm, 65 * mm]
        ))

        story.append(Spacer(1, 12))

        story.append(Paragraph(
            "Highest-Risk Connected Accounts",
            self.styles["Heading3"]
        ))

        data = [[
            "Account",
            "Random Forest",
            "XGBoost"
        ]]

        for account in self.network_data[
            "highest_risk_connected_accounts"
        ]:

            data.append([

                account["account_id"],

                f"{account['rf_risk_probability']:.2%}",

                f"{account['xgb_risk_probability']:.2%}"

            ])

        story.append(self.create_table(
            data,
            widths=[45 * mm, 55 * mm, 55 * mm]
        ))

    # --------------------------------------------------
    # CLUSTER ANALYSIS
    # --------------------------------------------------

    def add_cluster_analysis(self, story):

        story.append(Paragraph(
            "5. Suspicious Cluster Analysis",
            self.styles["SectionHeading"]
        ))

        structure = self.cluster_data["cluster_structure"]

        data = [
            ["Metric", "Value"],

            ["Cluster ID",
             self.cluster_data["cluster_id"]],

            ["Cluster Accounts",
             structure["cluster_account_count"]],

            ["Internal Transactions",
             structure["internal_transaction_count"]],

            ["External Transactions",
             structure["external_transaction_count"]],

            ["Directed Cycles",
             structure["directed_cycle_count"]]

        ]

        story.append(self.create_table(
            data,
            widths=[85 * mm, 70 * mm]
        ))

        story.append(Spacer(1, 12))

        story.append(Paragraph(
            "Cluster Member Behaviour",
            self.styles["Heading3"]
        ))

        data = [[
            "Account",
            "Incoming",
            "Outgoing",
            "Unique Senders",
            "Unique Receivers",
            "Role"
        ]]

        for _, row in self.cluster_accounts.iterrows():

            data.append([

                str(row["account_id"]),

                str(row["incoming_transactions"]),

                str(row["outgoing_transactions"]),

                str(row["unique_senders"]),

                str(row["unique_receivers"]),

                str(row["account_role"])

            ])

        story.append(self.create_table(
            data,
            widths=[
                25 * mm,
                24 * mm,
                24 * mm,
                29 * mm,
                31 * mm,
                25 * mm
            ]
        ))

        story.append(Spacer(1, 10))

        story.append(Paragraph(
            "Repeated outgoing transaction amounts",
            self.styles["Heading3"]
        ))

        for _, row in self.cluster_accounts.iterrows():

            repeated = row["repeated_outgoing_amounts"]

            if isinstance(repeated, str):
                repeated = ast.literal_eval(repeated)

            description = ", ".join(
                f"{amount}: {count} transactions"
                for amount, count in repeated.items()
            )

            story.append(Paragraph(
                f"Account {row['account_id']}: {description}",
                self.styles["BodyCustom"]
            ))

        story.append(Paragraph(
            "The cluster consists of three jointly flagged accounts "
            "connected through two observed internal transactions. "
            "The account roles are heuristic descriptions, not "
            "confirmed criminal roles.",
            self.styles["BodyCustom"]
        ))

    # --------------------------------------------------
    # INVESTIGATION FINDINGS
    # --------------------------------------------------

    def add_findings(self, story):

        story.append(Paragraph(
            "6. Investigation Findings",
            self.styles["SectionHeading"]
        ))

        findings = [

            "The investigated account 1052 was not flagged by either "
            "Random Forest or XGBoost.",

            "The account had 47 connected accounts in the investigated "
            "transaction network.",

            "Six connected accounts were flagged by both models.",

            "One connected suspicious cluster was identified, containing "
            "accounts 9982, 19992 and 19999.",

            "The cluster contained two internal transactions and "
            "705 external transactions.",

            "All three cluster accounts were assigned the heuristic "
            "INTERMEDIATE role.",

            "No directed cycles were identified within the cluster's "
            "internal transaction structure."

        ]

        for finding in findings:

            story.append(Paragraph(
                f"&bull; {finding}",
                self.styles["BodyCustom"]
            ))

    # --------------------------------------------------
    # LIMITATIONS AND DISCLAIMER
    # --------------------------------------------------

    def add_limitations(self, story):

        story.append(Paragraph(
            "7. Limitations and Interpretation",
            self.styles["SectionHeading"]
        ))

        limitations = [

            "The analysis uses synthetic AMLSim transaction data.",

            "Model predictions and structural patterns are indicators "
            "for further investigation, not proof of money-mule activity.",

            "Connected-account relationships do not establish coordinated "
            "intent or criminal involvement.",

            "Cluster connectivity is based on observed transaction links "
            "between accounts flagged by both models.",

            "Repeated transaction amounts may reflect synthetic dataset "
            "generation patterns.",

            "Transaction amounts are observed values and do not establish "
            "the provenance or conservation of funds."

        ]

        for limitation in limitations:

            story.append(Paragraph(
                f"&bull; {limitation}",
                self.styles["BodyCustom"]
            ))

        story.append(Spacer(1, 12))

        story.append(Paragraph(
            "<b>IMPORTANT:</b> This report is an analytical investigation "
            "summary generated from synthetic data. It does not constitute "
            "a determination of financial crime or confirmed money-mule "
            "activity.",
            self.styles["Disclaimer"]
        ))

    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    def add_footer(self, canvas, document):

        canvas.saveState()

        canvas.setFont("Helvetica", 8)

        canvas.setFillColor(
            colors.HexColor("#718096")
        )

        canvas.drawString(
            20 * mm,
            12 * mm,
            "MULETRACE | Financial Crime Intelligence"
        )

        canvas.drawRightString(
            190 * mm,
            12 * mm,
            f"Page {document.page}"
        )

        canvas.restoreState()

    # --------------------------------------------------
    # GENERATE REPORT
    # --------------------------------------------------

    def generate_report(self):

        self.load_investigation_data()

        self.create_styles()

        document = SimpleDocTemplate(

            str(self.output_file),

            pagesize=A4,

            rightMargin=18 * mm,

            leftMargin=18 * mm,

            topMargin=18 * mm,

            bottomMargin=22 * mm

        )

        story = []

        # Cover heading

        story.append(Spacer(1, 25 * mm))

        story.append(Paragraph(
            "MULETRACE",
            self.styles["ReportTitle"]
        ))

        story.append(Paragraph(
            "FINANCIAL CRIME INVESTIGATION REPORT",
            self.styles["Heading2"]
        ))

        story.append(Spacer(1, 15 * mm))

        story.append(Paragraph(
            f"<b>Investigated Account:</b> {self.account_id}",
            self.styles["BodyCustom"]
        ))

        story.append(Paragraph(
            "<b>Dataset:</b> IBM AMLSim Synthetic Transaction Dataset",
            self.styles["BodyCustom"]
        ))

        story.append(Paragraph(
            "<b>Report Type:</b> Account and Network Investigation",
            self.styles["BodyCustom"]
        ))

        story.append(PageBreak())

        # Report sections

        self.add_overview(story)

        self.add_model_assessment(story)

        self.add_explainability(story)

        self.add_connected_account_analysis(story)

        self.add_cluster_analysis(story)

        self.add_findings(story)

        self.add_limitations(story)

        document.build(
            story,
            onFirstPage=self.add_footer,
            onLaterPages=self.add_footer
        )

        print("\nInvestigation report generated successfully!")

        print("Saved to:", self.output_file)

        return self.output_file


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    account_id = input(
        "Enter account ID for investigation report: "
    ).strip()

    generator = InvestigationReportGenerator(
        account_id
    )

    generator.generate_report()