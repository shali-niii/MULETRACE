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

        self.root_dir = Path(__file__).resolve().parents[3]

        self.base_dir = (
            self.root_dir
            / "datasets/processed/amlsim/temporal/investigations"
        )

        self.output_dir = self.root_dir / "datasets/reports"

        self.output_dir.mkdir(parents=True, exist_ok=True)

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

        if not path.exists():
            return None

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def load_csv(self, filename):

        path = self.base_dir / filename

        if not path.exists():
            return pd.DataFrame()

        return pd.read_csv(path)

    def load_investigation_data(self):

        print("Loading investigation data...")

        self.network_data = self.load_json(
            f"network_summary_{self.account_id}.json"
        )

        if self.network_data is None:
            raise FileNotFoundError(
                f"Network summary for account {self.account_id} not found."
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

        self.connected_risk = self.load_csv(
            "connected_account_risk_assessment.csv"
        )

        self.cluster_summary = self.load_json(
            "suspicious_cluster_summary.json"
        )

        self.cluster_analyses = []

        if self.cluster_summary:

            for cluster in self.cluster_summary.get("clusters", []):

                cluster_id = cluster["cluster_id"]

                cluster_json = self.load_json(
                    f"cluster_analysis_{cluster_id}.json"
                )

                cluster_csv = self.load_csv(
                    f"cluster_account_analysis_{cluster_id}.csv"
                )

                if cluster_json:

                    self.cluster_analyses.append({
                        "summary": cluster,
                        "analysis": cluster_json,
                        "accounts": cluster_csv
                    })

        print("Investigation data loaded successfully.")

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

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),

            ("FONTSIZE", (0, 0), (-1, -1), 8),

            ("GRID", (0, 0), (-1, -1),
             0.4, colors.HexColor("#D6DEE8")),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F5F9")]),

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

        flow = self.network_data["transaction_flow"]

        patterns = self.network_data["transaction_patterns"]

        data = [
            ["Parameter", "Value"],

            ["Investigated Account", self.account_id],

            ["Connected Accounts",
             stats.get("total_connected_accounts", 0)],

            ["Forward Transaction Paths",
             flow.get("forward_paths", 0)],

            ["Backward Transaction Paths",
             flow.get("backward_paths", 0)],

            ["Fan-in Detected",
             str(patterns.get("fan_in_detected", False))],

            ["Fan-out Detected",
             str(patterns.get("fan_out_detected", False))]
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

        if not self.model_comparison.empty:

            for _, row in self.model_comparison.iterrows():

                data.append([
                    str(row["Model"]),
                    f"{float(row['Risk_Probability']):.2%}",
                    f"{float(row['Threshold']):.2f}",
                    str(row["Classification"])
                ])

        else:

            data.append(["No model results", "-", "-", "-"])

        story.append(self.create_table(
            data,
            widths=[42 * mm, 38 * mm, 30 * mm, 45 * mm]
        ))

        story.append(Spacer(1, 8))

        story.append(Paragraph(
            "Model probabilities represent predictions on the synthetic "
            "AMLSim dataset. They should not be interpreted as "
            "real-world money-mule probabilities.",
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

        if dataframe.empty:

            data.append(["No explanation available", "-", "-", "-"])

        else:

            for _, row in dataframe.head(10).iterrows():

                data.append([
                    str(row["Feature"]),
                    f"{float(row['Feature_Value']):.2f}",
                    f"{float(row['SHAP_Contribution']):.4f}",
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
            "SHAP contributions indicate how individual features "
            "influenced the model output for the investigated account. "
            "Positive contributions increase the prediction, while "
            "negative contributions decrease it.",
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
             stats.get("total_connected_accounts", 0)],

            ["Random Forest Flagged",
             stats.get("random_forest_flagged", 0)],

            ["XGBoost Flagged",
             stats.get("xgboost_flagged", 0)],

            ["Flagged by Both Models",
             stats.get("flagged_by_both", 0)],

            ["Flagged by Either Model",
             stats.get("flagged_by_either", 0)]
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

        if not self.connected_risk.empty:

            for _, account in self.connected_risk.head(10).iterrows():

                data.append([
                    str(account["account_id"]),
                    f"{float(account['rf_risk_probability']):.2%}",
                    f"{float(account['xgb_risk_probability']):.2%}"
                ])

        else:

            data.append(["No connected accounts assessed", "-", "-"])

        story.append(self.create_table(
            data,
            widths=[45 * mm, 55 * mm, 55 * mm]
        ))

    # --------------------------------------------------
    # DYNAMIC CLUSTER ANALYSIS
    # --------------------------------------------------

    def add_cluster_analysis(self, story):

        story.append(Paragraph(
            "5. Suspicious Cluster Analysis",
            self.styles["SectionHeading"]
        ))

        if not self.cluster_summary:

            story.append(Paragraph(
                "Cluster analysis results were not available "
                "for this investigation.",
                self.styles["BodyCustom"]
            ))

            return

        clusters = self.cluster_summary.get("clusters", [])

        summary_data = [
            ["Metric", "Value"],

            ["Accounts Flagged by Both Models",
             self.cluster_summary.get(
                 "total_accounts_flagged_by_both_models", 0
             )],

            ["Connected Clusters", len(clusters)],

            ["Accounts in Clusters",
             self.cluster_summary.get("accounts_in_clusters", 0)],

            ["Isolated Suspicious Accounts",
             len(self.cluster_summary.get(
                 "isolated_suspicious_accounts", []
             ))]
        ]

        story.append(self.create_table(
            summary_data,
            widths=[90 * mm, 65 * mm]
        ))

        if not clusters:

            story.append(Spacer(1, 10))

            story.append(Paragraph(
                "No connected suspicious clusters were identified "
                "among the assessed connected accounts.",
                self.styles["BodyCustom"]
            ))

            return

        for item in self.cluster_analyses:

            analysis = item["analysis"]

            cluster = item["summary"]

            accounts = item["accounts"]

            story.append(Spacer(1, 12))

            story.append(Paragraph(
                str(cluster["cluster_id"]),
                self.styles["Heading3"]
            ))

            structure = analysis.get("cluster_structure", {})

            structure_data = [
                ["Metric", "Value"],

                ["Cluster Accounts",
                 structure.get("cluster_account_count", 0)],

                ["Internal Transactions",
                 structure.get("internal_transaction_count", 0)],

                ["External Transactions",
                 structure.get("external_transaction_count", 0)],

                ["Internal Transaction Amount",
                 structure.get("internal_transaction_amount", 0)],

                ["External Transaction Amount",
                 structure.get("external_transaction_amount", 0)],

                ["Directed Cycles",
                 f"{structure.get('directed_cycle_count', 0)}"
                 + ("+" if structure.get("directed_cycles_truncated") else "")]
            ]

            story.append(self.create_table(
                structure_data,
                widths=[85 * mm, 70 * mm]
            ))

            story.append(Spacer(1, 10))

            story.append(Paragraph(
                "Cluster Member Behaviour",
                self.styles["Heading3"]
            ))

            member_data = [[
                "Account",
                "Incoming",
                "Outgoing",
                "Unique Senders",
                "Unique Receivers",
                "Role"
            ]]

            if not accounts.empty:

                for _, row in accounts.iterrows():

                    member_data.append([
                        str(row.get("account_id", "")),
                        str(row.get("incoming_transactions", 0)),
                        str(row.get("outgoing_transactions", 0)),
                        str(row.get("unique_senders", 0)),
                        str(row.get("unique_receivers", 0)),
                        str(row.get("account_role", "UNKNOWN"))
                    ])

            story.append(self.create_table(
                member_data,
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
                "Repeated Outgoing Transaction Amounts",
                self.styles["Heading3"]
            ))

            if not accounts.empty:

                for _, row in accounts.iterrows():

                    repeated = row.get(
                        "repeated_outgoing_amounts", {}
                    )

                    if isinstance(repeated, str):

                        try:
                            repeated = ast.literal_eval(repeated)
                        except (ValueError, SyntaxError):
                            repeated = {}

                    if isinstance(repeated, dict) and repeated:

                        description = ", ".join(
                            f"{amount}: {count} transactions"
                            for amount, count in repeated.items()
                        )

                        story.append(Paragraph(
                            f"Account {row['account_id']}: "
                            f"{description}",
                            self.styles["BodyCustom"]
                        ))

            story.append(Paragraph(
                analysis.get("interpretation", ""),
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

        stats = self.network_data["connected_account_statistics"]

        patterns = self.network_data["transaction_patterns"]

        flow = self.network_data["transaction_flow"]

        findings = [

            f"The investigated account was {self.account_id}.",

            f"The account had "
            f"{stats.get('total_connected_accounts', 0)} connected accounts.",

            f"Forward transaction paths identified: "
            f"{flow.get('forward_paths', 0)}.",

            f"Backward transaction paths identified: "
            f"{flow.get('backward_paths', 0)}.",

            f"Fan-in detection: "
            f"{patterns.get('fan_in_detected', False)}.",

            f"Fan-out detection: "
            f"{patterns.get('fan_out_detected', False)}.",

            f"Connected suspicious clusters identified: "
            f"{len(self.cluster_summary.get('clusters', [])) if self.cluster_summary else 0}."

        ]

        for finding in findings:

            story.append(Paragraph(
                f"&bull; {finding}",
                self.styles["BodyCustom"]
            ))

        if self.cluster_summary:

            isolated = self.cluster_summary.get(
                "isolated_suspicious_accounts", []
            )

            if isolated:

                story.append(Paragraph(
                    "&bull; Isolated suspicious accounts: "
                    + ", ".join(map(str, isolated)),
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

            "The analysis uses synthetic IBM AMLSim transaction data.",

            "Model predictions and structural patterns are indicators "
            "for further investigation, not proof of money-mule activity.",

            "Connected-account relationships do not establish coordinated "
            "intent or criminal involvement.",

            "Cluster connectivity is based on observed transaction links "
            "between accounts flagged by both models.",

            "Repeated transaction amounts may reflect synthetic dataset "
            "generation patterns.",

            "Transaction amounts do not establish the provenance or "
            "conservation of funds.",

            "Cluster analysis is limited to the connected accounts "
            "assessed in the current investigation."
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

        canvas.setFillColor(colors.HexColor("#718096"))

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


if __name__ == "__main__":

    account_id = input(
        "Enter account ID for investigation report: "
    ).strip()

    generator = InvestigationReportGenerator(account_id)

    generator.generate_report()