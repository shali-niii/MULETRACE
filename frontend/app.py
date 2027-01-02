import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# ==========================================================
# CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="MULETRACE | Intelligence Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

INVESTIGATION_DIR = (
    BASE_DIR / "datasets" / "processed" / "amlsim"
    / "temporal" / "investigations"
)

REPORTS_DIR = BASE_DIR / "datasets" / "reports"


# ==========================================================
# DESIGN SYSTEM
# ==========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0D1411;
    color: #E5EAE7;
}

.block-container {
    max-width: 1500px;
    padding: 2.5rem 3rem 2rem 3rem;
}

h1, h2, h3, h4 {
    color: #E5EAE7 !important;
}

p, label, li {
    color: #C5D0C9;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    visibility: hidden;
    height: 0;
}

#MainMenu,
footer {
    visibility: hidden;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #101916;
    border-right: 1px solid #304139;
    min-width: 270px;
    max-width: 270px;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 2rem 1.3rem;
}

[data-testid="stSidebar"] h2 {
    color: #E5EAE7 !important;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: 2px;
}

[data-testid="stSidebar"] p {
    color: #89958F;
}

[data-testid="stSidebar"] hr {
    border-color: #304139;
    margin: 25px 0;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #C5D0CA;
    font-size: 14px;
    padding: 7px 9px;
    border-radius: 7px;
    transition: 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1B2B23;
    color: #A2D8BD;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #1B3027;
    color: #A2D8BD !important;
    border-radius: 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] input {
    accent-color: #83B8A1 !important;
}

/* BRANDING */

.brand-title {
    font-size: 48px;
    font-weight: 850;
    letter-spacing: 5px;
    color: #E8EFEB;
    margin: 0;
    line-height: 1.2;
}

.brand-subtitle {
    color: #DCE5E0;
    font-size: 11px;
    letter-spacing: 3px;
    margin-top: 10px;
    margin-bottom: 42px;
    text-shadow: 0 0 5px #DCE5E080;
}

/* STATUS */

.status-pill {
    display: inline-block;
    background: #192B23;
    color: #A2D8BD;
    border: 1px solid #426C58;
    border-radius: 20px;
    padding: 7px 13px;
    font-size: 10px;
    letter-spacing: 1.3px;
    margin-bottom: 15px;
}

/* PAGE HEADINGS */

.page-title {
    font-size: 31px;
    font-weight: 700;
    color: #E5EAE7;
    margin-top: 15px;
    margin-bottom: 5px;
}

.page-description {
    font-size: 14px;
    color: #89958F;
    margin-bottom: 27px;
}

/* SECTION HEADINGS */

.section-heading {
    color: #E7ECE9;
    font-size: 19px;
    font-weight: 700;
    border-left: 4px solid #83B8A1;
    padding: 8px 0 8px 13px;
    margin-top: 25px;
    margin-bottom: 20px;
}

/* METRIC CARDS */

.metric-card {
    background: #18231E;
    border: 1px solid #304139;
    border-radius: 12px;
    padding: 20px 19px;
    min-height: 130px;
    transition: 0.2s ease;
}

.metric-card:hover {
    border-color: #6B9B82;
    background: #1B2B23;
}

.metric-label {
    color: #A3B0A9;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    line-height: 1.6;
    min-height: 34px;
}

.metric-value {
    color: #A2D8BD;
    font-size: 32px;
    font-weight: 800;
    margin-top: 12px;
}

/* NATIVE CONTAINERS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #151F1A;
    border-color: #304139 !important;
    border-radius: 11px;
}

/* MODEL CARDS */

.st-key-model-random-forest,
.st-key-model-xgboost {
    margin-bottom: 12px;
}

.st-key-model-random-forest [data-testid="stVerticalBlockBorderWrapper"],
.st-key-model-xgboost [data-testid="stVerticalBlockBorderWrapper"] {
    background: #151F1A;
    border: 1px solid #304139;
    border-radius: 11px;
}

/* MODEL PROBABILITY */

.model-probability {
    color: #A2D8BD;
    font-size: 29px;
    font-weight: 750;
    margin: 0 0 8px 0;
}

/* STATUS BADGES */

.status-not-flagged {
    display: inline-block;
    background: #1B3027;
    color: #A2D8BD;
    border: 1px solid #426C58;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

.status-flagged {
    display: inline-block;
    background: #382522;
    color: #D98282;
    border: 1px solid #754642;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

/* STREAMLIT METRICS */

[data-testid="stMetric"] {
    background: #18231E;
    border: 1px solid #304139;
    border-radius: 10px;
    padding: 15px;
}

[data-testid="stMetricLabel"] {
    color: #A3B0A9;
}

[data-testid="stMetricValue"] {
    color: #A2D8BD;
    font-weight: 750;
}

/* PANEL TITLES */

.panel-title {
    color: #E5EAE7;
    font-size: 16px;
    font-weight: 700;
    padding-bottom: 13px;
    border-bottom: 1px solid #304139;
    margin-bottom: 16px;
}

/* OBSERVATION PANEL */

.observation-text {
    color: #E5EAE7;
    font-size: 14px;
    line-height: 1.7;
}

.observation-highlight {
    color: #A2D8BD;
    font-size: 13px;
    line-height: 1.7;
}

/* DATA SOURCE */

.source-card {
    background: #18231E;
    border: 1px solid #304139;
    border-radius: 10px;
    padding: 17px;
    margin-top: 20px;
}

.source-heading {
    color: #91CDB0;
    font-size: 10px;
    letter-spacing: 1.5px;
}

.source-name {
    color: #E5EAE7;
    font-size: 15px;
    font-weight: 650;
    margin-top: 12px;
}

.source-description {
    color: #89958F;
    font-size: 11px;
    margin-top: 4px;
}

/* BUTTONS */

.stButton > button {
    background: #527D68;
    color: #F1F5F2;
    border: 1px solid #6B9B82;
    border-radius: 7px;
    font-weight: 650;
    padding: 9px 17px;
}

.stButton > button:hover {
    background: #83B8A1;
    color: #0D1411;
    border-color: #83B8A1;
}

/* INPUTS */

.stTextInput input {
    background: #18231E;
    color: #E5EAE7;
    border: 1px solid #405348;
    border-radius: 7px;
}

.stTextInput input:focus {
    border-color: #83B8A1;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    border: 1px solid #304139;
    border-radius: 9px;
    overflow: hidden;
}

/* DIVIDERS */

hr {
    border-color: #304139;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #77857D;
    font-size: 10px;
    letter-spacing: 2px;
    padding: 20px;
}

/* RESPONSIVE */

@media (max-width: 900px) {
    .block-container {
        padding: 1.5rem;
    }

    .brand-title {
        font-size: 35px;
    }

    .brand-subtitle {
        font-size: 9px;
        letter-spacing: 2px;
    }

    .page-title {
        font-size: 25px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# DATA FUNCTIONS
# ==========================================================

def load_json(filename):

    path = INVESTIGATION_DIR / filename

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        st.error(f"Unable to load {filename}: {error}")
        return None


def metric_card(label, value):

    html = f"""<div class="metric-card">
<div class="metric-label">{label}</div>
<div class="metric-value">{value}</div>
</div>"""

    st.markdown(html, unsafe_allow_html=True)


def section_heading(number, title):

    html = f"""<div class="section-heading">
<span style="color:#83B8A1;font-size:13px;">{number} / </span>
{title}
</div>"""

    st.markdown(html, unsafe_allow_html=True)


def page_heading(title, description):

    html = f"""<div class="page-title">{title}</div>
<div class="page-description">{description}</div>"""

    st.markdown(html, unsafe_allow_html=True)


# ==========================================================
# MODEL CARD
# ==========================================================

def model_card(name, probability, classification):

    is_flagged = (
        str(classification).strip().upper() == "FLAGGED"
    )

    container_key = (
        "model-" + name.lower().replace(" ", "-")
    )

    with st.container(border=True, key=container_key):

        st.markdown(
            f"<h3 style='margin-bottom:8px;'>{name}</h3>",
            unsafe_allow_html=True
        )

        st.caption("RISK PROBABILITY")

        st.markdown(
            f'<div class="model-probability">{probability:.2%}</div>',
            unsafe_allow_html=True
        )

        if is_flagged:
            st.markdown(
                '<span class="status-flagged">FLAGGED</span>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<span class="status-not-flagged">NOT FLAGGED</span>',
                unsafe_allow_html=True
            )


# ==========================================================
# ACCOUNT INVESTIGATION BACKEND
# ==========================================================

@st.cache_resource
def get_investigator():

    from backend.app.investigation.network_investigator import (
        NetworkInvestigator
    )

    return NetworkInvestigator()


def display_path_results(paths, direction):

    if not paths:
        st.info(f"No {direction} transaction paths found.")
        return

    for index, path_data in enumerate(paths, start=1):

        path = path_data.get("Path", [])
        transactions = path_data.get("Transactions", [])

        with st.expander(
            f"Path {index}: {' → '.join(map(str, path))}"
        ):

            st.markdown("**Accounts involved**")
            st.write(" → ".join(map(str, path)))

            if transactions:
                st.markdown("**Transactions**")

                st.dataframe(
                    pd.DataFrame(transactions),
                    hide_index=True,
                    use_container_width=True
                )


def display_shap_explanations(explanations):

    if not explanations:
        st.info("No SHAP explanations available.")
        return

    for model_name, explanation in explanations.items():

        with st.expander(
            f"{model_name} — Feature Contributions"
        ):

            explanation_df = pd.DataFrame(explanation)

            if explanation_df.empty:
                st.info("No SHAP explanations available.")
                continue

            required_columns = [
                "Feature",
                "Feature_Value",
                "SHAP_Contribution",
                "Impact"
            ]

            if not all(
                column in explanation_df.columns
                for column in required_columns
            ):
                st.warning("SHAP explanation has an unexpected format.")
                st.dataframe(
                    explanation_df,
                    hide_index=True,
                    use_container_width=True
                )
                continue

            st.dataframe(
                explanation_df[required_columns],
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Positive SHAP contributions increase the model's "
                "predicted risk relative to its baseline; negative "
                "contributions decrease it."
            )


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        "<h2>◈ MULETRACE</h2>",
        unsafe_allow_html=True
    )

    st.caption("FINANCIAL CRIME INTELLIGENCE")

    st.divider()

    st.markdown(
        "<p style='letter-spacing:2px;font-size:10px;'>WORKSPACE</p>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Account Investigation",
            "Transaction Network",
            "Cluster Intelligence",
            "Investigation Reports"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("""
    <div class="source-card">
        <div class="source-heading">DATA SOURCE</div>
        <div class="source-name">IBM AMLSim</div>
        <div class="source-description">
            Synthetic transaction dataset
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.caption("MULETRACE · v1.0")


# ==========================================================
# MAIN HEADER
# ==========================================================

st.markdown(
    '<div class="status-pill">● SYSTEM OPERATIONAL</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="brand-title">MULETRACE</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="brand-subtitle">
FINANCIAL CRIME INVESTIGATION & NETWORK INTELLIGENCE
</div>
""", unsafe_allow_html=True)


# ==========================================================
# OVERVIEW
# ==========================================================

if page == "Overview":

    page_heading(
        "Investigation Overview",
        "Monitor account risk, transaction behaviour and suspicious network relationships."
    )

    network_data = load_json("network_summary_1052.json")
    cluster_data = load_json("suspicious_cluster_summary.json")

    if network_data and cluster_data:

        stats = network_data["connected_account_statistics"]

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            metric_card(
                "Investigated Account",
                network_data["investigated_account"]
            )

        with col2:
            metric_card(
                "Connected Accounts",
                stats["total_connected_accounts"]
            )

        with col3:
            metric_card(
                "Flagged by Both Models",
                stats["flagged_by_both"]
            )

        with col4:
            metric_card(
                "Suspicious Clusters",
                cluster_data["total_connected_clusters"]
            )

        st.write("")

        assessment = network_data["original_account_assessment"]

        left, right = st.columns(2, gap="large")

        with left:

            section_heading("01", "Model Risk Assessment")

            rf = assessment["Random Forest"]
            xgb = assessment["XGBoost"]

            model_card(
                "Random Forest",
                rf["risk_probability"],
                rf["classification"]
            )

            model_card(
                "XGBoost",
                xgb["risk_probability"],
                xgb["classification"]
            )

        with right:

            section_heading("02", "Network Investigation")

            flow = network_data["transaction_flow"]
            patterns = network_data["transaction_patterns"]

            with st.container(border=True):

                st.markdown(
                    '<div class="panel-title">Transaction Flow</div>',
                    unsafe_allow_html=True
                )

                flow_col1, flow_col2 = st.columns(2)

                with flow_col1:
                    st.metric("Forward Paths", flow["forward_paths"])

                with flow_col2:
                    st.metric("Backward Paths", flow["backward_paths"])

            with st.container(border=True):

                st.markdown(
                    '<div class="panel-title">Pattern Detection</div>',
                    unsafe_allow_html=True
                )

                st.write(
                    "Fan-in detected:",
                    "Yes" if patterns["fan_in_detected"] else "No"
                )

                st.write(
                    "Fan-out detected:",
                    "Yes" if patterns["fan_out_detected"] else "No"
                )

        with st.container(border=True):

            st.markdown("### ⓘ Investigation Observation")

            st.markdown(
                "Account 1052 was not flagged by either model. "
                "However, six connected accounts were flagged by both models."
            )

            st.markdown(
                """
                <div class="observation-highlight">
                This highlights potentially suspicious activity within
                the connected transaction network that warrants further investigation.
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption(
            "Model assessments are based on synthetic AMLSim data "
            "and do not establish confirmed real-world money-mule activity."
        )

    else:

        st.warning(
            "Investigation data not found. "
            "Check that the account investigation outputs exist."
        )


# ==========================================================
# ACCOUNT INVESTIGATION
# ==========================================================

elif page == "Account Investigation":

    page_heading(
        "Account Investigation",
        "Examine account-level risk, behavioural features and connected transaction relationships."
    )

    section_heading("01", "Account Identification")

    account_id_input = st.text_input(
        "Account ID",
        placeholder="Enter account ID, e.g. 1052",
        key="investigation_account_input"
    )

    if st.button(
        "Initiate Investigation",
        key="initiate_investigation"
    ):

        if not account_id_input.strip():

            st.warning("Please enter an account ID.")

        else:

            account_id = account_id_input.strip()

            # CLEAR PREVIOUS INVESTIGATION STATE

            for key in [
                "account_investigation_result",
                "investigated_account_id",
                "network_visualization_path",
                "cluster_summary",
                "cluster_summary_account_id",
                "report_path"
            ]:
                st.session_state.pop(key, None)

            try:

                with st.spinner(
                    "Initialising MULETRACE investigation engine..."
                ):

                    investigator = get_investigator()

                with st.spinner(
                    f"Investigating account {account_id}..."
                ):

                    result = investigator.investigate(
                        account_id,
                        max_hops=3
                    )

                if result is None:

                    st.error(
                        f"Account {account_id} was not found "
                        "in the temporal feature dataset."
                    )

                else:

                    st.session_state[
                        "account_investigation_result"
                    ] = result

                    st.session_state[
                        "investigated_account_id"
                    ] = account_id

                    st.success(
                        f"Account investigation completed for {account_id}."
                    )

                    # STEP 2: DETECT SUSPICIOUS CLUSTERS

                    with st.spinner(
                        "Detecting suspicious account clusters..."
                    ):

                        from backend.app.detection.cluster_detector import (
                            SuspiciousClusterDetector
                        )

                        detector = SuspiciousClusterDetector()

                        cluster_df, cluster_summary = (
                            detector.detect_clusters()
                        )

                        st.session_state[
                            "cluster_summary"
                        ] = cluster_summary

                        st.session_state[
                            "cluster_summary_account_id"
                        ] = account_id

                    st.success(
                        "Suspicious cluster detection completed."
                    )

                    # STEP 3: ANALYSE DETECTED CLUSTERS

                    if cluster_df is not None and not cluster_df.empty:

                        with st.spinner(
                            "Analysing detected clusters..."
                        ):

                            from backend.app.investigation.cluster_analyzer import (
                                ClusterAnalyzer
                            )

                            analyzer = ClusterAnalyzer()
                            analyzer.run()

                        st.success(
                            "Cluster analysis completed."
                        )

                    else:

                        st.info(
                            "No connected suspicious clusters were detected "
                            "among the accounts assessed in this investigation."
                        )

                    # STEP 4: GENERATE NETWORK VISUALISATION

                    with st.spinner(
                        "Generating account-specific network visualisation..."
                    ):

                        from backend.app.visualization.network_visualizer import (
                            NetworkVisualizer
                        )

                        visualizer = NetworkVisualizer(account_id)

                        visualization_path = (
                            visualizer.build_network()
                        )

                        st.session_state[
                            "network_visualization_path"
                        ] = str(visualization_path)

                    st.success(
                        "Transaction network visualisation generated."
                    )

                    # STEP 5: GENERATE PDF REPORT

                    with st.spinner(
                        "Generating investigation PDF report..."
                    ):

                        from backend.app.investigation.report_generator import (
                            InvestigationReportGenerator
                        )

                        report_generator = (
                            InvestigationReportGenerator(account_id)
                        )

                        report_path = (
                            report_generator.generate_report()
                        )

                        st.session_state[
                            "report_path"
                        ] = str(report_path)

                    st.success(
                        "Investigation report generated successfully!"
                    )

                    # Balloon animation intentionally removed.

            except Exception as error:

                st.error(
                    f"Investigation pipeline failed: {error}"
                )

                st.exception(error)

    # ------------------------------------------------------
    # DISPLAY INVESTIGATION RESULTS
    # ------------------------------------------------------

    if "account_investigation_result" in st.session_state:

        result = st.session_state[
            "account_investigation_result"
        ]

        investigated_id = st.session_state[
            "investigated_account_id"
        ]

        assessment = result["account_assessment"]
        pattern_analysis = result["pattern_analysis"]
        connected_risk = result["connected_account_risk"]
        network_summary = result["network_summary"]

        st.divider()

        st.subheader(
            f"Investigation Results — Account {investigated_id}"
        )

        # 02. MODEL RISK ASSESSMENT

        section_heading("02", "Account Risk Assessment")

        rf = assessment["models"]["Random Forest"]
        xgb = assessment["models"]["XGBoost"]

        col1, col2 = st.columns(2, gap="large")

        with col1:

            model_card(
                "Random Forest",
                rf["risk_probability"],
                rf["classification"]
            )

            st.caption(
                f"Decision threshold: {rf['threshold']:.2f}"
            )

        with col2:

            model_card(
                "XGBoost",
                xgb["risk_probability"],
                xgb["classification"]
            )

            st.caption(
                f"Decision threshold: {xgb['threshold']:.2f}"
            )

        # 03. TRANSACTION BEHAVIOUR

        section_heading("03", "Transaction Behaviour")

        statistics = assessment["transaction_statistics"]

        metric_columns = st.columns(4)

        transaction_metrics = [
            ("Incoming Transactions", statistics["in_degree"]),
            ("Outgoing Transactions", statistics["out_degree"]),
            ("Unique Senders", statistics["unique_senders"]),
            ("Unique Receivers", statistics["unique_receivers"])
        ]

        for column, (label, value) in zip(
            metric_columns,
            transaction_metrics
        ):

            with column:
                st.metric(label, f"{value:,.0f}")

        metric_columns = st.columns(3)

        with metric_columns[0]:
            st.metric(
                "Total Incoming Amount",
                f"{statistics['total_incoming']:,.2f}"
            )

        with metric_columns[1]:
            st.metric(
                "Total Outgoing Amount",
                f"{statistics['total_outgoing']:,.2f}"
            )

        with metric_columns[2]:
            st.metric(
                "Total Transactions",
                f"{statistics['total_transactions']:,.0f}"
            )

        # 04. PATTERN DETECTION

        section_heading("04", "Transaction Pattern Analysis")

        pattern_col1, pattern_col2 = st.columns(2)

        with pattern_col1:

            with st.container(border=True):

                st.subheader("Fan-in Detection")

                if pattern_analysis["fan_in_detected"]:

                    st.markdown(
                        '<span class="status-flagged">DETECTED</span>',
                        unsafe_allow_html=True
                    )

                    st.write(
                        "Incoming activity from multiple accounts."
                    )

                    st.json(
                        pattern_analysis["fan_in_details"]
                    )

                else:

                    st.markdown(
                        '<span class="status-not-flagged">NOT DETECTED</span>',
                        unsafe_allow_html=True
                    )

        with pattern_col2:

            with st.container(border=True):

                st.subheader("Fan-out Detection")

                if pattern_analysis["fan_out_detected"]:

                    st.markdown(
                        '<span class="status-flagged">DETECTED</span>',
                        unsafe_allow_html=True
                    )

                    st.write(
                        "Outgoing activity to multiple accounts."
                    )

                    st.json(
                        pattern_analysis["fan_out_details"]
                    )

                else:

                    st.markdown(
                        '<span class="status-not-flagged">NOT DETECTED</span>',
                        unsafe_allow_html=True
                    )

        # 05. SHAP EXPLAINABILITY

        section_heading("05", "Model Explainability — SHAP")

        st.write(
            "Examine the behavioural features contributing most "
            "to each model's prediction."
        )

        display_shap_explanations(
            assessment.get("shap_explanations", {})
        )

        # 06. CONNECTED ACCOUNT INTELLIGENCE

        section_heading("06", "Connected Account Intelligence")

        summary_stats = network_summary[
            "connected_account_statistics"
        ]

        metric_columns = st.columns(4)

        connected_metrics = [
            (
                "Connected Accounts",
                summary_stats["total_connected_accounts"]
            ),
            (
                "Random Forest Flags",
                summary_stats["random_forest_flagged"]
            ),
            (
                "XGBoost Flags",
                summary_stats["xgboost_flagged"]
            ),
            (
                "Flagged by Both",
                summary_stats["flagged_by_both"]
            )
        ]

        for column, (label, value) in zip(
            metric_columns,
            connected_metrics
        ):

            with column:
                st.metric(label, value)

        if connected_risk is not None and not connected_risk.empty:

            st.markdown("### Connected Account Risk Rankings")

            display_columns = [
                "risk_rank",
                "account_id",
                "rf_risk_probability",
                "xgb_risk_probability",
                "rf_classification",
                "xgb_classification",
                "flagged_by_both"
            ]

            st.dataframe(
                connected_risk[display_columns],
                hide_index=True,
                use_container_width=True,
                column_config={
                    "risk_rank": "Risk Rank",
                    "account_id": "Account ID",
                    "rf_risk_probability": st.column_config.NumberColumn(
                        "Random Forest Risk",
                        format="%.2%%"
                    ),
                    "xgb_risk_probability": st.column_config.NumberColumn(
                        "XGBoost Risk",
                        format="%.2%%"
                    ),
                    "rf_classification": "RF Classification",
                    "xgb_classification": "XGB Classification",
                    "flagged_by_both": "Flagged by Both"
                }
            )

        else:

            st.info(
                "No connected accounts were available for risk assessment."
            )

        # 07. TRANSACTION FLOW

        section_heading("07", "Transaction Flow Investigation")

        forward = result["forward_flow"]
        backward = result["backward_flow"]

        flow_col1, flow_col2 = st.columns(2)

        with flow_col1:

            st.metric(
                "Forward Transaction Paths",
                len(forward["paths"])
            )

            if forward["truncated"]:
                st.warning("Forward path results were truncated.")

        with flow_col2:

            st.metric(
                "Backward Transaction Paths",
                len(backward["paths"])
            )

            if backward["truncated"]:
                st.warning("Backward path results were truncated.")

        with st.expander("Explore Forward Transaction Paths"):

            display_path_results(
                forward["paths"],
                "forward"
            )

        with st.expander("Explore Backward Transaction Paths"):

            display_path_results(
                backward["paths"],
                "backward"
            )

        with st.container(border=True):

            st.markdown("### ⓘ Investigation Interpretation")

            st.write(network_summary["interpretation"])

        # PIPELINE STATUS

        st.divider()

        section_heading("08", "Investigation Pipeline Status")

        pipeline_items = [
            ("Account risk assessment", True),
            (
                "Suspicious cluster detection",
                st.session_state.get("cluster_summary_account_id")
                == investigated_id
            ),
            (
                "Network visualisation",
                "network_visualization_path" in st.session_state
            ),
            (
                "PDF report generation",
                "report_path" in st.session_state
            )
        ]

        for label, completed in pipeline_items:

            if completed:
                st.success(f"Completed — {label}")
            else:
                st.warning(f"Pending — {label}")

        st.caption(
            "All model assessments are based on synthetic AMLSim data. "
            "A model flag or transaction pattern is an investigation "
            "indicator, not proof of real-world money-mule activity."
        )


# ==========================================================
# TRANSACTION NETWORK
# ==========================================================

elif page == "Transaction Network":

    investigated_id = st.session_state.get(
        "investigated_account_id"
    )

    page_heading(
        "Transaction Network",
        (
            f"Explore transaction relationships for account {investigated_id}."
            if investigated_id
            else "Explore the transaction relationships generated by an account investigation."
        )
    )

    section_heading("01", "Network Visualisation")

    if not investigated_id:

        st.info(
            "Please investigate an account first to generate its transaction network."
        )

    else:

        visualization_path = (
            INVESTIGATION_DIR
            / f"network_visualization_{investigated_id}.html"
        )

        if visualization_path.exists():

            try:

                with open(
                    visualization_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    network_html = file.read()

                components.html(
                    network_html,
                    height=850,
                    scrolling=True
                )

                st.caption(
                    f"Interactive transaction network centred on account "
                    f"{investigated_id}. Drag nodes, zoom and hover over "
                    "nodes and edges to inspect transaction details."
                )

            except OSError as error:

                st.error(
                    f"Unable to load transaction network: {error}"
                )

        else:

            st.warning(
                "Network visualisation has not been generated for this investigation."
            )


# ==========================================================
# CLUSTER INTELLIGENCE
# ==========================================================

elif page == "Cluster Intelligence":

    page_heading(
        "Cluster Intelligence",
        "Examine candidate suspicious groups and their transaction behaviour."
    )

    investigated_id = st.session_state.get(
        "investigated_account_id"
    )

    if not investigated_id:

        st.info(
            "Initiate an account investigation first. "
            "Cluster Intelligence will then display the results "
            "generated for that investigation."
        )

    else:

        # IMPORTANT:
        # Never load the shared JSON fallback here.
        # Only show cluster results generated for this account.

        cluster_summary_account_id = st.session_state.get(
            "cluster_summary_account_id"
        )

        if cluster_summary_account_id != investigated_id:

            cluster_data = None

            st.info(
                f"No cluster results are available for account {investigated_id}. "
                "Please initiate a fresh investigation."
            )

        else:

            cluster_data = st.session_state.get(
                "cluster_summary"
            )

        if cluster_data:

            st.caption(
                f"Results generated from the connected accounts assessed "
                f"during the investigation of account {investigated_id}."
            )

            section_heading("01", "Cluster Overview")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                metric_card(
                    "Connected Clusters",
                    cluster_data.get("total_connected_clusters", 0)
                )

            with col2:
                metric_card(
                    "Accounts in Clusters",
                    cluster_data.get("accounts_in_clusters", 0)
                )

            with col3:
                metric_card(
                    "Isolated Suspicious Accounts",
                    len(
                        cluster_data.get(
                            "isolated_suspicious_accounts", []
                        )
                    )
                )

            with col4:
                metric_card(
                    "Flagged by Both Models",
                    cluster_data.get(
                        "total_accounts_flagged_by_both_models", 0
                    )
                )

            section_heading("02", "Detected Clusters")

            clusters = cluster_data.get("clusters", [])

            if clusters:

                for cluster in clusters:

                    with st.container(border=True):

                        cluster_id = cluster.get(
                            "cluster_id", "Unknown"
                        )

                        st.subheader(str(cluster_id))

                        col_a, col_b = st.columns(2)

                        with col_a:
                            st.metric(
                                "Accounts",
                                cluster.get("account_count", 0)
                            )

                        with col_b:
                            st.metric(
                                "Internal Transactions",
                                cluster.get("transaction_count", 0)
                            )

                        st.markdown("**Cluster Members**")

                        accounts = cluster.get("accounts", [])

                        if accounts:

                            member_columns = st.columns(
                                min(max(1, len(accounts)), 4)
                            )

                            for index, account in enumerate(accounts):

                                with member_columns[
                                    index % len(member_columns)
                                ]:

                                    with st.container(border=True):

                                        st.caption("ACCOUNT")
                                        st.subheader(str(account))

                        else:

                            st.info("No member account IDs were provided.")

                        # Detailed files are currently named by cluster ID.
                        # See note below regarding possible stale detailed files.

                        analysis_path = (
                            INVESTIGATION_DIR
                            / f"cluster_analysis_{cluster_id}.json"
                        )

                        if analysis_path.exists():

                            with st.expander(
                                "View Detailed Cluster Analysis"
                            ):

                                try:

                                    with open(
                                        analysis_path,
                                        "r",
                                        encoding="utf-8"
                                    ) as file:

                                        analysis = json.load(file)

                                    st.json(analysis)

                                except (OSError, json.JSONDecodeError) as error:

                                    st.error(
                                        f"Unable to load cluster analysis: {error}"
                                    )

            else:

                st.info(
                    "No connected suspicious clusters were detected "
                    "among the accounts assessed in this investigation."
                )

            section_heading("03", "Isolated Suspicious Accounts")

            isolated_accounts = cluster_data.get(
                "isolated_suspicious_accounts",
                []
            )

            if isolated_accounts:

                st.dataframe(
                    {
                        "Account ID": isolated_accounts
                    },
                    hide_index=True,
                    use_container_width=True
                )

            else:

                st.info(
                    "No isolated suspicious accounts found."
                )

            with st.container(border=True):

                st.markdown("### ⓘ Cluster Interpretation")

                st.write(
                    cluster_data.get(
                        "interpretation",
                        "No cluster interpretation available."
                    )
                )

            st.caption(
                "Clusters represent connected accounts flagged by both "
                "models within the current investigation's assessed account "
                "set. They are candidate suspicious groups, not confirmed "
                "money-mule networks."
            )


# ==========================================================
# INVESTIGATION REPORTS
# ==========================================================

elif page == "Investigation Reports":

    page_heading(
        "Investigation Reports",
        "Access and download generated investigation reports."
    )

    section_heading("01", "Report Archive")

    investigated_id = st.session_state.get(
        "investigated_account_id"
    )

    if not investigated_id:

        st.info(
            "Please initiate an account investigation first. "
            "The PDF report will be generated automatically."
        )

    else:

        report_path = (
            REPORTS_DIR
            / f"investigation_report_{investigated_id}.pdf"
        )

        if report_path.exists():

            with st.container(border=True):

                st.subheader(
                    f"Account {investigated_id} Investigation Report"
                )

                st.caption(
                    "Generated investigation report · PDF"
                )

                with open(report_path, "rb") as file:

                    st.download_button(
                        label="Download Investigation Report",
                        data=file,
                        file_name=(
                            f"MULETRACE_Investigation_Report_"
                            f"{investigated_id}.pdf"
                        ),
                        mime="application/pdf"
                    )

                st.success(
                    "Investigation report is ready."
                )

        else:

            st.warning(
                f"No investigation report found for account "
                f"{investigated_id}. Check the investigation pipeline "
                "for any report-generation errors."
            )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div class="footer">
◈ MULETRACE &nbsp; | &nbsp;
FINANCIAL CRIME INTELLIGENCE &nbsp; | &nbsp;
IBM AMLSIM
</div>
""", unsafe_allow_html=True)