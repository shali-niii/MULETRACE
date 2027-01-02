import json
import sys
import textwrap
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
# SESSION STATE
# ==========================================================

if "sound_enabled" not in st.session_state:
    st.session_state["sound_enabled"] = True

if "main_navigation" not in st.session_state:
    st.session_state["main_navigation"] = "Command Centre"


# ==========================================================
# HTML RENDERING
# ==========================================================

def render_html(html):
    cleaned_html = textwrap.dedent(html).strip()

    if cleaned_html:
        st.html(cleaned_html)


# ==========================================================
# DESIGN SYSTEM
# ==========================================================

render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.stApp { background:#EDF0F2; color:#131C26; font-family:'IBM Plex Sans',sans-serif; }
.block-container { max-width:1300px; padding:2.5rem 3rem; }
h1,h2,h3,h4,.page-title,.section-heading,.hero-title,.brand {
    font-family:'IBM Plex Sans Condensed',sans-serif; color:#131C26 !important; }
#MainMenu, footer, [data-testid="stToolbarActions"] { visibility:hidden; }
[data-testid="stHeader"] { background:transparent; }

[data-testid="stSidebar"] { background:#131C26; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] span { color:#DCE3EA; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:8px 10px; width:100%; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background:#263445; box-shadow:inset 3px 0 0 #FF7A66; }
.brand { font-size:28px; font-weight:700; color:#FFFFFF !important; }
.side-note { font-size:13px; color:#A9B6C3; margin-top:4px; }

.page-title { font-size:36px; font-weight:700; }
.page-description { color:#4A5968; font-size:16px; margin:4px 0 20px; }
.section-heading { font-size:22px; font-weight:700; margin:34px 0 14px;
    padding-bottom:8px; border-bottom:2px solid #131C26; }

.hero-title { font-size:46px; font-weight:700; line-height:1.08; max-width:760px; }
.hero-description { font-size:17px; color:#3D4B59; max-width:700px; margin-top:12px; }
.flow { background:#FFFFFF; border-top:3px solid #131C26; padding:18px; margin:18px 0; }
.flow svg { width:100%; height:auto; display:block; }
.flow text { font-family:'IBM Plex Sans',sans-serif; fill:#131C26; }

.metric-card, [data-testid="stMetric"] { background:#FFFFFF; padding:14px 16px;
    border-top:3px solid #131C26; }
.metric-label { font-size:14px; color:#4A5968; }
.metric-value { font-size:32px; font-weight:600; }
.model-probability { font-size:40px; font-weight:600; margin-bottom:8px; }
.status-flagged, .status-not-flagged { display:inline-block; padding:4px 12px;
    font-size:13px; font-weight:600; border-radius:3px; }
.status-flagged { background:#C5301F; color:#FFFFFF; }
.status-not-flagged { background:#DDE3E8; color:#131C26; }
.footer { color:#5B6977; font-size:13px; padding:20px 0; }

@media (max-width:900px) {
    .block-container { padding:1.2rem; }
    .hero-title { font-size:32px; }
}
</style>
""")


# ==========================================================
# GLOBAL CURSOR
# ==========================================================

st.html("""
<style>

@media (hover: hover) and (pointer: fine) {

    body,
    button,
    a,
    input,
    textarea,
    select,
    [role="button"] {
        cursor: none !important;
    }

    #muletrace-cursor-dot {
        position: fixed;
        top: 0;
        left: 0;
        width: 8px;
        height: 8px;
        background: #2438A8;
        border-radius: 50%;
        pointer-events: none;
        z-index: 999999;
        transform: translate(-50%, -50%);
        box-shadow: 0 0 12px #2438A8;
    }

    #muletrace-cursor-ring {
        position: fixed;
        top: 0;
        left: 0;
        width: 30px;
        height: 30px;
        border: 1px solid rgba(36, 56, 168, .75);
        border-radius: 50%;
        pointer-events: none;
        z-index: 999998;
        transform: translate(-50%, -50%);
        transition: width .2s, height .2s;
    }

    #muletrace-cursor-ring.hovering {
        width: 46px;
        height: 46px;
        border-color: #2438A8;
        background: rgba(36, 56, 168, .08);
    }
}

@media (hover: none), (pointer: coarse) {

    #muletrace-cursor-dot,
    #muletrace-cursor-ring {
        display: none !important;
    }

}

</style>
""")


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

    render_html(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """)


def section_heading(number, title):

    render_html(f'<div class="section-heading">{title}</div>')


def page_heading(title, description):

    render_html(f"""
    <div class="page-title">{title}</div>
    <div class="page-description">{description}</div>
    """)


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
            f"<h3>{name}</h3>",
            unsafe_allow_html=True
        )

        st.caption("RISK PROBABILITY")

        render_html(f"""
        <div class="model-probability">
            {probability:.2%}
        </div>
        """)

        if is_flagged:
            render_html(
                '<span class="status-flagged">FLAGGED</span>'
            )
        else:
            render_html(
                '<span class="status-not-flagged">NOT FLAGGED</span>'
            )


# ==========================================================
# BACKEND FUNCTIONS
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

                st.warning("Unexpected SHAP explanation format.")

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
                "Positive SHAP contributions increase predicted risk "
                "relative to the model baseline; negative contributions "
                "decrease it."
            )


# ==========================================================
# FEATURED ACCOUNT FLOW (drawn from the real transactions)
# ==========================================================

FEATURED_ACCOUNT = 9987


@st.cache_data
def featured_flow(account_id):

    tx = pd.read_csv(
        BASE_DIR / "datasets" / "synthetic" / "combined"
        / "20K_fanin200cycle200" / "transactions.csv"
    )
    incoming = tx[tx["targetNodeId"] == account_id]
    outgoing = tx[tx["sourceNodeId"] == account_id]
    senders = incoming.groupby("sourceNodeId")["value"].sum()
    receivers = outgoing.groupby("targetNodeId")["value"].sum()

    def side(values, x, colour):
        ordered = values.sort_values(ascending=False).tolist()
        step = 360 / max(len(ordered), 1)
        parts = []
        for i, amount in enumerate(ordered):
            y = 40 + step * (i + 0.5)
            width = 0.4 + 2.2 * amount / max(ordered)
            mid = (x + 500) / 2
            parts.append(
                f'<path d="M{x} {y:.1f} C{mid} {y:.1f} {mid} 220 500 220" '
                f'fill="none" stroke="{colour}" stroke-opacity="0.45" '
                f'stroke-width="{width:.2f}"/>'
                f'<circle cx="{x}" cy="{y:.1f}" r="1.8" fill="{colour}"/>'
            )
        return "".join(parts)

    svg = (
        '<svg viewBox="0 0 1000 420" role="img" '
        f'aria-label="Money flow through account {account_id}">'
        + side(senders, 120, "#2438A8")
        + side(receivers, 880, "#C5301F")
        + '<circle cx="500" cy="220" r="48" fill="#131C26"/>'
        + f'<text x="500" y="226" text-anchor="middle" font-size="18" '
        f'font-weight="600" style="fill:#fff">{account_id}</text>'
        + f'<text x="120" y="20" text-anchor="middle" font-size="15">'
        f'{len(senders)} senders</text>'
        + f'<text x="880" y="20" text-anchor="middle" font-size="15">'
        f'{len(receivers)} receivers</text></svg>'
    )

    return svg, len(senders), len(receivers), incoming["value"].sum(), outgoing["value"].sum()


def open_featured():
    st.session_state["investigation_account_input"] = str(FEATURED_ACCOUNT)
    navigate_to("Account Investigation")


# ==========================================================
# NAVIGATION CALLBACK
# ==========================================================

def navigate_to(destination):
    st.session_state["main_navigation"] = destination


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    render_html("""
    <div class="brand">MULETRACE</div>
    <div class="side-note">Money-mule network investigation</div>
    """)

    st.divider()

    page_options = [
        "Command Centre",
        "Account Investigation",
        "Network Intelligence",
        "Cluster Intelligence",
        "Investigation Reports"
    ]

    page = st.radio(
        "Navigation",
        page_options,
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    st.caption("Data: IBM AMLSim, synthetic transactions")

    st.toggle(
        "Interface Sounds",
        key="sound_enabled",
        help="Enable or mute MULETRACE interface sounds."
    )


# ==========================================================
# INTERACTION ENGINE
# ==========================================================

st.html("""
<script>
(function () {

    const doc = window.document;

    // ------------------------------------------
    // CUSTOM CURSOR
    // ------------------------------------------

    if (!doc.getElementById("muletrace-cursor-dot")) {

        const dot = doc.createElement("div");
        dot.id = "muletrace-cursor-dot";

        const ring = doc.createElement("div");
        ring.id = "muletrace-cursor-ring";

        doc.body.appendChild(dot);
        doc.body.appendChild(ring);

        let mouseX = 0;
        let mouseY = 0;
        let ringX = 0;
        let ringY = 0;

        doc.addEventListener("mousemove", function(e) {

            mouseX = e.clientX;
            mouseY = e.clientY;

            dot.style.left = mouseX + "px";
            dot.style.top = mouseY + "px";

        });

        function animateCursor() {

            ringX += (mouseX - ringX) * 0.18;
            ringY += (mouseY - ringY) * 0.18;

            ring.style.left = ringX + "px";
            ring.style.top = ringY + "px";

            requestAnimationFrame(animateCursor);
        }

        animateCursor();

        doc.addEventListener("mouseover", function(e) {

            if (e.target.closest(
                "button, a, input, textarea, [role='button']"
            )) {
                ring.classList.add("hovering");
            }

        });

        doc.addEventListener("mouseout", function(e) {

            if (e.target.closest(
                "button, a, input, textarea, [role='button']"
            )) {
                ring.classList.remove("hovering");
            }

        });

    }

    // ------------------------------------------
    // SOUND ENGINE
    // ------------------------------------------

    if (window.__muletraceAudioInitialized) return;

    window.__muletraceAudioInitialized = true;

    let audioContext = null;

    function isSoundEnabled() {

        const toggle = doc.querySelector(
            ".st-key-sound_enabled input"
        );

        return toggle ? toggle.checked : true;
    }

    function playTone(
        frequency,
        duration,
        volume = 0.025,
        type = "sine"
    ) {

        if (!isSoundEnabled()) return;

        try {

            audioContext = audioContext ||
                new (
                    window.AudioContext ||
                    window.webkitAudioContext
                )();

            if (audioContext.state === "suspended") {
                audioContext.resume();
            }

            const oscillator = audioContext.createOscillator();
            const gain = audioContext.createGain();

            oscillator.type = type;

            oscillator.frequency.setValueAtTime(
                frequency,
                audioContext.currentTime
            );

            gain.gain.setValueAtTime(
                volume,
                audioContext.currentTime
            );

            gain.gain.exponentialRampToValueAtTime(
                0.001,
                audioContext.currentTime + duration
            );

            oscillator.connect(gain);
            gain.connect(audioContext.destination);

            oscillator.start();

            oscillator.stop(
                audioContext.currentTime + duration
            );

        } catch (error) {
            console.warn("MULETRACE audio unavailable:", error);
        }
    }

    function clickSound() {
        playTone(850, 0.055);
    }

    function navigationSound() {

        playTone(520, 0.08);

        setTimeout(function() {
            playTone(760, 0.08);
        }, 90);
    }

    function scanningSound() {

        playTone(420, 0.15, 0.035);

        setTimeout(function() {
            playTone(620, 0.18, 0.03);
        }, 130);

        setTimeout(function() {
            playTone(850, 0.20, 0.025);
        }, 270);
    }

    function successSound() {

        playTone(660, 0.12, 0.03);

        setTimeout(function() {
            playTone(880, 0.18, 0.03);
        }, 140);
    }

    // ------------------------------------------
    // BUTTON INTERACTIONS
    // ------------------------------------------

    doc.addEventListener("click", function(e) {

        const button = e.target.closest("button");

        if (!button) return;

        const label = (
            button.innerText || ""
        ).trim().toLowerCase();

        if (label.includes("initiate investigation")) {

            scanningSound();

        } else if (label.includes("investigate account")) {

            navigationSound();

        } else if (label.includes("interface sounds")) {

            // Keep the sound toggle silent.

        } else {

            clickSound();

        }

    });

    // ------------------------------------------
    // INVESTIGATION COMPLETION
    // ------------------------------------------

    let lastSuccess = 0;

    const observer = new MutationObserver(function(mutations) {

        if (!isSoundEnabled()) return;

        for (const mutation of mutations) {

            const text = (
                mutation.target.textContent || ""
            ).toLowerCase();

            if (
                text.includes("investigation completed") ||
                text.includes("report generated successfully")
            ) {

                const now = Date.now();

                if (now - lastSuccess > 3000) {

                    successSound();
                    lastSuccess = now;

                }

                break;
            }
        }

    });

    observer.observe(doc.body, {
        childList: true,
        subtree: true,
        characterData: true
    });

})();
</script>
""", unsafe_allow_javascript=True)


# ==========================================================
# COMMAND CENTRE — WELCOME PAGE
# ==========================================================

if page == "Command Centre":

    svg, n_in, n_out, money_in, money_out = featured_flow(FEATURED_ACCOUNT)

    render_html(f"""
    <div class="hero-title">{n_in} accounts paid into one.
    It paid out to {n_out}.</div>
    <div class="hero-description">Account {FEATURED_ACCOUNT} received
    {money_in:,.0f} and sent {money_out:,.0f} in this synthetic dataset.
    MULETRACE scores accounts like it, traces where the money went and
    explains why.</div>
    """)

    # SVG goes through st.markdown because st.html strips SVG elements
    st.markdown(f'<div class="flow">{svg}</div>', unsafe_allow_html=True)

    st.button(
        f"Investigate account {FEATURED_ACCOUNT}",
        key="open_featured",
        type="primary",
        on_click=open_featured
    )

    st.caption(
        "Line thickness shows the amount transferred. A busy account is a "
        "lead to examine, not proof of money-mule activity. This picture "
        "covers every time step; the risk models use a shorter window, so "
        "their counts are lower."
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
        placeholder="Enter account ID, e.g. 9987",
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

                    # CLUSTER DETECTION

                    # With no connected accounts, no new risk file is
                    # written, so the detector would read the previous one.
                    if result["connected_account_risk"].empty:

                        cluster_df = None
                        st.session_state["cluster_summary"] = {
                            "clusters": [],
                            "isolated_suspicious_accounts": []
                        }
                        st.session_state[
                            "cluster_summary_account_id"
                        ] = account_id

                    else:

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

                    # CLUSTER ANALYSIS

                    if cluster_df is not None and not cluster_df.empty:

                        with st.spinner(
                            "Analysing detected clusters..."
                        ):

                            from backend.app.investigation.cluster_analyzer import (
                                ClusterAnalyzer
                            )

                            analyzer = ClusterAnalyzer(account_id)
                            analyzer.run()

                        st.success(
                            "Cluster analysis completed."
                        )

                    else:

                        st.info(
                            "No connected suspicious clusters were detected "
                            "among the accounts assessed in this investigation."
                        )

                    # NETWORK VISUALISATION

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

                    # PDF REPORT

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

            except Exception as error:

                st.error(
                    f"Investigation pipeline failed: {error}"
                )

                st.exception(error)

    # DISPLAY RESULTS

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

        # MODEL RISK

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

        # TRANSACTION BEHAVIOUR

        section_heading("03", "Transaction Behaviour")

        statistics = assessment["transaction_statistics"]

        metrics = [
            ("Incoming Transactions", statistics["in_degree"]),
            ("Outgoing Transactions", statistics["out_degree"]),
            ("Unique Senders", statistics["unique_senders"]),
            ("Unique Receivers", statistics["unique_receivers"])
        ]

        columns = st.columns(4)

        for column, (label, value) in zip(columns, metrics):

            with column:
                st.metric(label, f"{value:,.0f}")

        metrics = [
            ("Total Incoming Amount", statistics["total_incoming"]),
            ("Total Outgoing Amount", statistics["total_outgoing"]),
            ("Total Transactions", statistics["total_transactions"])
        ]

        columns = st.columns(3)

        for column, (label, value) in zip(columns, metrics):

            with column:
                st.metric(label, f"{value:,.2f}")

        # PATTERN ANALYSIS

        section_heading("04", "Transaction Pattern Analysis")

        pattern_col1, pattern_col2 = st.columns(2)

        with pattern_col1:

            with st.container(border=True):

                st.subheader("Fan-in Detection")

                if pattern_analysis["fan_in_detected"]:

                    render_html(
                        '<span class="status-flagged">DETECTED</span>'
                    )

                    st.write(
                        "Incoming activity from multiple accounts."
                    )

                    st.json(
                        pattern_analysis["fan_in_details"]
                    )

                else:

                    render_html(
                        '<span class="status-not-flagged">NOT DETECTED</span>'
                    )

        with pattern_col2:

            with st.container(border=True):

                st.subheader("Fan-out Detection")

                if pattern_analysis["fan_out_detected"]:

                    render_html(
                        '<span class="status-flagged">DETECTED</span>'
                    )

                    st.write(
                        "Outgoing activity to multiple accounts."
                    )

                    st.json(
                        pattern_analysis["fan_out_details"]
                    )

                else:

                    render_html(
                        '<span class="status-not-flagged">NOT DETECTED</span>'
                    )

        # SHAP

        section_heading("05", "Model Explainability — SHAP")

        st.write(
            "Examine the behavioural features contributing most "
            "to each model's prediction."
        )

        display_shap_explanations(
            assessment.get("shap_explanations", {})
        )

        # CONNECTED ACCOUNT INTELLIGENCE

        section_heading("06", "Connected Account Intelligence")

        summary_stats = network_summary[
            "connected_account_statistics"
        ]

        metrics = [
            ("Connected Accounts", summary_stats["total_connected_accounts"]),
            ("Random Forest Flags", summary_stats["random_forest_flagged"]),
            ("XGBoost Flags", summary_stats["xgboost_flagged"]),
            ("Flagged by Both", summary_stats["flagged_by_both"])
        ]

        columns = st.columns(4)

        for column, (label, value) in zip(columns, metrics):

            with column:
                st.metric(label, value)

        if connected_risk is not None and not connected_risk.empty:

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
                        format="percent"
                    ),
                    "xgb_risk_probability": st.column_config.NumberColumn(
                        "XGBoost Risk",
                        format="percent"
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

        # TRANSACTION FLOW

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

            st.markdown("### Investigation Interpretation")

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
            "Model assessments are based on synthetic AMLSim data. "
            "A model flag or transaction pattern is an investigation "
            "indicator, not proof of real-world money-mule activity."
        )


# ==========================================================
# NETWORK INTELLIGENCE
# ==========================================================

elif page == "Network Intelligence":

    investigated_id = st.session_state.get(
        "investigated_account_id"
    )

    page_heading(
        "Network Intelligence",
        (
            f"Explore transaction relationships for account {investigated_id}."
            if investigated_id
            else "Explore transaction relationships generated by an account investigation."
        )
    )

    section_heading("01", "Interactive Transaction Network")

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
                    height=720,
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

            metrics = [
                (
                    "Connected Clusters",
                    cluster_data.get("total_connected_clusters", 0)
                ),
                (
                    "Accounts in Clusters",
                    cluster_data.get("accounts_in_clusters", 0)
                ),
                (
                    "Isolated Suspicious Accounts",
                    len(
                        cluster_data.get(
                            "isolated_suspicious_accounts", []
                        )
                    )
                ),
                (
                    "Flagged by Both Models",
                    cluster_data.get(
                        "total_accounts_flagged_by_both_models", 0
                    )
                )
            ]

            columns = st.columns(4)

            for column, (label, value) in zip(columns, metrics):

                with column:
                    metric_card(label, value)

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

                            st.info(
                                "No member account IDs were provided."
                            )

                        analysis_path = (
                            INVESTIGATION_DIR
                            / (
                                f"cluster_analysis_{investigated_id}_"
                                f"{cluster_id}.json"
                            )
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

                                except (
                                    OSError,
                                    json.JSONDecodeError
                                ) as error:

                                    st.error(
                                        f"Unable to load cluster analysis: {error}"
                                    )

                        else:

                            st.caption(
                                "Detailed analysis file is not available."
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
                    {"Account ID": isolated_accounts},
                    hide_index=True,
                    use_container_width=True
                )

            else:

                st.info(
                    "No isolated suspicious accounts found."
                )

            with st.container(border=True):

                st.markdown("### Cluster Interpretation")

                st.write(
                    cluster_data.get(
                        "interpretation",
                        "No cluster interpretation available."
                    )
                )

            st.caption(
                "Clusters represent candidate suspicious groups based "
                "on the detection methodology. They are not confirmed "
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

if page != "Command Centre":

    st.divider()

    render_html("""
    <div class="footer">
        ◈ MULETRACE &nbsp; | &nbsp;
        FINANCIAL CRIME INTELLIGENCE &nbsp; | &nbsp;
        IBM AMLSIM
    </div>
    """)