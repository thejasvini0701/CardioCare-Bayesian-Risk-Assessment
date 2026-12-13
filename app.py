import math
import joblib
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from pgmpy.inference import VariableElimination


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CardioCare | Heart Health Analytics",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. CUSTOM DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #102A43;
        --navy-light: #173F5F;
        --teal: #087E8B;
        --teal-dark: #05636D;
        --teal-pale: #EAF5F5;
        --page: #F4F7FB;
        --white: #FFFFFF;
        --text: #243B53;
        --muted: #627D98;
        --border: #E1E8F0;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--page);
        color: var(--text);
    }

    .block-container {
        max-width: 1450px;
        /* Keep the complete page heading below Streamlit's top toolbar. */
        padding-top: 2.5rem !important;
        padding-bottom: 2.5rem !important;
    }

    /* Let Streamlit position the sidebar beside the main page. */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102A43 0%, #173F5F 100%) !important;
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    /* Scroll the sidebar contents independently without overlaying the page. */
    [data-testid="stSidebar"] > div:first-child {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        scrollbar-width: thin;
        scrollbar-color: rgba(255,255,255,0.3) transparent;
    }

    [data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
        width: 5px;
    }

    [data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
        background: rgba(255,255,255,0.3);
        border-radius: 10px;
    }

    [data-testid="stSidebar"] * {
        color: #F4F8FC;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.45rem 0.55rem;
        border-radius: 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.09);
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.18);
    }

    .brand-mark {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 0.4rem 0 0.2rem 0;
    }

    .brand-icon {
        width: 43px;
        height: 43px;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(255,255,255,0.13);
        font-size: 23px;
    }

    .brand-name {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: 23px;
        line-height: 1.1;
        font-weight: 800;
        margin: 0;
    }

    .brand-caption {
        color: #B8D2E4;
        font-size: 10px;
        letter-spacing: 1.5px;
        margin-top: 5px;
    }

    .page-banner {
        width: 100%;
        box-sizing: border-box;
        background: linear-gradient(112deg, #102A43 0%, #14566A 68%, #087E8B 100%);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 18px;
        padding: 23px 29px;
        margin: 0 0 13px 0;
        box-shadow: 0 8px 22px rgba(16,42,67,0.09);
    }

    .page-banner-title {
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(27px, 3vw, 36px);
        font-weight: 800;
        letter-spacing: -0.8px;
        line-height: 1.22;
        margin: 0;
    }

    .home-page-banner {
        width: 100%;
        box-sizing: border-box;
        background: linear-gradient(112deg, #102A43 0%, #14566A 68%, #087E8B 100%);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 18px;
        padding: 23px 29px;
        margin: 0 0 13px 0;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 8px 22px rgba(16,42,67,0.09);
        position: relative;
        overflow: hidden;
    }

    .home-page-banner:after {
        content: "";
        position: absolute;
        width: 230px;
        height: 230px;
        right: -45px;
        top: -85px;
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 50%;
        box-shadow: 0 0 0 25px rgba(255,255,255,0.035),
                    0 0 0 50px rgba(255,255,255,0.025);
        pointer-events: none;
    }

    .home-page-banner .page-banner-title,
    .home-page-banner .hero-chip {
        position: relative;
        z-index: 1;
    }

    .home-page-banner .hero-chip {
        display: inline-block;
        width: fit-content;
        color: #E7FFFF;
        background: rgba(255,255,255,0.13);
        border: 1px solid rgba(255,255,255,0.18);
        padding: 7px 12px;
        border-radius: 30px;
        font-size: 11px;
        font-weight: 600;
        margin-top: 14px;
    }

    .page-subtitle {
        color: var(--muted);
        font-size: 15px;
        line-height: 1.65;
        margin: 0 0 1.45rem 0;
    }

    .sidebar-nav-title {
        position: sticky;
        top: 0;
        z-index: 5;
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: 18px;
        font-weight: 800;
        letter-spacing: 1px;
        margin: 0.7rem 0 0.9rem 0;
        padding: 7px 0;
        background: #143650;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        width: 100%;
        gap: 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        width: 100% !important;
        min-height: 48px;
        box-sizing: border-box;
        display: flex;
        align-items: center;
        padding: 0.65rem 0.8rem !important;
        border: 1px solid rgba(255,255,255,0.17) !important;
        border-radius: 11px !important;
        background: rgba(255,255,255,0.045);
        margin: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.13) !important;
        border-color: rgba(255,255,255,0.32) !important;
    }

    .hero {
        background: linear-gradient(115deg, #102A43 0%, #14566A 68%, #087E8B 100%);
        padding: 34px 36px;
        border-radius: 22px;
        color: white;
        margin: 0.3rem 0 1.5rem 0;
        box-shadow: 0 12px 30px rgba(16,42,67,0.12);
    }

    .hero-kicker {
        color: #BDE7E7;
        text-transform: uppercase;
        font-size: 11px;
        letter-spacing: 1.8px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .hero-title {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(27px, 3vw, 39px);
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 10px 0;
    }

    .hero-copy {
        color: #E0F0F4;
        font-size: 15px;
        line-height: 1.7;
        max-width: 720px;
        margin: 0;
    }

    .hero-chip {
        display: inline-block;
        color: #E7FFFF;
        background: rgba(255,255,255,0.13);
        border: 1px solid rgba(255,255,255,0.18);
        padding: 7px 12px;
        border-radius: 30px;
        font-size: 11px;
        font-weight: 600;
        margin-top: 18px;
    }

    .section-heading {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 20px;
        font-weight: 800;
        margin: 1.1rem 0 0.25rem 0;
    }

    .section-caption {
        color: var(--muted);
        font-size: 13px;
        margin-bottom: 1rem;
    }

    .info-card {
        background: white;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 21px;
        min-height: 132px;
        box-shadow: 0 4px 14px rgba(16,42,67,0.035);
    }

    .info-card .card-icon {
        font-size: 21px;
        margin-bottom: 12px;
    }

    .info-card .card-title {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 15px;
        font-weight: 800;
        margin-bottom: 7px;
    }

    .info-card .card-copy {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.6;
    }

    .metric-card {
        background: white;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 17px 19px;
        box-shadow: 0 4px 14px rgba(16,42,67,0.035);
        min-height: 105px;
    }

    .metric-label {
        color: var(--muted);
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .metric-value {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 25px;
        font-weight: 800;
        line-height: 1.2;
    }

    .metric-note {
        color: #829AB1;
        font-size: 11px;
        margin-top: 5px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 17px 19px;
        box-shadow: 0 4px 14px rgba(16,42,67,0.035);
    }

    div[data-testid="stMetric"] label {
        color: var(--muted);
        font-weight: 600;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: white;
        border-radius: 16px;
        border-color: var(--border);
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: var(--teal);
        color: white;
        border: 0;
        border-radius: 10px;
        min-height: 45px;
        font-weight: 700;
        transition: 0.2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: var(--teal-dark);
        color: white;
        border: 0;
        box-shadow: 0 5px 13px rgba(8,126,139,0.18);
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 9px;
        border-color: #D6E0EA;
        background: white;
    }

    [data-testid="stProgressBar"] > div > div {
        background: var(--teal);
    }

    .result-panel {
        background: linear-gradient(135deg, #EAF5F5 0%, #F7FBFC 100%);
        border: 1px solid #CDE7E8;
        border-radius: 17px;
        padding: 21px;
        margin-top: 12px;
    }

    .result-label {
        color: #52727D;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .result-number {
        color: #075E68;
        font-family: 'Manrope', sans-serif;
        font-size: 31px;
        font-weight: 800;
    }

    .soft-note {
        background: #F0F6FA;
        border-left: 4px solid #087E8B;
        border-radius: 8px;
        padding: 13px 16px;
        color: #486581;
        font-size: 13px;
        line-height: 1.6;
        margin: 12px 0;
    }

    .footer {
        text-align: center;
        color: #829AB1;
        font-size: 12px;
        padding: 22px 0 5px 0;
        line-height: 1.8;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif;
        color: var(--navy);
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }


    /* Premium dashboard refinements */
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        transition: background 0.2s ease, border-color 0.2s ease;
    }

    .hero {
        position: relative;
        overflow: hidden;
        min-height: 150px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin-top: 0;
    }

    .hero-kicker {
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(28px, 3.2vw, 40px);
        font-weight: 800;
        letter-spacing: -0.8px;
        text-transform: none;
        margin: 0;
    }

    .hero-chip {
        margin-top: 14px;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 270px;
        height: 270px;
        right: -55px;
        top: -90px;
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,0.035),
                    0 0 0 58px rgba(255,255,255,0.025);
        pointer-events: none;
    }

    .hero-content { position: relative; z-index: 1; max-width: 790px; }

    .workflow-wrap {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 5px 18px rgba(16,42,67,0.04);
    }

    .workflow-step {
        background: #F4FAFB;
        border: 1px solid #DCEEEF;
        border-radius: 13px;
        padding: 17px 12px;
        text-align: center;
        min-height: 125px;
    }

    .workflow-icon { font-size: 25px; margin-bottom: 8px; }
    .workflow-title { color: var(--navy); font-weight: 800; font-size: 14px; }
    .workflow-copy { color: var(--muted); font-size: 11px; margin-top: 5px; line-height: 1.45; }

    .page-divider {
        height: 1px;
        background: linear-gradient(90deg, #DCE8EF, transparent);
        margin: 24px 0;
    }

    .result-panel { min-height: 118px; }

    .about-banner {
        background: linear-gradient(115deg, #EAF5F5, #F7FAFD);
        border: 1px solid #D7E9EA;
        border-radius: 17px;
        padding: 22px 24px;
        color: #36566A;
        line-height: 1.75;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #EAF0F5;
        border-radius: 12px;
        padding: 6px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 15px;
    }

    .stTabs [aria-selected="true"] {
        background: white !important;
        color: var(--teal) !important;
    }

    /* Natural page scrolling: the main content must not be trapped in the viewport. */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        height: auto !important;
        min-height: 100% !important;
        overflow-y: auto !important;
    }

    [data-testid="stMain"] {
        overflow-x: hidden !important;
    }

    [data-testid="stMainBlockContainer"] {
        min-height: calc(100vh - 2rem);
        padding-bottom: 3rem !important;
    }

    /* Sidebar brand without an icon; align all navigation borders equally. */
    .brand-mark-text-only {
        min-height: 58px;
        padding: 0.55rem 0 0.65rem 0;
        margin-left: 2px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: stretch !important;
        gap: 9px !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label {
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        margin: 0 !important;
        border: 1px solid rgba(255,255,255,0.20) !important;
        border-radius: 11px !important;
        padding: 0.72rem 0.85rem !important;
        background: rgba(255,255,255,0.045) !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label > div:first-child {
        flex: 0 0 auto;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:hover {
        background: rgba(255,255,255,0.13) !important;
        border-color: rgba(255,255,255,0.38) !important;
    }

    /* Match Home KPI cards to the metric-card appearance used throughout. */
    [data-testid="stMetric"] {
        min-height: 132px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .workflow-wrap {
        padding: 0;
        border: 0;
        background: transparent;
        box-shadow: none;
    }

    /* =====================================================
       FINAL LAYOUT FIX: independently scrollable main page,
       stationary sidebar
       ===================================================== */

    /* Lock only the outer application viewport. The main content below
       receives its own vertical scrollbar. */
    html, body {
        height: 100% !important;
        min-height: 100% !important;
        overflow: hidden !important;
    }

    [data-testid="stAppViewContainer"] {
        height: 100vh !important;
        min-height: 100vh !important;
        overflow: hidden !important;
        display: flex !important;
        align-items: stretch !important;
    }

    /* The main page is the scrolling region, not the whole browser body. */
    [data-testid="stMain"] {
        height: 100vh !important;
        min-height: 0 !important;
        min-width: 0 !important;
        flex: 1 1 auto !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior: contain;
        scrollbar-width: thin;
    }

    [data-testid="stMain"] > div {
        min-height: 100% !important;
    }

    [data-testid="stMainBlockContainer"],
    .main .block-container,
    [data-testid="stMain"] .block-container {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
        padding-left: clamp(1.25rem, 3vw, 3rem) !important;
        padding-right: clamp(1.25rem, 3vw, 3rem) !important;
        padding-top: 2.5rem !important;
        padding-bottom: 3rem !important;
    }

    /* Keep the sidebar stationary while the main document scrolls. */
    [data-testid="stSidebar"] {
        position: sticky !important;
        top: 0 !important;
        align-self: stretch !important;
        height: 100vh !important;
        min-height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
        flex: 0 0 auto !important;
        z-index: 100 !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }

    /* Prevent the banner and form from exceeding the main content width. */
    .page-banner,
    .page-subtitle,
    [data-testid="stForm"],
    [data-testid="stVerticalBlockBorderWrapper"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
    }

    /* Keep two-column forms inside the available content width. */
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        gap: 1rem !important;
    }

    [data-testid="stForm"] [data-testid="column"] {
        min-width: 0 !important;
        box-sizing: border-box !important;
    }

    [data-testid="stForm"] input,
    [data-testid="stForm"] [data-baseweb="select"],
    [data-testid="stForm"] [data-baseweb="input"] {
        max-width: 100% !important;
        box-sizing: border-box !important;
    }

    @media (max-width: 850px) {
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }
        [data-testid="stForm"] [data-testid="column"] {
            min-width: min(100%, 280px) !important;
            flex: 1 1 100% !important;
        }
        .page-banner { padding: 20px 22px !important; }
        .page-banner-title { font-size: clamp(23px, 5vw, 32px) !important; }
    }

    @media (max-width: 700px) {
        .hero { padding: 25px 22px; min-height: 210px; }
        .block-container { padding-top: 2rem !important; }
        .page-title { font-size: 28px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. REUSABLE UI HELPERS
# =========================================================

def page_header(kicker, title, subtitle):
    """Render a wide title banner with its supporting description below."""
    st.markdown(
        f"""
        <div class="page-banner">
            <div class="page-banner-title">{title}</div>
        </div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title, caption=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(
            f'<div class="section-caption">{caption}</div>',
            unsafe_allow_html=True,
        )


def info_card(icon, title, description):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-icon">{icon}</div>
            <div class="card-title">{title}</div>
            <div class="card-copy">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 4. LOAD MODEL AND DATASET
# =========================================================

@st.cache_resource
def load_model():
    loaded_model = joblib.load("bayesian_model.pkl")
    return loaded_model, VariableElimination(loaded_model)


@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/cleaned_heart_disease.csv")


try:
    model, inference = load_model()
    df = load_dataset()
except Exception as error:
    st.error("Unable to load the model or dataset.")
    st.info(
        "Check that bayesian_model.pkl is beside app.py and "
        "cleaned_heart_disease.csv is inside the dataset folder."
    )
    st.exception(error)
    st.stop()


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark brand-mark-text-only">
            <div>
                <div class="brand-name">CardioCare</div>
                <div class="brand-caption">HEART HEALTH ANALYTICS</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("<div class='sidebar-nav-title'>NAVIGATION</div>", unsafe_allow_html=True)

    page = st.radio(
        "",
        [
            "Home",
            "Risk Assessment",
            "Analytics",
            "About",
        ],
        format_func=lambda item: {
            "Home": "⌂  Home",
            "Risk Assessment": "♡  Risk Assessment",
            "Analytics": "▥  Analytics",
            "About": "ⓘ  About",
        }[item],
        label_visibility="collapsed",
    )



# =========================================================
# 6. HOME PAGE
# =========================================================

# Home-only scroll correction. Other pages keep their existing layout and CSS.
if page == "Home":
    st.markdown(
        """
        <style>
        /* Keep the application viewport fixed while the Home content scrolls. */
        [data-testid="stAppViewContainer"] {
            height: 100vh !important;
            min-height: 100vh !important;
            overflow: hidden !important;
        }

        [data-testid="stMain"] {
            height: 100vh !important;
            min-height: 0 !important;
            max-height: 100vh !important;
            overflow-y: scroll !important;
            overflow-x: hidden !important;
            overscroll-behavior-y: contain !important;
            -webkit-overflow-scrolling: touch;
        }

        [data-testid="stMain"] > div,
        [data-testid="stMain"] [data-testid="stMainBlockContainer"] {
            height: auto !important;
            min-height: max-content !important;
            overflow: visible !important;
        }

        [data-testid="stMain"] [data-testid="stMainBlockContainer"] {
            padding-bottom: 4rem !important;
        }

        /* The sidebar stays in its existing fixed-height column. */
        [data-testid="stSidebar"] {
            height: 100vh !important;
            max-height: 100vh !important;
            overflow: hidden !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

if page == "Home":
    # Match the Home banner exactly to the title/KPI banner used on other pages.
    st.markdown(
        """
        <div class="home-page-banner">
            <div class="page-banner-title">Welcome to CardioCare</div>
            <span class="hero-chip">BAYESIAN NETWORK · DATA ANALYTICS · STREAMLIT</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header(
        "Overview",
        "A quick overview of the dataset and the model used in this application.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Dataset records", f"{len(df):,}", "Cleaned dataset")
    with c2:
        st.metric("Input features", "13", "Patient attributes")
    with c3:
        st.metric("Model algorithm", "Bayesian", "Probabilistic network")

    st.write("")
    section_header(
        "How CardioCare works",
        "A simple view of the process behind the model output.",
    )
    with st.container(border=True):
        w1, wa, w2, wb, w3 = st.columns([3, 0.45, 3, 0.45, 3])
        with w1:
            st.markdown("<div class='workflow-step'><div class='workflow-icon'>📋</div><div class='workflow-title'>Patient attributes</div><div class='workflow-copy'>13 selected input features</div></div>", unsafe_allow_html=True)
        with wa:
            st.markdown('<div style="text-align:center;padding-top:36px;color:#087E8B;font-size:24px">→</div>', unsafe_allow_html=True)
        with w2:
            st.markdown("<div class='workflow-step'><div class='workflow-icon'>🧠</div><div class='workflow-title'>Bayesian Network</div><div class='workflow-copy'>Probabilistic inference</div></div>", unsafe_allow_html=True)
        with wb:
            st.markdown('<div style="text-align:center;padding-top:36px;color:#087E8B;font-size:24px">→</div>', unsafe_allow_html=True)
        with w3:
            st.markdown("<div class='workflow-step'><div class='workflow-icon'>📊</div><div class='workflow-title'>Probability output</div><div class='workflow-copy'>Estimated class probabilities</div></div>", unsafe_allow_html=True)


# 7. RISK ASSESSMENT PAGE
# =========================================================

elif page == "Risk Assessment":
    page_header(
        "",
        "Heart disease risk assessment",
        "Enter the available attributes below to explore the probability "
        "estimated by the trained Bayesian Network.",
    )



    with st.form("patient_form"):
        with st.container(border=True):
            st.markdown("### 01 · Basic patient details")
            st.caption("General attributes and selected health measurements.")

            col1, col2 = st.columns(2, gap="large")

            with col1:
                age = st.number_input(
                    "Age (years)",
                    min_value=1,
                    max_value=100,
                    value=40,
                )
                sex = st.selectbox("Sex", ["Female", "Male"])

                cp_options = {
                    "Typical Angina": 1,
                    "Atypical Angina": 2,
                    "Non-anginal Pain": 3,
                    "Asymptomatic": 4,
                }
                cp_label = st.selectbox(
                    "Chest Pain Type",
                    list(cp_options.keys()),
                )
                cp = cp_options[cp_label]

            with col2:
                trestbps = st.number_input(
                    "Resting Blood Pressure (mm Hg)",
                    min_value=50,
                    max_value=250,
                    value=120,
                )
                chol = st.number_input(
                    "Cholesterol Level (mg/dl)",
                    min_value=100,
                    max_value=600,
                    value=200,
                )
                fbs = st.selectbox(
                    "Fasting Blood Sugar > 120 mg/dl",
                    ["No", "Yes"],
                )

        st.write("")
        with st.container(border=True):
            st.markdown("### 02 · Heart test details")
            st.caption("Additional attributes used by the model.")

            col3, col4 = st.columns(2, gap="large")

            with col3:
                ecg_options = {
                    "Normal": 0,
                    "ST-T Wave Abnormality": 1,
                    "Left Ventricular Hypertrophy": 2,
                }
                ecg_label = st.selectbox(
                    "Resting ECG Results",
                    list(ecg_options.keys()),
                )
                restecg = ecg_options[ecg_label]

                thalach = st.number_input(
                    "Maximum Heart Rate",
                    min_value=50,
                    max_value=250,
                    value=150,
                )
                exang = st.selectbox(
                    "Exercise Induced Angina",
                    ["No", "Yes"],
                )

            with col4:
                oldpeak = st.number_input(
                    "Oldpeak",
                    min_value=0.0,
                    max_value=10.0,
                    value=1.0,
                    step=0.1,
                )

                slope_options = {
                    "Upsloping": 1,
                    "Flat": 2,
                    "Downsloping": 3,
                }
                slope_label = st.selectbox(
                    "Slope",
                    list(slope_options.keys()),
                )
                slope = slope_options[slope_label]

                ca = st.selectbox(
                    "Number of Major Vessels",
                    [0, 1, 2, 3],
                )

                thal_options = {
                    "Normal": 3,
                    "Fixed Defect": 6,
                    "Reversible Defect": 7,
                }
                thal_label = st.selectbox(
                    "Thalassemia",
                    list(thal_options.keys()),
                )
                thal = thal_options[thal_label]

        st.write("")
        predict_button = st.form_submit_button(
            "Calculate model estimate",
            use_container_width=True,
        )

    if predict_button:
        # Convert continuous values into the same groups used in training.
        age_group = 0 if age <= 40 else 1 if age <= 55 else 2
        bp_group = 0 if trestbps <= 120 else 1 if trestbps <= 140 else 2
        chol_group = 0 if chol <= 200 else 1 if chol <= 240 else 2
        thalach_group = 0 if thalach <= 100 else 1 if thalach <= 150 else 2
        oldpeak_group = 0 if oldpeak <= 1 else 1 if oldpeak <= 2 else 2

        evidence = {
            "age": age_group,
            "sex": 1 if sex == "Male" else 0,
            "cp": cp,
            "trestbps": bp_group,
            "chol": chol_group,
            "fbs": 1 if fbs == "Yes" else 0,
            "restecg": restecg,
            "thalach": thalach_group,
            "exang": 1 if exang == "Yes" else 0,
            "oldpeak": oldpeak_group,
            "slope": slope,
            "ca": float(ca),
            "thal": float(thal),
        }

        try:
            result = inference.query(
                variables=["heart_disease"],
                evidence=evidence,
            )

            probability = float(result.values[1] * 100)
            no_disease_probability = 100 - probability

            st.write("")
            section_header(
                "Model output",
                "The values below show the probability distribution returned by the model.",
            )

            r1, r2 = st.columns(2, gap="large")
            with r1:
                st.markdown(
                    f"""
                    <div class="result-panel">
                        <div class="result-label">Estimated heart disease probability</div>
                        <div class="result-number">{probability:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r2:
                st.markdown(
                    f"""
                    <div class="result-panel">
                        <div class="result-label">Estimated no-disease probability</div>
                        <div class="result-number">{no_disease_probability:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.markdown("**Probability distribution**")
            st.progress(
                min(100, max(0, int(round(probability)))),
                text=f"Heart disease class probability: {probability:.2f}%",
            )
            st.caption(
                "The two probabilities are complementary outputs from the model. "
                "They should be interpreted only as an educational demonstration."
            )

            st.markdown(
                """
                <div class="soft-note">
                    <b>Important:</b> This output is generated by an academic
                    Bayesian Network using the supplied dataset and model.
                    It is not a diagnosis, a clinically validated risk score,
                    or medical advice. For health concerns, speak with a
                    qualified healthcare professional.
                </div>
                """,
                unsafe_allow_html=True,
            )

        except Exception as error:
            st.error("Unable to generate the prediction.")
            st.exception(error)


# =========================================================
# 8. ANALYTICS PAGE
# =========================================================

elif page == "Analytics":
    page_header(
        "",
        "Heart disease analytics",
        "Explore the cleaned dataset through visual summaries and "
        "a diagram of the Bayesian Network used by CardioCare.",
    )

    # Dataset summary metrics
    total_records = len(df)
    disease_count = int((df["heart_disease"] == 1).sum())
    no_disease_count = int((df["heart_disease"] == 0).sum())
    avg_age = float(df["age"].mean())

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total records", f"{total_records:,}")
    with m2:
        st.metric("Disease class", f"{disease_count:,}")
    with m3:
        st.metric("No-disease class", f"{no_disease_count:,}")
    with m4:
        st.metric("Average age", f"{avg_age:.1f}")

    st.write("")
    section_header(
        "Bayesian Network structure",
        "The diagram displays the model structure defined in the project.",
    )

    nodes = [
        "Heart Disease",
        "Age",
        "Sex",
        "Chest Pain",
        "Blood Pressure",
        "Cholesterol",
        "Fasting Sugar",
        "Resting ECG",
        "Max Heart Rate",
        "Exercise Angina",
        "Oldpeak",
        "Slope",
        "Major Vessels",
        "Thalassemia",
    ]

    edges = [
        ("Heart Disease", "Age"),
        ("Heart Disease", "Sex"),
        ("Heart Disease", "Chest Pain"),
        ("Heart Disease", "Blood Pressure"),
        ("Heart Disease", "Cholesterol"),
        ("Heart Disease", "Fasting Sugar"),
        ("Heart Disease", "Resting ECG"),
        ("Heart Disease", "Max Heart Rate"),
        ("Heart Disease", "Exercise Angina"),
        ("Heart Disease", "Oldpeak"),
        ("Heart Disease", "Slope"),
        ("Heart Disease", "Major Vessels"),
        ("Heart Disease", "Thalassemia"),
    ]

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    # Radial layout makes the central target and connected attributes easier to read.
    positions = {"Heart Disease": (0, 0)}
    feature_nodes = nodes[1:]
    radius = 2.8

    for index, node in enumerate(feature_nodes):
        angle = (2 * math.pi * index / len(feature_nodes)) + math.pi / 2
        positions[node] = (
            radius * math.cos(angle),
            radius * math.sin(angle),
        )

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    nx.draw_networkx_edges(
        graph,
        positions,
        ax=ax,
        edge_color="#8CA6B8",
        width=1.5,
        arrows=True,
        arrowsize=16,
        connectionstyle="arc3,rad=0.04",
        min_source_margin=18,
        min_target_margin=18,
    )

    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=["Heart Disease"],
        node_color="#087E8B",
        node_size=4300,
        edgecolors="#05636D",
        linewidths=2,
        ax=ax,
    )

    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=feature_nodes,
        node_color="#EAF5F5",
        node_size=2500,
        edgecolors="#78BFC2",
        linewidths=1.5,
        ax=ax,
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        font_size=8,
        font_weight="bold",
        font_color="#173F5F",
        ax=ax,
    )

    ax.set_title(
        "Bayesian Network Architecture",
        fontsize=16,
        fontweight="bold",
        color="#102A43",
        pad=20,
    )
    ax.axis("off")
    fig.tight_layout()
    with st.container(border=True):
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.write("")
    section_header(
        "Dataset analysis dashboard",
        "Explore the distribution of the target class and selected attributes.",
    )

    # Four analytics charts use identical card widths and figure dimensions.
    # The layout is deliberately two charts per row: top two, bottom two.
    chart1, chart2 = st.columns(2, gap="large")

    def style_analytics_axis(ax, title, xlabel, ylabel):
        ax.set_title(title, color="#102A43", fontweight="bold", fontsize=12, pad=12)
        ax.set_xlabel(xlabel, color="#486581", fontsize=9)
        ax.set_ylabel(ylabel, color="#486581", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#DCE5ED")
        ax.tick_params(colors="#627D98", labelsize=8)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)

    def show_analytics_chart(column, heading, draw_chart):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {heading}")
                fig, ax = plt.subplots(figsize=(6.2, 3.35))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#FFFFFF")
                draw_chart(ax)
                fig.tight_layout(pad=1.5)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    def draw_disease_distribution(ax):
        disease_counts = (
            df["heart_disease"]
            .map({0: "No Disease", 1: "Disease"})
            .value_counts()
            .reindex(["No Disease", "Disease"])
            .fillna(0)
        )
        bars = ax.bar(
            disease_counts.index,
            disease_counts.values,
            color=["#8DB9D8", "#087E8B"],
            width=0.55,
        )
        style_analytics_axis(ax, "Heart disease distribution", "Target class", "Records")
        ax.bar_label(bars, padding=3, fontsize=9, color="#173F5F")

    def draw_age_distribution(ax):
        ax.hist(df["age"].dropna(), bins=10, color="#087E8B", edgecolor="white")
        style_analytics_axis(ax, "Age distribution", "Age (years)", "Records")

    def draw_cholesterol_distribution(ax):
        ax.hist(df["chol"].dropna(), bins=12, color="#4D9DA6", edgecolor="white")
        style_analytics_axis(ax, "Cholesterol distribution", "Cholesterol level", "Records")

    def draw_disease_by_sex(ax):
        sex_data = df.copy()
        sex_data["sex"] = sex_data["sex"].map({0: "Female", 1: "Male"})
        sex_data["heart_disease"] = sex_data["heart_disease"].map({
            0: "No Disease",
            1: "Disease",
        })
        sex_counts = pd.crosstab(sex_data["sex"], sex_data["heart_disease"])
        sex_counts = sex_counts.reindex(index=["Female", "Male"], fill_value=0)
        sex_counts = sex_counts.reindex(columns=["No Disease", "Disease"], fill_value=0)
        sex_counts.plot(
            kind="bar",
            ax=ax,
            color=["#8DB9D8", "#087E8B"],
            width=0.65,
            rot=0,
        )
        style_analytics_axis(ax, "Heart disease by sex", "Sex", "Records")
        ax.legend(frameon=False, fontsize=8)

    # Top row
    show_analytics_chart(chart1, "Heart disease distribution", draw_disease_distribution)
    show_analytics_chart(chart2, "Age distribution", draw_age_distribution)

    # Bottom row
    chart3, chart4 = st.columns(2, gap="large")
    show_analytics_chart(chart3, "Cholesterol distribution", draw_cholesterol_distribution)
    show_analytics_chart(chart4, "Heart disease by sex", draw_disease_by_sex)

    st.caption(
        "Dataset source: UCI Machine Learning Repository – Heart Disease Dataset."
    )


# =========================================================
# 9. ABOUT PAGE
# =========================================================

elif page == "About":
    page_header(
        "",
        "The idea behind CardioCare",
        "A student project demonstrating how probabilistic machine learning "
        "can be connected to an interactive data application.",
    )

    st.markdown(
        """
        <div class="about-banner">
            <b style="color:#102A43;font-size:17px">Project objective</b><br>
            CardioCare is an academic machine learning project designed to
            demonstrate how a Bayesian Network can estimate heart disease
            probability from selected health attributes. The application
            combines model inference with dataset visualizations in one
            interactive interface.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    section_header(
        "Technologies used",
        "The tools and libraries used to develop the application.",
    )

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        info_card("🐍", "Python", "Core programming language.")
    with t2:
        info_card("▦", "Streamlit", "Interactive web application.")
    with t3:
        info_card("🧠", "pgmpy", "Bayesian Network modelling and inference.")
    with t4:
        info_card("📊", "Pandas", "Dataset processing and analysis.")

    st.write("")
    t5, t6, t7, t8 = st.columns(4)
    with t5:
        info_card("⌘", "NetworkX", "Network structure visualization.")
    with t6:
        info_card("📈", "Matplotlib", "Data charts and plots.")
    with t7:
        info_card("💾", "Joblib", "Saving and loading the trained model.")
    with t8:
        info_card("🗂️", "UCI Dataset", "Heart Disease dataset source.")

    st.write("")
    with st.container(border=True):
        section_header("Dataset information")
        st.write(
            "The project uses the Cleveland subset of the UCI Heart Disease "
            "dataset. The application loads the cleaned CSV file containing "
            f"{len(df):,} records and 13 input features."
        )

    st.write("")
    with st.container(border=True):
        section_header("Model information")
        st.write(
            "A Discrete Bayesian Network is trained using the Bayesian "
            "Estimator with a BDeu prior. Continuous attributes are grouped "
            "into categories before model training. Variable Elimination "
            "is used to perform probabilistic inference."
        )

    st.write("")
    section_header(
        "Application workflow",
        "How the main parts of the project connect.",
    )
    a1, a2, a3 = st.columns(3, gap="large")
    with a1:
        info_card("01", "Prepare data", "Clean and discretize the dataset features for model training.")
    with a2:
        info_card("02", "Train the network", "Fit the Discrete Bayesian Network using the selected estimator.")
    with a3:
        info_card("03", "Explore inference", "Provide evidence and inspect the returned probability distribution.")

    st.write("")
    st.warning(
        "Medical disclaimer: CardioCare is an academic demonstration project. "
        "Its predictions are not medical advice, a diagnosis or a clinically "
        "validated risk assessment. Consult a qualified healthcare professional "
        "for medical concerns."
    )
