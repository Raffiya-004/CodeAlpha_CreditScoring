"""
CodeAlpha Credit Scoring Model — Streamlit Web Application
============================================================
A professional ML-powered credit scoring application featuring:
  • Data exploration & visualization
  • Multi-model training & evaluation
  • Interactive prediction interface
  
Author: CodeAlpha ML Intern
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import joblib
import time

# Project imports
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import (
    load_and_clean_data, handle_missing_values,
    engineer_features, split_data, preprocess_pipeline
)
from utils.visualizations import (
    plot_confusion_matrix, plot_roc_curve, plot_roc_curves_comparison,
    plot_feature_importance, plot_dataset_distributions,
    plot_target_distribution, plot_correlation_heatmap,
    plot_metrics_comparison
)
from models.train_models import get_models, evaluate_model, train_and_save_models
from dataset.generate_dataset import generate_credit_dataset

# =============================================================================
#  PAGE CONFIG & CUSTOM CSS
# =============================================================================
st.set_page_config(
    page_title="Credit Scoring Model | CodeAlpha",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ==========================================================
       FORCE DARK BACKGROUND ON ENTIRE APP
       ========================================================== */
    html, body, [data-testid="stAppViewContainer"],
    [data-testid="stApp"], .stApp,
    .main, .main .block-container,
    [data-testid="stAppViewBlockContainer"] {
        background-color: #0f0f23 !important;
        color: #E5E7EB !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Top header bar */
    [data-testid="stHeader"] {
        background-color: #0f0f23 !important;
    }

    /* Bottom & deploy bar */
    [data-testid="stBottom"],
    [data-testid="stStatusWidget"],
    [data-testid="stToolbar"] {
        background-color: #0f0f23 !important;
    }

    /* ==========================================================
       GLOBAL TEXT COLOR OVERRIDES
       ========================================================== */
    .stApp p, .stApp span, .stApp label, .stApp div,
    .stApp td, .stApp th, .stApp li {
        color: #E5E7EB !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    .stApp strong, .stApp b {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* ==========================================================
       SIDEBAR – FULLY DARK
       ========================================================== */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #0a0a1a 0%, #0f1629 50%, #0a0a1a 100%) !important;
        border-right: 1px solid rgba(0, 212, 170, 0.15);
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #00d4aa !important;
    }
    section[data-testid="stSidebar"] h5,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div {
        color: #E5E7EB !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(0, 212, 170, 0.15) !important;
    }

    /* ==========================================================
       WIDGET LABELS – ALL TYPES
       ========================================================== */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stWidgetLabel"],
    .stSelectbox label, .stMultiSelect label,
    .stSlider label, .stNumberInput label,
    .stTextInput label, .stTextArea label,
    .stRadio label, .stCheckbox label {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* ==========================================================
       NUMBER INPUTS
       ========================================================== */
    [data-testid="stNumberInput"] input,
    .stNumberInput input {
        background-color: #1a1a3e !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(0, 212, 170, 0.2) !important;
        border-radius: 8px !important;
    }
    [data-testid="stNumberInput"] button,
    .stNumberInput button {
        background-color: #1a1a3e !important;
        color: #FFFFFF !important;
        border-color: rgba(0, 212, 170, 0.2) !important;
    }

    /* ==========================================================
       TEXT INPUTS
       ========================================================== */
    .stTextInput input, .stTextArea textarea {
        background-color: #1a1a3e !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(0, 212, 170, 0.2) !important;
    }

    /* ==========================================================
       SELECTBOX / DROPDOWN
       ========================================================== */
    [data-baseweb="select"] {
        background-color: #1a1a3e !important;
    }
    [data-baseweb="select"] > div {
        background-color: #1a1a3e !important;
        border-color: rgba(0, 212, 170, 0.2) !important;
        color: #FFFFFF !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div {
        color: #FFFFFF !important;
    }
    /* Dropdown menu */
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: #1a1a3e !important;
        border: 1px solid rgba(0, 212, 170, 0.2) !important;
    }
    ul[role="listbox"] li,
    [data-baseweb="menu"] li,
    [role="option"] {
        color: #FFFFFF !important;
        background-color: #1a1a3e !important;
    }
    [role="option"]:hover,
    ul[role="listbox"] li:hover {
        background-color: #2a2a5e !important;
    }

    /* ==========================================================
       SLIDER
       ========================================================== */
    .stSlider [data-testid="stThumbValue"],
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"] {
        color: #E5E7EB !important;
        font-weight: 500 !important;
    }
    [data-baseweb="slider"] div[role="slider"] {
        background-color: #00d4aa !important;
    }

    /* ==========================================================
       RADIO BUTTONS
       ========================================================== */
    .stRadio [data-testid="stMarkdownContainer"] p,
    .stRadio div[role="radiogroup"] label span,
    .stRadio div[role="radiogroup"] label p {
        color: #E5E7EB !important;
        font-weight: 500 !important;
    }

    /* ==========================================================
       TABS
       ========================================================== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #E5E7EB !important;
        font-weight: 600 !important;
        border-radius: 8px;
        padding: 8px 16px;
        background-color: transparent !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #00d4aa !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-border"],
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #00d4aa !important;
    }

    /* ==========================================================
       DATAFRAMES & TABLES
       ========================================================== */
    .stDataFrame, .stTable,
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        color: #E5E7EB !important;
    }
    .stDataFrame iframe {
        border-radius: 8px;
    }

    /* ==========================================================
       BUTTONS
       ========================================================== */
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #00d4aa, #0ea5e9) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
    }
    .stButton > button {
        color: #FFFFFF !important;
        border-color: rgba(0, 212, 170, 0.3) !important;
    }

    /* ==========================================================
       ALERTS (info, warning, success, error boxes)
       ========================================================== */
    .stAlert p,
    [data-testid="stAlert"] p {
        font-weight: 500 !important;
    }

    /* ==========================================================
       EXPANDER
       ========================================================== */
    [data-testid="stExpander"] {
        background-color: #1a1a3e !important;
        border-color: rgba(0, 212, 170, 0.15) !important;
    }
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* ==========================================================
       MARKDOWN CONTAINERS
       ========================================================== */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {
        color: #E5E7EB !important;
    }
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] b {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* ==========================================================
       HORIZONTAL RULE
       ========================================================== */
    .stApp hr {
        border-color: rgba(0, 212, 170, 0.15) !important;
    }

    /* ==========================================================
       HERO HEADER
       ========================================================== */
    .hero-header {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 40%, #0f2027 100%);
        border: 1px solid rgba(0, 212, 170, 0.2);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(0, 212, 170, 0.06), transparent 60%),
                    radial-gradient(circle at 70% 50%, rgba(14, 165, 233, 0.04), transparent 60%);
        pointer-events: none;
    }
    .hero-header h1 {
        font-size: 2.2rem;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #00d4aa, #0ea5e9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .hero-header p {
        color: #E5E7EB !important;
        font-size: 1.05rem;
        line-height: 1.7;
        font-weight: 400;
    }
    .hero-header p strong {
        color: #00d4aa !important;
        -webkit-text-fill-color: #00d4aa;
        font-weight: 700 !important;
    }

    /* ==========================================================
       GLASS CARDS
       ========================================================== */
    .glass-card {
        background: linear-gradient(135deg, rgba(15, 15, 35, 0.9), rgba(26, 26, 62, 0.7));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(0, 212, 170, 0.12);
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(0, 212, 170, 0.3);
        box-shadow: 0 4px 30px rgba(0, 212, 170, 0.08);
    }
    .glass-card h3 {
        color: #00d4aa !important;
        -webkit-text-fill-color: #00d4aa !important;
        font-weight: 700 !important;
        margin-bottom: 0.8rem;
    }
    .glass-card p {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        line-height: 1.7;
        font-weight: 400;
    }
    .glass-card li {
        color: #E5E7EB !important;
        -webkit-text-fill-color: #E5E7EB !important;
        line-height: 1.8;
        font-weight: 400;
    }
    .glass-card strong {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* ==========================================================
       METRIC CARDS
       ========================================================== */
    .metric-card {
        background: linear-gradient(135deg, #0f0f23, #1a1a3e);
        border: 1px solid rgba(0, 212, 170, 0.15);
        border-radius: 12px;
        padding: 1.2rem 1rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 212, 170, 0.12);
    }
    .metric-card .metric-value {
        font-size: 1.8rem;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #00d4aa, #0ea5e9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .metric-label {
        color: #E5E7EB !important;
        -webkit-text-fill-color: #E5E7EB !important;
        font-size: 0.85rem;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 0.3rem;
    }

    /* ==========================================================
       PREDICTION RESULT
       ========================================================== */
    .prediction-result {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1.5rem 0;
        animation: fadeInUp 0.6s ease-out;
    }
    .prediction-result.creditworthy {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15), rgba(34, 197, 94, 0.03));
        border: 2px solid rgba(34, 197, 94, 0.5);
    }
    .prediction-result.not-creditworthy {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(239, 68, 68, 0.03));
        border: 2px solid rgba(239, 68, 68, 0.5);
    }
    .prediction-result .verdict {
        font-size: 1.8rem;
        font-weight: 800 !important;
        margin-bottom: 0.5rem;
    }
    .prediction-result .confidence {
        font-size: 1.1rem;
        color: #E5E7EB !important;
        -webkit-text-fill-color: #E5E7EB !important;
        font-weight: 500 !important;
    }
    .prediction-result .confidence strong {
        font-size: 2.5rem;
    }
    .prediction-result p {
        color: #E5E7EB !important;
        -webkit-text-fill-color: #E5E7EB !important;
        font-weight: 400 !important;
        line-height: 1.6;
    }
    .prediction-result p strong {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* ==========================================================
       SECTION HEADERS
       ========================================================== */
    .section-header {
        font-size: 1.3rem;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(0, 212, 170, 0.3);
        margin-bottom: 1.2rem;
    }

    /* ==========================================================
       TECH BADGES
       ========================================================== */
    .tech-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(0, 212, 170, 0.15), rgba(14, 165, 233, 0.1));
        border: 1px solid rgba(0, 212, 170, 0.25);
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        font-size: 0.8rem;
        font-weight: 600 !important;
        color: #00d4aa !important;
        -webkit-text-fill-color: #00d4aa !important;
    }

    /* ==========================================================
       ABOUT CARD
       ========================================================== */
    .about-card {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.1), rgba(139, 92, 246, 0.06));
        border: 1px solid rgba(14, 165, 233, 0.2);
        border-radius: 14px;
        padding: 1.5rem;
    }
    .about-card h3 {
        color: #0ea5e9 !important;
        -webkit-text-fill-color: #0ea5e9 !important;
        font-weight: 700 !important;
    }
    .about-card p {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        line-height: 1.7;
        font-weight: 400;
    }
    .about-card strong {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* ==========================================================
       SPINNER & PROGRESS
       ========================================================== */
    .stSpinner > div > span {
        color: #E5E7EB !important;
    }
    .stProgress > div > div {
        background-color: #00d4aa !important;
    }

    /* ==========================================================
       TABLES & VISUALIZATIONS TOOLBARS (FULLSCREEN, DOWNLOAD, SEARCH)
       ========================================================== */
    /* Target all Streamlit element hover/action toolbars & fullscreen buttons */
    [data-testid="stElementToolbar"],
    [data-testid="stDataFrameToolbar"],
    [data-testid="StyledFullScreenButton"],
    .stElementToolbar,
    .stDataFrameToolbar {
        background-color: #1a1a3e !important;
        border: 1px solid rgba(0, 212, 170, 0.4) !important;
        border-radius: 8px !important;
        opacity: 1 !important;
    }

    /* Force all buttons in these toolbars to be visible and white */
    [data-testid="stElementToolbar"] button,
    [data-testid="stDataFrameToolbar"] button,
    [data-testid="StyledFullScreenButton"] button,
    button[title*="fullscreen"],
    button[title*="Fullscreen"],
    button[aria-label*="fullscreen"],
    button[aria-label*="Fullscreen"],
    button[aria-label*="Download"],
    button[aria-label*="Search"] {
        color: #FFFFFF !important;
        opacity: 1 !important;
        background-color: #1a1a3e !important;
    }

    /* Target all SVGs and paths inside these buttons to make them bright white/teal */
    [data-testid="stElementToolbar"] svg,
    [data-testid="stDataFrameToolbar"] svg,
    [data-testid="StyledFullScreenButton"] svg,
    button[title*="fullscreen"] svg,
    button[aria-label*="Download"] svg,
    button[aria-label*="Search"] svg,
    [data-testid="stElementToolbar"] path,
    [data-testid="stDataFrameToolbar"] path,
    [data-testid="StyledFullScreenButton"] path,
    button[title*="fullscreen"] path,
    button[aria-label*="Download"] path,
    button[aria-label*="Search"] path,
    [data-testid="stElementToolbar"] circle,
    [data-testid="stDataFrameToolbar"] circle,
    button[aria-label*="Search"] circle,
    [data-testid="stElementToolbar"] line,
    [data-testid="stDataFrameToolbar"] line,
    button[aria-label*="Search"] line {
        fill: #FFFFFF !important;
        stroke: #FFFFFF !important;
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Change color to green/teal on hover for responsiveness */
    [data-testid="stElementToolbar"] button:hover svg,
    [data-testid="stDataFrameToolbar"] button:hover svg,
    [data-testid="StyledFullScreenButton"] button:hover svg,
    button[title*="fullscreen"]:hover svg,
    button[aria-label*="Download"]:hover svg,
    button[aria-label*="Search"]:hover svg,
    [data-testid="stElementToolbar"] button:hover path,
    [data-testid="stDataFrameToolbar"] button:hover path,
    [data-testid="StyledFullScreenButton"] button:hover path,
    button[title*="fullscreen"]:hover path,
    button[aria-label*="Download"]:hover path,
    button[aria-label*="Search"]:hover path {
        fill: #00d4aa !important;
        stroke: #00d4aa !important;
        color: #00d4aa !important;
    }

    /* Style the table search input box */
    [data-testid="stDataFrameToolbar"] input,
    .stDataFrameToolbar input {
        background-color: #0f0f23 !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(0, 212, 170, 0.4) !important;
        border-radius: 4px !important;
    }

    /* ==========================================================
       HIDE STREAMLIT BRANDING
       ========================================================== */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
"""


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =============================================================================
#  HELPER FUNCTIONS
# =============================================================================

DATASET_PATH = os.path.join(PROJECT_ROOT, 'dataset', 'credit_scoring.csv')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

EDUCATION_MAP = {
    'High School': 2, 'Associate': 0, 'Bachelor': 1,
    'Master': 4, 'Doctorate': 3
}


def ensure_dataset():
    """Generate dataset if it doesn't exist."""
    if not os.path.exists(DATASET_PATH):
        with st.spinner("🔄 Generating credit scoring dataset..."):
            df = generate_credit_dataset(n_samples=1500)
            os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
            df.to_csv(DATASET_PATH, index=False)
    return DATASET_PATH


def load_trained_models():
    """Load pre-trained models from disk."""
    models = {}
    model_files = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Decision Tree': 'decision_tree.joblib',
        'Random Forest': 'random_forest.joblib'
    }
    for name, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    
    scaler_path = os.path.join(MODELS_DIR, 'scaler.joblib')
    feature_path = os.path.join(MODELS_DIR, 'feature_names.joblib')
    encoders_path = os.path.join(MODELS_DIR, 'label_encoders.joblib')
    
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    features = joblib.load(feature_path) if os.path.exists(feature_path) else None
    encoders = joblib.load(encoders_path) if os.path.exists(encoders_path) else None
    
    return models, scaler, features, encoders


def render_metric_card(label, value, fmt=".4f"):
    """Render a styled metric card."""
    formatted = f"{value:{fmt}}" if isinstance(value, float) else str(value)
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{formatted}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
#  SIDEBAR NAVIGATION
# =============================================================================

with st.sidebar:
    st.markdown("## 🏦 Credit Scoring")
    st.markdown("##### CodeAlpha ML Internship")
    st.markdown("---")
    
    page = st.radio(
        "Navigate",
        ["🏠 Home", "📊 Data Explorer", "🤖 Model Training",
         "📈 Visualizations", "🔮 Predict"],
        label_visibility="collapsed"
    )
    



# =============================================================================
#  PAGE: HOME
# =============================================================================

if page == "🏠 Home":
    st.markdown("""
    <div class="hero-header">
        <h1>🏦 Credit Scoring Model</h1>
        <p>
            An advanced Machine Learning application that predicts customer creditworthiness 
            using multiple classification algorithms. Built as part of the 
            <strong style="color:#00d4aa;">CodeAlpha Machine Learning Internship</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="glass-card">
            <h3>🎯 Project Overview</h3>
            <p>
                This project implements a complete credit scoring pipeline that analyzes 
                financial and demographic attributes to predict whether a customer is 
                <strong>creditworthy</strong> or <strong>not creditworthy</strong>.
            </p>
            <p>The system leverages three powerful ML algorithms:</p>
            <ul>
                <li><strong>Logistic Regression</strong> — Interpretable linear baseline</li>
                <li><strong>Decision Tree</strong> — Non-linear rule-based classifier</li>
                <li><strong>Random Forest</strong> — Robust ensemble learner</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="glass-card">
            <h3>📊 Dataset Features</h3>
            <ul>
                <li>Age, Income, Debt, Loan Amount</li>
                <li>Credit History Length, Employment Length</li>
                <li>Number of Credit Lines & Late Payments</li>
                <li>Credit Utilization Rate</li>
                <li>Debt-to-Income & Loan-to-Income Ratios</li>
                <li>Mortgage & Default History</li>
                <li>Education Level</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="about-card">
            <h3>ℹ️ About This Project</h3>
            <p>
                Credit scoring is a critical component in the financial industry, helping 
                lenders assess the risk associated with extending credit to borrowers. 
                This project demonstrates a full ML pipeline — from raw data preprocessing 
                to model deployment — showcasing practical skills in data science.
            </p>
            <p>
                The application features interactive data exploration, model comparison 
                with comprehensive evaluation metrics, and a real-time prediction interface 
                with confidence scores.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="glass-card">
            <h3>🛠️ Technologies Used</h3>
            <p>
                <span class="tech-badge">Python</span>
                <span class="tech-badge">Streamlit</span>
                <span class="tech-badge">Scikit-Learn</span>
                <span class="tech-badge">Pandas</span>
                <span class="tech-badge">NumPy</span>
                <span class="tech-badge">Matplotlib</span>
                <span class="tech-badge">Seaborn</span>
                <span class="tech-badge">Joblib</span>
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="glass-card">
            <h3>🔑 Key Capabilities</h3>
            <ul>
                <li>Automated data cleaning & missing value handling</li>
                <li>Feature engineering & encoding</li>
                <li>Multi-model training & comparison</li>
                <li>Comprehensive evaluation metrics</li>
                <li>Interactive visualizations</li>
                <li>Real-time credit prediction with confidence</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
#  PAGE: DATA EXPLORER
# =============================================================================

elif page == "📊 Data Explorer":
    st.markdown('<div class="hero-header"><h1>📊 Data Explorer</h1>'
                '<p>Explore the credit scoring dataset, view statistics, and understand feature distributions.</p></div>',
                unsafe_allow_html=True)
    
    try:
        dataset_path = ensure_dataset()
        df_raw, cleaning_report = load_and_clean_data(dataset_path)
        
        # Summary stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_metric_card("Total Records", df_raw.shape[0], "d")
        with col2:
            render_metric_card("Features", df_raw.shape[1] - 1, "d")
        with col3:
            creditworthy_pct = (df_raw['creditworthy'].sum() / len(df_raw) * 100)
            render_metric_card("Creditworthy %", creditworthy_pct, ".1f")
        with col4:
            missing_total = df_raw.isnull().sum().sum()
            render_metric_card("Missing Values", missing_total, "d")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Preview", "📊 Statistics", "📈 Distributions", "🔗 Correlations"])
        
        with tab1:
            st.markdown('<p class="section-header">Dataset Preview</p>', unsafe_allow_html=True)
            st.dataframe(df_raw.head(20), use_container_width=True, height=400)
            
            if cleaning_report['missing_values_before']:
                st.markdown('<p class="section-header">Missing Values Report</p>', unsafe_allow_html=True)
                missing_df = pd.DataFrame([
                    {"Feature": k, "Missing Count": v, "Missing %": f"{v/len(df_raw)*100:.2f}%"}
                    for k, v in cleaning_report['missing_values_before'].items()
                ])
                st.dataframe(missing_df, use_container_width=True, hide_index=True)
        
        with tab2:
            st.markdown('<p class="section-header">Statistical Summary</p>', unsafe_allow_html=True)
            st.dataframe(df_raw.describe().round(2), use_container_width=True)
        
        with tab3:
            st.markdown('<p class="section-header">Feature Distributions by Class</p>', unsafe_allow_html=True)
            
            # Handle missing for plotting
            df_plot, _ = handle_missing_values(df_raw)
            
            fig_target = plot_target_distribution(df_plot)
            st.pyplot(fig_target)
            
            fig_dist = plot_dataset_distributions(df_plot)
            st.pyplot(fig_dist)
        
        with tab4:
            st.markdown('<p class="section-header">Feature Correlation Matrix</p>', unsafe_allow_html=True)
            df_plot, _ = handle_missing_values(df_raw)
            fig_corr = plot_correlation_heatmap(df_plot)
            st.pyplot(fig_corr)
    
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        st.info("Try regenerating the dataset using the sidebar options.")


# =============================================================================
#  PAGE: MODEL TRAINING
# =============================================================================

elif page == "🤖 Model Training":
    st.markdown('<div class="hero-header"><h1>🤖 Model Training & Evaluation</h1>'
                '<p>Train multiple ML models and compare their performance across key metrics.</p></div>',
                unsafe_allow_html=True)
    
    dataset_path = ensure_dataset()
    
    train_button = st.button("🚀 Train All Models", type="primary", use_container_width=True)
    
    if train_button:
        with st.spinner("⏳ Training models... This may take a moment."):
            try:
                training_output = train_and_save_models(dataset_path)
                st.session_state['training_results'] = training_output
                st.success("✅ All models trained and saved successfully!")
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")
    
    if 'training_results' in st.session_state:
        results = st.session_state['training_results']['results']
        
        # Metrics Table
        st.markdown('<p class="section-header">📊 Performance Metrics</p>', unsafe_allow_html=True)
        
        metrics_data = {}
        for model_name, data in results.items():
            metrics_data[model_name] = data['metrics']
        
        metrics_df = pd.DataFrame(metrics_data).T
        metrics_df.index.name = 'Model'
        
        # Display styled metrics for each model
        for model_name, data in results.items():
            st.markdown(f"**{model_name}**")
            cols = st.columns(5)
            for i, (metric_name, value) in enumerate(data['metrics'].items()):
                with cols[i]:
                    render_metric_card(metric_name, value)
            st.markdown("<br>", unsafe_allow_html=True)
        
        # Comparison table
        st.markdown('<p class="section-header">📋 Comparison Table</p>', unsafe_allow_html=True)
        st.dataframe(metrics_df.style.format("{:.4f}").highlight_max(axis=0, color='rgba(0, 212, 170, 0.3)'),
                     use_container_width=True)
        
        # Metrics comparison chart
        st.markdown('<p class="section-header">📈 Visual Comparison</p>', unsafe_allow_html=True)
        fig_compare = plot_metrics_comparison(metrics_data)
        if fig_compare:
            st.pyplot(fig_compare)
    else:
        st.info("👆 Click **Train All Models** to begin training.")


# =============================================================================
#  PAGE: VISUALIZATIONS
# =============================================================================

elif page == "📈 Visualizations":
    st.markdown('<div class="hero-header"><h1>📈 Model Visualizations</h1>'
                '<p>Explore confusion matrices, ROC curves, and feature importance for each trained model.</p></div>',
                unsafe_allow_html=True)
    
    if 'training_results' not in st.session_state:
        st.warning("⚠️ Please train the models first on the **🤖 Model Training** page.")
    else:
        results = st.session_state['training_results']['results']
        feature_names = st.session_state['training_results']['feature_names']
        
        model_name = st.selectbox("Select Model", list(results.keys()))
        
        if model_name:
            data = results[model_name]
            
            tab1, tab2, tab3, tab4 = st.tabs(
                ["🔲 Confusion Matrix", "📉 ROC Curve", "⭐ Feature Importance", "📊 All ROC Curves"])
            
            with tab1:
                fig_cm = plot_confusion_matrix(data['y_test'], data['y_pred'], model_name)
                st.pyplot(fig_cm)
            
            with tab2:
                fig_roc = plot_roc_curve(data['y_test'], data['y_proba'], model_name)
                st.pyplot(fig_roc)
            
            with tab3:
                fig_fi = plot_feature_importance(data['model'], feature_names, model_name)
                if fig_fi:
                    st.pyplot(fig_fi)
                else:
                    st.info("Feature importance not available for this model type.")
            
            with tab4:
                st.markdown('<p class="section-header">ROC Curve Comparison — All Models</p>',
                           unsafe_allow_html=True)
                roc_data = {
                    name: {'y_test': d['y_test'], 'y_proba': d['y_proba']}
                    for name, d in results.items()
                }
                fig_roc_all = plot_roc_curves_comparison(roc_data)
                st.pyplot(fig_roc_all)


# =============================================================================
#  PAGE: PREDICT
# =============================================================================

elif page == "🔮 Predict":
    st.markdown('<div class="hero-header"><h1>🔮 Credit Prediction</h1>'
                '<p>Enter customer details below to predict creditworthiness with confidence scoring.</p></div>',
                unsafe_allow_html=True)
    
    # Check for trained models
    models_available = False
    try:
        models, scaler, feature_names, label_encoders = load_trained_models()
        if models and scaler and feature_names:
            models_available = True
    except Exception:
        pass
    
    if not models_available:
        # Try training on the fly
        if 'training_results' in st.session_state:
            results = st.session_state['training_results']
            models = {name: data['model'] for name, data in results['results'].items()}
            scaler = results['scaler']
            feature_names = results['feature_names']
            models_available = True
        else:
            st.warning("⚠️ No trained models found. Please train models on the **🤖 Model Training** page first, "
                       "or click below to auto-train.")
            if st.button("🚀 Auto-Train Models", type="primary"):
                dataset_path = ensure_dataset()
                with st.spinner("Training models..."):
                    training_output = train_and_save_models(dataset_path)
                    st.session_state['training_results'] = training_output
                    st.rerun()
    
    if models_available:
        # Model selector
        selected_model_name = st.selectbox(
            "🤖 Select Prediction Model",
            list(models.keys()),
            index=list(models.keys()).index('Random Forest') if 'Random Forest' in models else 0
        )
        
        st.markdown("---")
        st.markdown('<p class="section-header">📝 Customer Information</p>', unsafe_allow_html=True)
        
        # Input form
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("🎂 Age", min_value=18, max_value=75, value=35, step=1)
            income = st.number_input("💰 Annual Income ($)", min_value=10000, max_value=500000, value=65000, step=1000)
            debt = st.number_input("💳 Total Debt ($)", min_value=0, max_value=500000, value=15000, step=500)
            loan_amount = st.number_input("🏦 Loan Amount ($)", min_value=1000, max_value=500000, value=25000, step=1000)
            has_mortgage = st.selectbox("🏠 Has Mortgage?", ["No", "Yes"])
        
        with col2:
            credit_history_length = st.number_input("📜 Credit History (years)", min_value=0, max_value=50, value=8, step=1)
            employment_length = st.number_input("💼 Employment Length (years)", min_value=0, max_value=45, value=5, step=1)
            num_credit_lines = st.number_input("📊 Number of Credit Lines", min_value=0, max_value=20, value=3, step=1)
            num_late_payments = st.number_input("⚠️ Number of Late Payments", min_value=0, max_value=15, value=1, step=1)
            has_default_history = st.selectbox("🚫 Has Default History?", ["No", "Yes"])
        
        with col3:
            credit_utilization = st.slider("📈 Credit Utilization (%)", 0.0, 100.0, 35.0, 0.5)
            education = st.selectbox("🎓 Education Level",
                                     ["High School", "Associate", "Bachelor", "Master", "Doctorate"],
                                     index=2)
            
            # Derived features (shown as read-only info)
            dti = (debt / income * 100) if income > 0 else 0
            lti = (loan_amount / income * 100) if income > 0 else 0
            st.markdown(f"""
            <div class="glass-card" style="margin-top:1rem;">
                <h3 style="font-size:0.95rem;">📐 Computed Ratios</h3>
                <p style="margin:0.3rem 0;"><strong>Debt-to-Income:</strong> {dti:.1f}%</p>
                <p style="margin:0.3rem 0;"><strong>Loan-to-Income:</strong> {lti:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Predict button
        if st.button("🔮 Predict Creditworthiness", type="primary", use_container_width=True):
            try:
                # Build input DataFrame
                input_data = {
                    'age': age,
                    'income': income,
                    'debt': debt,
                    'loan_amount': loan_amount,
                    'credit_history_length': credit_history_length,
                    'employment_length': employment_length,
                    'num_credit_lines': num_credit_lines,
                    'num_late_payments': num_late_payments,
                    'credit_utilization': credit_utilization,
                    'debt_to_income_ratio': round(dti, 2),
                    'loan_to_income_ratio': round(lti, 2),
                    'has_mortgage': 1 if has_mortgage == "Yes" else 0,
                    'has_default_history': 1 if has_default_history == "Yes" else 0,
                    'education_level': EDUCATION_MAP.get(education, 1)
                }
                
                # Ensure correct feature order
                input_df = pd.DataFrame([input_data])
                
                # Align columns to what the model expects
                for col in feature_names:
                    if col not in input_df.columns:
                        input_df[col] = 0
                input_df = input_df[feature_names]
                
                # Scale (preserve feature names for sklearn)
                input_scaled = pd.DataFrame(
                    scaler.transform(input_df),
                    columns=feature_names
                )
                
                # Predict
                model = models[selected_model_name]
                prediction = model.predict(input_scaled)[0]
                probabilities = model.predict_proba(input_scaled)[0]
                confidence = probabilities[prediction] * 100
                
                # Animated reveal
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.008)
                    progress_bar.progress(i + 1)
                progress_bar.empty()
                
                # Display result
                if prediction == 1:
                    st.markdown(f"""
                    <div class="prediction-result creditworthy">
                        <div class="verdict" style="color: #22c55e;">✅ CREDITWORTHY</div>
                        <div class="confidence">
                            Confidence: <strong style="color: #22c55e;">{confidence:.1f}%</strong>
                        </div>
                        <p style="color:#E5E7EB; margin-top:1rem;">
                            Based on the provided information, this customer is predicted to be 
                            <strong>creditworthy</strong> with high reliability.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="prediction-result not-creditworthy">
                        <div class="verdict" style="color: #ef4444;">❌ NOT CREDITWORTHY</div>
                        <div class="confidence">
                            Confidence: <strong style="color: #ef4444;">{confidence:.1f}%</strong>
                        </div>
                        <p style="color:#E5E7EB; margin-top:1rem;">
                            Based on the provided information, this customer is predicted to be 
                            <strong>not creditworthy</strong>. Additional review is recommended.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show probability breakdown
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<p class="section-header">📊 Probability Breakdown</p>', unsafe_allow_html=True)
                
                prob_col1, prob_col2 = st.columns(2)
                with prob_col1:
                    render_metric_card("Not Creditworthy", probabilities[0] * 100, ".1f")
                with prob_col2:
                    render_metric_card("Creditworthy", probabilities[1] * 100, ".1f")
                
                # Show all models comparison
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<p class="section-header">🔄 All Models Comparison</p>', unsafe_allow_html=True)
                
                comparison_rows = []
                for name, mdl in models.items():
                    pred = mdl.predict(input_scaled)[0]
                    proba = mdl.predict_proba(input_scaled)[0]
                    comparison_rows.append({
                        'Model': name,
                        'Prediction': '✅ Creditworthy' if pred == 1 else '❌ Not Creditworthy',
                        'Confidence': f"{proba[pred]*100:.1f}%",
                        'P(Creditworthy)': f"{proba[1]*100:.1f}%",
                        'P(Not Creditworthy)': f"{proba[0]*100:.1f}%"
                    })
                
                comparison_df = pd.DataFrame(comparison_rows)
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")
                st.info("Please ensure all models are properly trained. Try retraining on the Model Training page.")
