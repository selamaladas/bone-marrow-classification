from pathlib import Path
from datetime import datetime
from io import BytesIO
import base64
import re

import pandas as pd
import streamlit as st
from PIL import Image

from src.classes import CLASS_FULL_NAMES, CLASS_NAMES
from src.inference import MODEL_PATH, make_gradcam_overlay, predict_image


CASES_PATH = Path("results/cases.csv")
HIGH_RISK_CLASSES = {"BLA", "MYB", "PMO", "PEB", "FGC"}
EXPERIMENTAL_MODEL_ORDER = [
    ("efficientnetb0", "EfficientNetB0"),
    ("efficientnetv2b0", "EfficientNetV2B0"),
    ("mobilenetv2", "MobileNetV2"),
    ("densenet121", "DenseNet121"),
    ("resnet50", "ResNet50"),
    ("resnet101", "ResNet101"),
    ("vgg16", "VGG16"),
    ("vgg19", "VGG19"),
    ("inceptionv3", "InceptionV3"),
    ("xception", "Xception"),
    ("custom_cnn", "Proposed Custom Model (Baseline)"),
]
ACCURACY_LOSS_MODEL_ORDER = [
    ("efficientnetb0", "EfficientNetB0"),
    ("efficientnetv2b0", "EfficientNetV2B0"),
    ("mobilenetv2", "MobileNetV2"),
    ("densenet121", "DenseNet121"),
    ("resnet50", "ResNet50"),
    ("resnet101", "ResNet101"),
    ("vgg16", "VGG16"),
    ("vgg19", "VGG19"),
    ("inceptionv3", "InceptionV3"),
    ("xception", "Xception"),
    ("custom_cnn", "Proposed Custom Model (Baseline)"),
]
HYBRID_MODEL_ORDER = [
    ("efficientnetb0_svm", "EfficientNetB0+SVM"),
    ("efficientnetb0_random_forest", "EfficientNetB0+RF"),
    ("efficientnetb0_adaboost", "EfficientNetB0+AdaBoost"),
    ("efficientnetb0_knn", "EfficientNetB0+kNN"),
    ("efficientnetb0_mlp", "EfficientNetB0+MLP"),
    ("efficientnetb0_naive_bayes", "EfficientNetB0+NB"),
]


DOCTOR_ACCOUNTS = {
    "doctor": {
        "password": "marrow2026",
        "name": "Dr. Selam",
        "department": "Hematoloji",
    }
}


st.set_page_config(
    page_title="Kemik İliği Hücre Sınıflandırma Sistemi",
    page_icon="🔬",
    layout="wide",
)


def apply_styles() -> None:
    login_page_css = ""
    if not st.session_state.get("authenticated", False):
        login_page_css = """
        .block-container {
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 760px;
        }
        .login-shell {
            max-width: 520px;
            margin: 0 auto 1.15rem;
            text-align: center;
            animation: loginFadeIn 720ms ease-out both;
        }
        .login-logo {
            display: inline-grid;
            place-items: center;
            width: 4.25rem;
            height: 4.25rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(96, 165, 250, 0.32);
            border-radius: 50%;
            background: rgba(37, 99, 235, 0.12);
            color: #dbeafe;
            font-size: 2.35rem;
            line-height: 1;
            box-shadow: 0 18px 42px rgba(37, 99, 235, 0.18);
        }
        .login-product {
            color: #93c5fd;
            font-size: 0.86rem;
            font-weight: 820;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }
        .login-title {
            color: #ffffff;
            font-size: clamp(1.85rem, 3.6vw, 2.75rem);
            font-weight: 820;
            line-height: 1.08;
            margin: 0;
        }
        .login-subtitle {
            color: #cbd5e1;
            font-size: 1rem;
            margin-top: 0.75rem;
        }
        div[data-testid="stForm"] {
            max-width: 420px;
            margin: 0.4rem auto 0;
            padding: 1.55rem 1.55rem 1.3rem;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 8px;
            background: #111827;
            box-shadow: 0 24px 70px rgba(0, 0, 0, 0.28);
            animation: loginCardUp 740ms ease-out 120ms both;
        }
        div[data-testid="stForm"] label {
            color: #e5e7eb;
            font-weight: 720;
        }
        div[data-testid="stTextInput"] input {
            color: #ffffff;
            background: #0b1220;
            border: 1px solid #334155;
            border-radius: 7px;
        }
        div[data-testid="stTextInput"] input:focus {
            border-color: #2563eb;
            box-shadow: 0 0 0 1px #2563eb;
        }
        div[data-testid="stForm"] button {
            background: #2563eb;
            border: 1px solid #2563eb;
            color: #ffffff;
            border-radius: 7px;
            font-weight: 800;
            min-height: 2.9rem;
        }
        div[data-testid="stForm"] button:hover {
            background: #1d4ed8;
            border-color: #1d4ed8;
            color: #ffffff;
        }
        .login-access-note {
            color: #94a3b8;
            font-size: 0.9rem;
            text-align: center;
            margin-top: 0.95rem;
            animation: loginFadeIn 720ms ease-out 260ms both;
        }
        @keyframes loginFadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes loginCardUp {
            from { opacity: 0; transform: translateY(24px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (max-width: 680px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .login-title {
                font-size: 1.9rem;
            }
        }
        """
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 18%, rgba(37, 99, 235, 0.12), transparent 28%),
                radial-gradient(circle at 88% 12%, rgba(14, 165, 233, 0.08), transparent 30%),
                linear-gradient(135deg, rgba(37, 99, 235, 0.025) 25%, transparent 25%) 0 0 / 34px 34px,
                #07111F;
            color: #f6f7fb;
        }
        .stApp::after {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            opacity: 0.045;
            background-image:
                radial-gradient(circle, #93c5fd 1px, transparent 1.5px),
                linear-gradient(90deg, rgba(147, 197, 253, 0.35) 1px, transparent 1px),
                linear-gradient(rgba(147, 197, 253, 0.24) 1px, transparent 1px);
            background-size: 42px 42px, 88px 88px, 88px 88px;
            animation: researchParticles 26s linear infinite;
        }
        .stApp > * {
            position: relative;
            z-index: 1;
        }
        @keyframes researchParticles {
            from { background-position: 0 0, 0 0, 0 0; }
            to { background-position: 84px 42px, 88px 0, 0 88px; }
        }
        [data-testid="stSidebar"] {
            background: #161b24;
            border-right: 1px solid #2a3040;
            min-width: 220px !important;
            max-width: 240px !important;
            width: 18vw !important;
        }
        [data-testid="stSidebar"] > div {
            min-width: 220px !important;
            max-width: 240px !important;
            width: 18vw !important;
        }
        [data-testid="stSidebar"] .stButton button {
            background: #2563eb;
            border: 1px solid #2563eb;
            color: #ffffff;
            border-radius: 8px;
            min-height: 2.75rem;
            font-weight: 850;
        }
        [data-testid="stSidebar"] .stButton button:hover {
            background: #1d4ed8;
            border-color: #60a5fa;
            color: #ffffff;
            box-shadow: 0 14px 32px rgba(37, 99, 235, 0.22);
        }
        .side-profile,
        .side-card,
        .side-footer {
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #111827;
            padding: 0.85rem;
            margin-bottom: 0.72rem;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.18);
        }
        .side-profile-name {
            color: #ffffff;
            font-weight: 860;
            font-size: 1rem;
        }
        .side-profile-role,
        .side-muted {
            color: #94a3b8;
            font-size: 0.8rem;
            margin-top: 0.18rem;
        }
        .side-online {
            color: #bbf7d0;
            font-size: 0.78rem;
            font-weight: 850;
            margin-top: 0.55rem;
        }
        .side-online-dot {
            display: inline-block;
            width: 0.55rem;
            height: 0.55rem;
            border-radius: 50%;
            background: #22c55e;
            box-shadow: 0 0 14px rgba(34, 197, 94, 0.72);
            margin-right: 0.35rem;
        }
        .side-title {
            color: #f8fafc;
            font-weight: 850;
            font-size: 0.88rem;
            margin-bottom: 0.55rem;
        }
        .side-case-id {
            color: #ffffff;
            font-weight: 860;
            font-size: 0.92rem;
            overflow-wrap: anywhere;
        }
        .side-status {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            margin-top: 0.45rem;
            color: #fef3c7;
            font-size: 0.78rem;
            font-weight: 840;
        }
        .side-status.completed { color: #bbf7d0; }
        .side-status.high { color: #fecaca; }
        .side-stat-row,
        .side-engine-row {
            display: flex;
            justify-content: space-between;
            gap: 0.6rem;
            color: #cbd5e1;
            font-size: 0.78rem;
            margin: 0.34rem 0;
        }
        .side-stat-row strong,
        .side-engine-row strong {
            color: #ffffff;
            text-align: right;
        }
        .side-recent-item,
        .side-rank-item {
            border-top: 1px solid #243044;
            padding-top: 0.48rem;
            margin-top: 0.48rem;
            color: #cbd5e1;
            font-size: 0.78rem;
        }
        .side-recent-item strong,
        .side-rank-item strong {
            color: #ffffff;
            display: block;
            font-size: 0.82rem;
        }
        .side-risk-high { color: #fecaca; }
        .side-risk-medium { color: #fde68a; }
        .side-risk-low { color: #bbf7d0; }
        .side-footer {
            text-align: center;
            color: #94a3b8;
            font-size: 0.76rem;
            line-height: 1.45;
            margin-top: 0.9rem;
        }
        .app-shell {
            padding: 0.35rem 0 1rem;
        }
        .top-bar {
            display: grid;
            grid-template-columns: minmax(0, 1fr) auto;
            align-items: center;
            gap: 1rem;
            margin: 0 0 1rem;
            padding: 0.72rem 0.95rem;
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #111827;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.2);
        }
        .top-brand {
            color: #f8fafc;
            font-weight: 820;
            font-size: 1rem;
        }
        .top-user {
            color: #cbd5e1;
            font-size: 0.92rem;
            white-space: nowrap;
        }
        .top-logout {
            color: #93c5fd;
            font-weight: 800;
            text-decoration: none;
        }
        .top-logout:hover {
            color: #bfdbfe;
            text-decoration: underline;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }
        __LOGIN_PAGE_CSS__
        .login-panel {
            max-width: 460px;
            margin: 7vh auto 0;
            padding: 28px;
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #171c26;
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
        }
        .brand-title {
            font-size: 2rem;
            font-weight: 750;
            margin-bottom: 0.25rem;
        }
        .muted {
            color: #a8afbd;
            font-size: 0.95rem;
        }
        .hero {
            display: grid;
            grid-template-columns: minmax(0, 1.35fr) minmax(240px, 0.65fr);
            gap: 1rem;
            margin-bottom: 1rem;
        }
        .hero-main,
        .hero-side,
        .soft-panel {
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #171c26;
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.2);
            transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
        }
        .hero-main:hover,
        .hero-side:hover,
        .soft-panel:hover,
        .command-center:hover,
        .live-card:hover,
        .achievement-card:hover,
        .model-rank-card:hover,
        .prediction-card:hover,
        .xai-card:hover,
        .kpi-card:hover,
        .stat-card:hover,
        .workflow-step:hover,
        .finding-card:hover,
        div[data-testid="stMetric"]:hover {
            border-color: rgba(96, 165, 250, 0.75);
            box-shadow: 0 18px 48px rgba(37, 99, 235, 0.18);
        }
        .command-center {
            display: grid;
            grid-template-columns: minmax(0, 1.15fr) minmax(280px, 0.85fr);
            gap: 1rem;
            align-items: stretch;
            margin-bottom: 1rem;
        }
        .command-main,
        .command-status,
        .live-card,
        .achievement-card,
        .model-rank-card,
        .prediction-card,
        .xai-card {
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #111827;
            box-shadow: 0 14px 38px rgba(0, 0, 0, 0.22);
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }
        .command-main {
            padding: 1.15rem 1.25rem;
            background:
                radial-gradient(circle at 88% 10%, rgba(96, 165, 250, 0.2), transparent 28%),
                linear-gradient(135deg, #111827 0%, #0e2445 100%);
        }
        .command-title {
            color: #ffffff;
            font-size: clamp(1.45rem, 2.6vw, 2.05rem);
            font-weight: 840;
            margin: 0;
        }
        .command-subtitle {
            color: #bfdbfe;
            margin-top: 0.35rem;
            font-weight: 720;
        }
        .command-status {
            padding: 1rem;
            display: grid;
            gap: 0.5rem;
        }
        .status-line {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            color: #cbd5e1;
            font-size: 0.9rem;
        }
        .status-line strong {
            color: #f8fafc;
            text-align: right;
        }
        .status-pill {
            color: #bbf7d0;
            background: rgba(22, 163, 74, 0.16);
            border: 1px solid rgba(34, 197, 94, 0.32);
            border-radius: 999px;
            padding: 0.18rem 0.55rem;
            font-size: 0.78rem;
            font-weight: 900;
        }
        .live-performance-grid,
        .achievement-grid,
        .hall-grid,
        .prediction-grid,
        .xai-grid {
            display: grid;
            gap: 0.75rem;
            margin: 0.75rem 0 1rem;
        }
        .live-performance-grid {
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .live-card,
        .achievement-card,
        .prediction-card {
            padding: 0.95rem 1rem;
        }
        .live-label,
        .achievement-label,
        .prediction-label {
            color: #94a3b8;
            font-size: 0.78rem;
            font-weight: 850;
            text-transform: uppercase;
        }
        .live-value,
        .achievement-value,
        .prediction-value {
            color: #ffffff;
            font-size: 1.55rem;
            font-weight: 860;
            margin-top: 0.28rem;
        }
        .achievement-grid {
            grid-template-columns: repeat(5, minmax(0, 1fr));
        }
        .hall-grid {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .model-rank-card {
            padding: 1rem;
        }
        .rank-medal {
            font-size: 1.55rem;
            margin-bottom: 0.25rem;
        }
        .rank-model {
            color: #ffffff;
            font-weight: 850;
            font-size: 1rem;
        }
        .rank-metric {
            color: #bfdbfe;
            margin-top: 0.3rem;
            font-weight: 780;
        }
        .prediction-grid {
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .prediction-card.high {
            border-color: rgba(248, 113, 113, 0.55);
            background: linear-gradient(135deg, rgba(127, 29, 29, 0.45), #111827);
        }
        .prediction-card.medium {
            border-color: rgba(250, 204, 21, 0.5);
            background: linear-gradient(135deg, rgba(113, 63, 18, 0.35), #111827);
        }
        .prediction-card.low {
            border-color: rgba(34, 197, 94, 0.5);
            background: linear-gradient(135deg, rgba(20, 83, 45, 0.35), #111827);
        }
        .xai-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .xai-card {
            padding: 0.8rem;
        }
        .xai-explanation {
            color: #cbd5e1;
            border-left: 3px solid #60a5fa;
            background: rgba(96, 165, 250, 0.08);
            padding: 0.85rem 1rem;
            border-radius: 7px;
            margin-top: 0.75rem;
        }
        .hero-main {
            padding: 1.45rem 1.55rem;
            background:
                radial-gradient(circle at 85% 18%, rgba(96, 165, 250, 0.18), transparent 26%),
                linear-gradient(135deg, #111827 0%, #10213a 48%, #0b2a5b 100%);
        }
        .hero-side {
            padding: 1rem;
            display: grid;
            align-content: center;
        }
        .hero-brand-row {
            display: flex;
            gap: 0.85rem;
            align-items: center;
            margin-bottom: 0.75rem;
        }
        .hero-mark {
            display: grid;
            place-items: center;
            width: 3.4rem;
            height: 3.4rem;
            border: 1px solid rgba(96, 165, 250, 0.35);
            border-radius: 50%;
            background: rgba(37, 99, 235, 0.12);
            font-size: 1.85rem;
        }
        .hero-kicker {
            color: #68b7ff;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }
        .hero-title {
            color: #f6f7fb;
            font-size: clamp(1.8rem, 3vw, 2.55rem);
            font-weight: 800;
            line-height: 1.1;
            margin: 0;
        }
        .hero-copy {
            color: #a8afbd;
            margin: 0.65rem 0 0;
            max-width: 760px;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1rem;
        }
        .hero-badge {
            border: 1px solid #334155;
            border-radius: 999px;
            color: #dbeafe;
            background: rgba(15, 23, 42, 0.55);
            padding: 0.38rem 0.62rem;
            font-size: 0.82rem;
            font-weight: 760;
        }
        .hero-side-label {
            color: #a8afbd;
            font-size: 0.8rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .hero-side-value {
            color: #f6f7fb;
            font-size: 1.65rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }
        .hero-side-note {
            color: #a8afbd;
            margin-top: 0.4rem;
            font-size: 0.92rem;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.9rem 0 1rem;
        }
        .kpi-card {
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #171c26;
            padding: 0.9rem 1rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }
        .kpi-label {
            color: #a8afbd;
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .kpi-value {
            color: #f6f7fb;
            font-size: 1.15rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }
        .status-ok {
            border-left: 4px solid #1cc88a;
            background: #12251d;
            padding: 0.9rem 1rem;
            border-radius: 6px;
            color: #c9f7df;
        }
        .status-warn {
            border-left: 4px solid #f6c343;
            background: #2a2515;
            padding: 0.9rem 1rem;
            border-radius: 6px;
            color: #fff0bd;
        }
        .section-title {
            color: #f6f7fb;
            font-size: 1.05rem;
            font-weight: 700;
            margin: 0.5rem 0 0.75rem;
        }
        div[data-testid="stMetric"] {
            background: #171c26;
            border: 1px solid #2a3040;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #2a3040;
            border-radius: 8px;
        }
        .finding-card {
            border: 1px solid #2a3040;
            border-radius: 8px;
            padding: 1rem;
            background: #171c26;
            margin: 0.5rem 0 1rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.18);
        }
        .finding-label {
            color: #a8afbd;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.02em;
        }
        .finding-value {
            color: #f6f7fb;
            font-size: 1.7rem;
            font-weight: 750;
            margin-top: 0.15rem;
        }
        .risk-high {
            color: #ff6b6b;
        }
        .risk-medium {
            color: #f6c343;
        }
        .risk-low {
            color: #1cc88a;
        }
        .upload-empty {
            min-height: 260px;
            display: grid;
            place-items: center;
            text-align: center;
            border: 1px dashed #3d4658;
            border-radius: 8px;
            background: linear-gradient(135deg, #111827 0%, #172033 100%);
            padding: 1.5rem;
            color: #a8afbd;
        }
        .sample-preview {
            margin-bottom: 1rem;
        }
        .sample-preview img {
            width: min(180px, 48vw);
            aspect-ratio: 1 / 1;
            object-fit: cover;
            border-radius: 8px;
            border: 1px solid rgba(96, 165, 250, 0.35);
            box-shadow: 0 16px 34px rgba(0, 0, 0, 0.28);
        }
        .sample-preview-label {
            color: #cbd5e1;
            font-size: 0.82rem;
            font-weight: 800;
            margin-top: 0.5rem;
            text-transform: uppercase;
        }
        .upload-empty strong {
            display: block;
            color: #f6f7fb;
            font-size: 1.15rem;
            margin-bottom: 0.35rem;
        }
        .stat-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.7rem 0 1rem;
        }
        .stat-card {
            background: #171c26;
            border: 1px solid #2a3040;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }
        .stat-icon {
            font-size: 1.35rem;
            margin-bottom: 0.35rem;
        }
        .stat-label {
            color: #a8afbd;
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .stat-value {
            color: #f6f7fb;
            font-size: 1.35rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }
        .workflow-strip {
            display: grid;
            grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr);
            align-items: stretch;
            gap: 0.45rem;
            margin: 1rem 0;
        }
        .workflow-step {
            border: 1px solid #2a3040;
            border-radius: 8px;
            background: #151a23;
            padding: 0.75rem;
            color: #a8afbd;
            font-size: 0.88rem;
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }
        .workflow-dot {
            display: inline-grid;
            place-items: center;
            width: 0.82rem;
            height: 0.82rem;
            margin-right: 0.38rem;
            border: 2px solid #68b7ff;
            border-radius: 50%;
            box-shadow: 0 0 14px rgba(104, 183, 255, 0.32);
            vertical-align: -0.08rem;
        }
        .workflow-arrow {
            display: grid;
            place-items: center;
            color: #68b7ff;
            font-size: 1.25rem;
            font-weight: 900;
            padding: 0 0.15rem;
        }
        .workflow-step strong {
            display: block;
            color: #f6f7fb;
            margin-bottom: 0.2rem;
        }
        .footer-note {
            margin-top: 1.4rem;
            padding-top: 1rem;
            border-top: 1px solid #2a3040;
            color: #94a3b8;
            text-align: center;
            font-size: 0.88rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid #2a3040;
        }
        .stTabs [data-baseweb="tab"] {
            background: #171c26;
            border: 1px solid #2a3040;
            border-radius: 8px 8px 0 0;
            color: #a8afbd;
            padding: 0.65rem 1rem;
        }
        .stTabs [aria-selected="true"] {
            color: #f6f7fb !important;
            border-color: #68b7ff !important;
        }
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 750;
        }
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        .stSelectbox [data-baseweb="select"],
        .stFileUploader section {
            background: #171c26 !important;
            color: #f6f7fb !important;
            border-color: #2a3040 !important;
        }
        .stTextInput label,
        .stNumberInput label,
        .stTextArea label,
        .stSelectbox label,
        .stFileUploader label,
        .stCheckbox label {
            color: #f6f7fb !important;
        }
        [data-testid="stMarkdownContainer"],
        [data-testid="stExpander"] {
            color: #f6f7fb;
        }
        [data-testid="stDataFrame"] div {
            color: #f6f7fb;
        }
        @media (max-width: 900px) {
            .hero,
            .kpi-grid,
            .stat-row,
            .workflow-strip,
            .command-center,
            .live-performance-grid,
            .achievement-grid,
            .hall-grid,
            .prediction-grid,
            .xai-grid {
                grid-template-columns: 1fr;
            }
            .workflow-arrow {
                transform: rotate(90deg);
                padding: 0.25rem 0;
            }
            .top-bar {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """.replace("__LOGIN_PAGE_CSS__", login_page_css),
        unsafe_allow_html=True,
    )


def initialize_session() -> None:
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("doctor_username", "")
    st.session_state.setdefault("doctor_name", "")
    st.session_state.setdefault("doctor_department", "")
    st.session_state.setdefault("doctor_display_name", "")
    st.session_state.setdefault("analysis_history", [])
    st.session_state.setdefault("analysis_upload_key", 0)
    st.session_state.setdefault("last_logged_signature", "")
    st.session_state.setdefault("case_counter", 0)
    st.session_state.setdefault("current_case_id", "")
    st.session_state.setdefault("review_status", "Uzman İncelemesi Bekliyor")


def generate_case_id() -> str:
    st.session_state.case_counter += 1
    date_part = datetime.now().strftime("%Y%m%d")
    return f"CASE-{date_part}-{st.session_state.case_counter:03d}"


def clear_current_case() -> None:
    keys_to_clear = [
        "skip_case_details",
        "case_priority",
        "doctor_display_input",
        "suspected_disease",
        "patient_name",
        "patient_age",
        "patient_sex",
        "patient_id",
        "sample_id",
        "clinical_notes",
    ]
    for key in keys_to_clear:
        st.session_state.pop(key, None)
    st.session_state.analysis_upload_key += 1
    st.session_state.last_logged_signature = ""
    st.session_state.current_case_id = generate_case_id()
    st.session_state.review_status = "Uzman İncelemesi Bekliyor"
    st.rerun()


def authenticate(username: str, password: str) -> bool:
    account = DOCTOR_ACCOUNTS.get(username.strip().lower())
    if account is None or account["password"] != password:
        return False

    st.session_state.authenticated = True
    st.session_state.doctor_username = username.strip().lower()
    st.session_state.doctor_name = account["name"]
    st.session_state.doctor_display_name = account["name"]
    st.session_state.doctor_department = account["department"]
    return True


def logout() -> None:
    st.session_state.authenticated = False
    st.session_state.doctor_username = ""
    st.session_state.doctor_name = ""
    st.session_state.doctor_display_name = ""
    st.session_state.doctor_department = ""
    st.rerun()


def render_login() -> None:
    st.markdown(
        """
        <div class="login-shell">
            <div class="login-logo">🧬</div>
            <div class="login-product">Bone Marrow AI · Research Platform</div>
            <h1 class="login-title">Kemik İliği Hücre<br>Sınıflandırma Sistemi</h1>
            <div class="login-subtitle">Araştırma ve Klinik Karar Destek Platformu</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("doctor_login"):
        username = st.text_input("Doktor Kullanıcı Adı")
        password = st.text_input("Şifre", type="password")
        submitted = st.form_submit_button("Giriş Yap", use_container_width=True)

    st.markdown(
        '<div class="login-access-note">Yetkili kullanıcı erişimi gereklidir</div>',
        unsafe_allow_html=True,
    )

    if submitted:
        if authenticate(username, password):
            st.rerun()
        st.error("Kullanıcı adı veya şifre hatalı.")


def render_model_status() -> None:
    if Path(MODEL_PATH).exists():
        st.markdown(
            '<div class="status-ok"><strong>Analiz motoru aktif.</strong><br>Görüntü değerlendirme modülü hazır.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-warn"><strong>Model bulunamadı.</strong><br>Görüntü değerlendirme modülü kullanılamıyor.</div>',
            unsafe_allow_html=True,
        )


def render_top_bar() -> None:
    doctor_name = st.session_state.doctor_display_name or st.session_state.doctor_name
    st.markdown(
        f"""
        <div class="top-bar">
            <div class="top-brand">🧬 Bone Marrow AI Research Platform</div>
            <div class="top-user">{doctor_name} | {st.session_state.doctor_department} | <a class="top-logout" href="?logout=1" target="_self">Çıkış</a></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_research_leaders() -> tuple[pd.DataFrame, pd.Series | None]:
    comparison = load_experimental_comparison()
    if comparison.empty:
        return comparison, None
    return comparison, comparison.sort_values("Accuracy", ascending=False).iloc[0]


def render_ai_command_center() -> None:
    comparison, best_row = get_research_leaders()
    best_model = str(best_row["Model"]) if best_row is not None else "-"
    best_accuracy = format_percent(best_row.get("Accuracy")) if best_row is not None else "-"
    best_auc = format_percent(best_row.get("AUC")) if best_row is not None else "-"
    best_f1 = format_percent(best_row.get("F1-score")) if best_row is not None else "-"
    models_tested = len(comparison) if not comparison.empty else 0
    engine_status = "ACTIVE" if Path(MODEL_PATH).exists() else "OFFLINE"

    st.markdown(
        f"""
        <div class="command-center">
            <div class="command-main">
                <h2 class="command-title">🧬 Bone Marrow AI Research Platform</h2>
                <div class="command-subtitle">Hybrid AI + Explainable Medicine</div>
            </div>
            <div class="command-status">
                <div class="status-line"><span>AI Engine Status</span><strong><span class="status-pill">{engine_status}</span></strong></div>
                <div class="status-line"><span>Best Model</span><strong>{best_model}</strong></div>
                <div class="status-line"><span>Current Dataset</span><strong>{len(CLASS_NAMES)} Classes</strong></div>
            </div>
        </div>
        <div class="live-performance-grid">
            <div class="live-card"><div class="live-label">Accuracy</div><div class="live-value">{best_accuracy}</div></div>
            <div class="live-card"><div class="live-label">AUC</div><div class="live-value">{best_auc}</div></div>
            <div class="live-card"><div class="live-label">F1-Score</div><div class="live-value">{best_f1}</div></div>
            <div class="live-card"><div class="live-label">Models Tested</div><div class="live-value">{models_tested}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard_header() -> None:
    model_state = "Hazır" if Path(MODEL_PATH).exists() else "Model Yok"
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-main">
                <div class="hero-brand-row">
                    <div class="hero-mark">🧬</div>
                    <div>
                        <div class="hero-kicker">Bone Marrow AI Research Platform</div>
                        <h1 class="hero-title">Kemik İliği Hücre Sınıflandırma Sistemi</h1>
                    </div>
                </div>
                <p class="hero-copy">
                    Klinik hücre görüntüsü analizi, açıklanabilir yapay zeka ve deneysel model karşılaştırmaları için
                    araştırma odaklı karar destek platformu.
                </p>
                <div class="hero-badges">
                    <span class="hero-badge">17 AI Models</span>
                    <span class="hero-badge">6 Hybrid Models</span>
                    <span class="hero-badge">Grad-CAM Explainability</span>
                    <span class="hero-badge">Clinical Decision Support</span>
                </div>
            </div>
            <div class="hero-side">
                <div class="hero-side-label">Aktif Vaka</div>
                <div class="hero-side-value">{st.session_state.current_case_id}</div>
                <div class="hero-side-note">{st.session_state.review_status}</div>
            </div>
        </div>
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Doktor</div>
                <div class="kpi-value">{st.session_state.doctor_display_name or st.session_state.doctor_name}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Birim</div>
                <div class="kpi-value">{st.session_state.doctor_department}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Model Durumu</div>
                <div class="kpi-value">{model_state}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_table(predictions) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "Sıra": range(1, len(predictions) + 1),
            "Sınıf Kodu": [item.label for item in predictions],
            "Sınıf Adı": [CLASS_FULL_NAMES.get(item.label, item.label) for item in predictions],
            "Güven Oranı": [f"{item.probability * 100:.2f}%" for item in predictions],
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    return table


def load_model_comparison() -> pd.DataFrame:
    final_paths = [
        Path("results/FINAL_PROJECT_RESULTS/model_comparison.csv"),
        Path("results/FINAL_PROJECT_RESULTS/final_model_comparison.csv"),
    ]
    model_keys = {
        "BM-CustomNet": "custom_cnn",
        "MobileNetV2": "mobilenetv2",
        "EfficientNetB0": "efficientnetb0",
        "EfficientNetV2B0": "efficientnetv2b0",
        "ResNet50": "resnet50",
        "ResNet101": "resnet101",
        "DenseNet121": "densenet121",
        "VGG16": "vgg16",
        "VGG19": "vgg19",
        "InceptionV3": "inceptionv3",
        "Xception": "xception",
    }
    latest_efficientnetv2_path = Path(
        "results/REAL_TRAINING_RESULTS/20260528_135241_model_karsilastirma/model_karsilastirma_ozeti.csv"
    )
    comparison = pd.DataFrame()
    final_path = next((path for path in final_paths if path.exists()), None)
    if final_path is not None:
        try:
            comparison = pd.read_csv(final_path)
            comparison["Model"] = comparison.get("Display Name", comparison.get("Model", ""))
            comparison["Run"] = comparison.get("Source Run", "FINAL_PROJECT_RESULTS")
            if "Model Key" not in comparison:
                comparison["Model Key"] = comparison["Model"].map(model_keys).fillna(comparison["Model"])
        except Exception:
            comparison = pd.DataFrame()

    if latest_efficientnetv2_path.exists():
        try:
            latest = pd.read_csv(latest_efficientnetv2_path)
            latest["Model"] = latest.get("Display Name", latest.get("Model", "EfficientNetV2B0"))
            latest["Model Key"] = "efficientnetv2b0"
            latest["Run"] = "20260528_135241_model_karsilastirma"
            if comparison.empty:
                comparison = latest
            else:
                comparison = comparison[comparison["Model Key"] != "efficientnetv2b0"]
                comparison = pd.concat([comparison, latest], ignore_index=True)
        except Exception:
            pass

    if not comparison.empty:
        try:
            metric_columns = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
            for column in metric_columns:
                if column in comparison:
                    comparison[column] = comparison[column].astype(float)
            hybrid_rows = []
            for hybrid_path in sorted(Path("results/FINAL_PROJECT_RESULTS").glob("hybrid_ai*/hybrid_model_comparison.csv")):
                hybrid = pd.read_csv(hybrid_path)
                hybrid_key = hybrid.get("Model", hybrid.get("Display Name", "Hybrid AI"))
                hybrid["Model"] = hybrid.get("Display Name", hybrid.get("Model", "Hybrid AI"))
                hybrid["Model Key"] = hybrid_key
                hybrid["Run"] = hybrid_path.parent.name
                for column in metric_columns:
                    if column in hybrid:
                        hybrid[column] = hybrid[column].astype(float)
                hybrid_rows.append(hybrid[["Model", "Model Key", "Accuracy", "Precision", "Recall", "F1-score", "AUC", "Run"]])
            if hybrid_rows:
                comparison = pd.concat([comparison, *hybrid_rows], ignore_index=True)
            comparison = comparison.sort_values("Accuracy", ascending=False)
            return comparison[["Model", "Model Key", "Accuracy", "Precision", "Recall", "F1-score", "AUC", "Run"]]
        except Exception:
            pass

    rows = []
    summary_paths = list(Path("results").glob("*model_karsilastirma*/model_karsilastirma_ozeti.csv"))
    summary_paths.extend(Path("results/REAL_TRAINING_RESULTS").glob("*model_karsilastirma*/model_karsilastirma_ozeti.csv"))
    for summary_path in sorted(summary_paths):
        try:
            frame = pd.read_csv(summary_path)
        except Exception:
            continue
        frame["Run"] = summary_path.parent.name
        rows.append(frame)

    if not rows:
        return pd.DataFrame(columns=["Model", "Accuracy", "Precision", "Recall", "F1-score", "AUC", "Run"])

    comparison = pd.concat(rows, ignore_index=True)
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
    for column in metric_columns:
        if column in comparison:
            comparison[column] = comparison[column].astype(float)

    comparison = comparison.sort_values("Accuracy", ascending=False)
    comparison["Model Key"] = comparison["Model"]
    return comparison[["Model", "Model Key", "Accuracy", "Precision", "Recall", "F1-score", "AUC", "Run"]]


def load_experimental_comparison() -> pd.DataFrame:
    rows = []
    cnn_path = Path("results/FINAL_PROJECT_RESULTS/final_model_comparison.csv")
    if cnn_path.exists():
        try:
            cnn = pd.read_csv(cnn_path)
            cnn["Model"] = cnn.get("Display Name", cnn.get("Model", ""))
            cnn["Model Key"] = cnn.get("Model Key", cnn["Model"])
            cnn["Run"] = cnn.get("Source Run", "FINAL_PROJECT_RESULTS")
            rows.append(cnn[["Model", "Model Key", "Accuracy", "Precision", "Recall", "F1-score", "AUC", "Run"]])
        except Exception:
            pass

    hybrid_path = Path("results/FINAL_PROJECT_RESULTS/hybrid_ai/hybrid_model_comparison.csv")
    if hybrid_path.exists():
        try:
            hybrid = pd.read_csv(hybrid_path)
            hybrid["Model Key"] = hybrid["Model"]
            hybrid["Model"] = hybrid.get("Display Name", hybrid["Model"])
            hybrid["Run"] = "hybrid_ai"
            rows.append(hybrid[["Model", "Model Key", "Accuracy", "Precision", "Recall", "F1-score", "AUC", "Run"]])
        except Exception:
            pass

    if not rows:
        return load_model_comparison()

    comparison = pd.concat(rows, ignore_index=True)
    for column in ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]:
        comparison[column] = comparison[column].astype(float)
    return comparison.sort_values("Accuracy", ascending=False)


def load_optional_table(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    if not table_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(table_path)
    except Exception:
        return pd.DataFrame()


def encode_image_for_html(path: Path) -> str:
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def load_dataset_image_count() -> int:
    manifest_path = Path("data/manifest.csv")
    if not manifest_path.exists():
        return 0
    try:
        return max(sum(1 for _ in manifest_path.open("r", encoding="utf-8", errors="ignore")) - 1, 0)
    except Exception:
        return 0


def format_percent(value) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "-"


def load_final_package_sources() -> dict[str, Path]:
    audit = load_optional_table("results/FINAL_PROJECT_RESULTS/final_package_audit.csv")
    if audit.empty:
        return {}

    sources = {}
    for _, row in audit.iterrows():
        source = str(row.get("Source", "")).strip()
        model_name = str(row.get("Model", "")).strip()
        if source and model_name:
            sources[model_name] = Path(source)
    return sources


def model_evidence_roots(model_key: str, model_name: str) -> list[Path]:
    package_sources = load_final_package_sources()
    roots = [
        Path("results/FINAL_PROJECT_RESULTS/EXPERIMENTAL_RESULTS"),
        Path("results/FINAL_PROJECT_RESULTS") / model_key,
        Path("results/FINAL_PROJECT_RESULTS") / model_name,
        package_sources.get(model_name),
        package_sources.get(model_key),
        *[path / model_key for path in sorted(Path("results/FINAL_PROJECT_RESULTS").glob("hybrid_ai*"))],
        Path("results/REAL_TRAINING_RESULTS/20260528_135241_model_karsilastirma") / model_key,
    ]
    return [path for path in roots if path is not None]


def collect_model_evidence_images(model_key: str, model_name: str) -> list[tuple[str, Path]]:
    roots = model_evidence_roots(model_key, model_name)
    image_groups = [
        (
            "Accuracy / Loss Eğrileri",
            [
                f"{model_key}_accuracy_loss_publication.png",
                f"{model_key}_accuracy_loss_clean.png",
                f"{model_key}_accuracy_loss.png",
                "accuracy_loss_clean.png",
                "accuracy_loss.png",
            ],
        ),
        (
            "Karışıklık Matrisi",
            [
                f"{model_key}_confusion_matrix_normalized.png",
                f"{model_key}_confusion_matrix.png",
                "confusion_matrix.png",
            ],
        ),
        (
            "ROC Eğrisi",
            [
                f"{model_key}_roc_curve_clean.png",
                f"{model_key}_roc_curves.png",
                f"{model_key}_roc_curve.png",
                "roc_curve.png",
            ],
        ),
    ]
    found = []
    seen = set()
    for label, names in image_groups:
        for root in roots:
            for name in names:
                path = root / name
                if path.exists() and path not in seen:
                    found.append((label, path))
                    seen.add(path)
                    break
            if found and found[-1][0] == label:
                break
    return found


def collect_model_evidence_tables(model_key: str, model_name: str) -> list[tuple[str, Path]]:
    roots = model_evidence_roots(model_key, model_name)
    table_groups = [
        (
            "Sınıflandırma Raporu",
            [
                f"{model_key}_classification_report.csv",
                "classification_report.csv",
            ],
        ),
        (
            "Metrik Özeti",
            [
                f"{model_key}_metrics.csv",
                "metrics.csv",
            ],
        ),
        (
            "Model Özeti",
            [
                f"{model_key}_model_summary.csv",
                "model_summary.csv",
            ],
        ),
        (
            "Karışıklık Matrisi Tablosu",
            [
                f"{model_key}_confusion_matrix.csv",
                "confusion_matrix.csv",
            ],
        ),
    ]
    found = []
    seen = set()
    for label, names in table_groups:
        for root in roots:
            for name in names:
                path = root / name
                if path.exists() and path not in seen:
                    found.append((label, path))
                    seen.add(path)
                    break
            if found and found[-1][0] == label:
                break
    return found


def summarize_confusion_metrics(path: Path) -> pd.DataFrame:
    try:
        matrix = pd.read_csv(path, index_col=0).to_numpy(dtype=float)
    except Exception:
        return pd.DataFrame()

    total = matrix.sum()
    if total <= 0:
        return pd.DataFrame()

    true_positive = matrix.diagonal()
    false_negative = matrix.sum(axis=1) - true_positive
    false_positive = matrix.sum(axis=0) - true_positive
    true_negative = total - true_positive - false_negative - false_positive

    sensitivity = true_positive / (true_positive + false_negative + 1e-12)
    specificity = true_negative / (true_negative + false_positive + 1e-12)
    balanced_accuracy = (sensitivity + specificity) / 2.0

    return pd.DataFrame(
        [
            {"Metric": "Macro Sensitivity", "Value": f"{sensitivity.mean() * 100:.2f}%"},
            {"Metric": "Macro Specificity", "Value": f"{specificity.mean() * 100:.2f}%"},
            {"Metric": "Macro Balanced Accuracy", "Value": f"{balanced_accuracy.mean() * 100:.2f}%"},
        ]
    )


def get_metric_row(comparison: pd.DataFrame, model_key: str, model_name: str) -> pd.Series | None:
    if comparison.empty:
        return None

    key_match = comparison["Model Key"].astype(str).eq(model_key)
    name_match = comparison["Model"].astype(str).eq(model_name)
    matches = comparison[key_match | name_match]
    if matches.empty:
        return None
    return matches.iloc[0]


def render_metric_snapshot(row: pd.Series | None) -> None:
    metric_columns = st.columns(5)
    metrics = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1-score", "F1-score"),
        ("AUC", "AUC"),
    ]
    for column, (label, key) in zip(metric_columns, metrics):
        column.metric(label, format_percent(row.get(key)) if row is not None else "-")


def display_name_for_comparison(model_key: str, model_name: str) -> str:
    hybrid_names = dict(HYBRID_MODEL_ORDER)
    return hybrid_names.get(model_key, model_name)


def figure_caption(text: str) -> None:
    st.caption(text)


def calculate_specificity_from_matrix(matrix_path: Path) -> float | None:
    try:
        matrix = pd.read_csv(matrix_path, index_col=0).to_numpy(dtype=float)
    except Exception:
        return None

    total = matrix.sum()
    if total <= 0:
        return None

    true_positive = matrix.diagonal()
    false_negative = matrix.sum(axis=1) - true_positive
    false_positive = matrix.sum(axis=0) - true_positive
    true_negative = total - true_positive - false_negative - false_positive
    specificity = true_negative / (true_negative + false_positive + 1e-12)
    return float(specificity.mean())


def model_specificity(model_key: str, model_name: str) -> float | None:
    tables = collect_model_evidence_tables(model_key, model_name)
    matrix_path = next((path for label, path in tables if label == "Karışıklık Matrisi Tablosu"), None)
    if matrix_path is None:
        return None
    return calculate_specificity_from_matrix(matrix_path)


def render_visual_evidence_panel(
    model_name: str,
    model_key: str,
    row: pd.Series | None,
    image_order: list[str] | None = None,
) -> None:
    st.markdown(f'<div class="section-title">{model_name}</div>', unsafe_allow_html=True)
    render_metric_snapshot(row)

    images = dict(collect_model_evidence_images(model_key, model_name))
    if image_order is None:
        image_order = [
            "Accuracy / Loss Eğrileri",
            "ROC Eğrisi",
            "Karışıklık Matrisi",
        ]
    image_columns = st.columns(len(image_order))
    for column, label in zip(image_columns, image_order):
        with column:
            path = images.get(label)
            if path is None:
                st.info(f"{label} bulunamadı.")
                continue
            st.image(str(path), caption=f"{model_name} - {label}", use_container_width=True)


def render_research_contributions(comparison: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">1. Research Contributions</div>', unsafe_allow_html=True)
    contributions = pd.DataFrame(
        [
            {
                "Contribution": "Comparison of 17 models",
                "Description": f"{len(comparison)} deep learning and hybrid models were evaluated with the same performance metrics.",
            },
            {
                "Contribution": "Hybrid AI",
                "Description": "EfficientNetB0 + SVM/RF/AdaBoost/kNN/MLP/NB were implemented and compared.",
            },
            {
                "Contribution": "BM-CustomNet",
                "Description": "A project-specific CNN architecture was included as a custom model.",
            },
            {
                "Contribution": "Imbalanced data handling",
                "Description": "Balanced subset selection, augmentation, and class-aware evaluation were used.",
            },
            {
                "Contribution": "Web clinical decision support system",
                "Description": "A Streamlit-based clinical interface provides prediction, confidence, Grad-CAM, and reporting support.",
            },
        ]
    )
    st.dataframe(contributions, hide_index=True, use_container_width=True)


def render_workflow_figures() -> None:
    experimental_dir = Path("results/FINAL_PROJECT_RESULTS/EXPERIMENTAL_RESULTS")

    st.markdown('<div class="section-title">2. Methodology Workflow</div>', unsafe_allow_html=True)
    methodology_path = experimental_dir / "methodology_workflow.png"
    if methodology_path.exists():
        st.image(str(methodology_path), use_container_width=True)
        figure_caption(
            "Figure 1. Methodology workflow: Image Dataset -> Preprocessing -> Feature Extraction -> Model Training -> Classification -> Performance Evaluation."
        )
    else:
        st.info("Methodology workflow figure bulunamadı.")

    st.markdown('<div class="section-title">3. Hybrid Model Workflow</div>', unsafe_allow_html=True)
    hybrid_workflow_path = experimental_dir / "hybrid_model_workflow.png"
    if hybrid_workflow_path.exists():
        st.image(str(hybrid_workflow_path), use_container_width=True)
        figure_caption(
            "Figure 2. Hybrid model workflow: Input Image -> CNN Feature Extractor -> PCA/mRMR -> SVM/RF/AdaBoost/kNN/MLP/NB -> Prediction."
        )
    else:
        st.info("Hybrid model workflow figure bulunamadı.")


def render_hybrid_experimental_results(comparison: pd.DataFrame) -> None:
    experimental_dir = Path("results/FINAL_PROJECT_RESULTS/EXPERIMENTAL_RESULTS")

    st.markdown('<div class="section-title">4. Confusion Matrices of Hybrid Models</div>', unsafe_allow_html=True)
    confusion_path = experimental_dir / "hybrid_confusion_matrix_comparison.png"
    if confusion_path.exists():
        st.image(str(confusion_path), use_container_width=True)
        figure_caption("Figure 3. Confusion matrices obtained with hybrid models.")
    else:
        st.info("Hybrid confusion matrix comparison figure bulunamadı.")

    st.markdown('<div class="section-title">5. ROC Curves of Hybrid Models</div>', unsafe_allow_html=True)
    roc_path = experimental_dir / "hybrid_roc_comparison.png"
    if roc_path.exists():
        st.image(str(roc_path), use_container_width=True)
        figure_caption("Figure 4. ROC curves of hybrid models.")
    else:
        st.info("Hybrid ROC comparison figure bulunamadı.")

    hybrid_table = load_optional_table("results/FINAL_PROJECT_RESULTS/hybrid_ai/hybrid_model_comparison.csv")
    if not hybrid_table.empty:
        indexed = hybrid_table.set_index("Model", drop=False)
        for model_key, model_name in HYBRID_MODEL_ORDER:
            if model_key not in indexed.index:
                continue
            comparison_row = get_metric_row(comparison, model_key, model_name)
            render_visual_evidence_panel(model_name, model_key, comparison_row, ["ROC Eğrisi", "Karışıklık Matrisi"])


def render_accuracy_loss_graphs(comparison: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">6. Accuracy and Loss Graphs</div>', unsafe_allow_html=True)
    for figure_index, (model_key, model_name) in enumerate(ACCURACY_LOSS_MODEL_ORDER, start=1):
        st.markdown(f'<div class="section-title">{model_name}</div>', unsafe_allow_html=True)
        images = dict(collect_model_evidence_images(model_key, model_name))
        path = images.get("Accuracy / Loss Eğrileri")
        if path is None:
            st.info(f"{model_name} accuracy/loss graph bulunamadı.")
            continue
        st.image(str(path), use_container_width=True)
        figure_caption(f"Figure 5.{figure_index}. Accuracy and loss graphs of {model_name}.")


def build_comparative_result_table(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in comparison.iterrows():
        model_key = str(row.get("Model Key", row.get("Model", "")))
        model_name = str(row.get("Model", model_key))
        specificity = model_specificity(model_key, model_name)
        rows.append(
            {
                "Model": display_name_for_comparison(model_key, model_name),
                "Accuracy": format_percent(row.get("Accuracy")),
                "Precision": format_percent(row.get("Precision")),
                "Recall/Sensitivity": format_percent(row.get("Recall")),
                "Specificity": format_percent(specificity) if specificity is not None else "-",
                "F1-score": format_percent(row.get("F1-score")),
                "AUC": format_percent(row.get("AUC")),
            }
        )
    return pd.DataFrame(rows)


def render_comparative_result_table(comparison: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">7. Comparative Result Table</div>', unsafe_allow_html=True)
    table = build_comparative_result_table(comparison)
    st.dataframe(table, hide_index=True, use_container_width=True)
    figure_caption("Table 1. Comparative result table for CNN, BM-CustomNet, and hybrid models.")

    secondary_sections = [
        ("Ablation Study", "results/FINAL_PROJECT_RESULTS/ablation/ablation_tests.csv"),
        ("Cross Validation", "results/FINAL_PROJECT_RESULTS/cross_validation/cross_validation_folds.csv"),
        ("Cross Validation Mean / Std", "results/FINAL_PROJECT_RESULTS/cross_validation/cross_validation_mean_std.csv"),
        ("Hyperparameter Optimization", "results/FINAL_PROJECT_RESULTS/optimization/optimization_summary.csv"),
        ("Best Hyperparameters", "results/FINAL_PROJECT_RESULTS/optimization/best_values.csv"),
    ]
    for title, path in secondary_sections:
        table = load_optional_table(path)
        if table.empty:
            continue
        st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
        st.dataframe(table, hide_index=True, use_container_width=True)


def render_experimental_results() -> None:
    st.markdown('<div class="section-title">Experimental Results</div>', unsafe_allow_html=True)
    comparison = load_experimental_comparison()
    if comparison.empty:
        st.info("Deneysel sonuç verisi bulunamadı.")
        return

    best_row = comparison.iloc[0]
    metrics = st.columns(4)
    metrics[0].metric("Top Model", str(best_row["Model"]))
    metrics[1].metric("Accuracy", format_percent(best_row.get("Accuracy")))
    metrics[2].metric("F1-score", format_percent(best_row.get("F1-score")))
    metrics[3].metric("AUC", format_percent(best_row.get("AUC")))

    render_research_contributions(comparison)
    render_workflow_figures()
    render_hybrid_experimental_results(comparison)
    render_accuracy_loss_graphs(comparison)
    render_comparative_result_table(comparison)


def load_live_training_status() -> dict:
    log_dir = Path("results/REAL_TRAINING_RESULTS/logs/20260528_doctor_efficientnetv2b0")
    log_path = log_dir / "resume_efficientnetv2b0.out.log"
    if not log_path.exists():
        return {}

    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return {}

    epoch_pattern = re.compile(r"Epoch\s+(\d+)/(\d+)")
    completed_pattern = re.compile(
        r"loss:\s*([0-9.]+)\s*-\s*accuracy:\s*([0-9.]+)\s*-\s*"
        r"val_loss:\s*([0-9.]+)\s*-\s*val_accuracy:\s*([0-9.]+)"
    )
    progress_pattern = re.compile(
        r"^\s*(\d+)/(\d+).*?ETA:\s*([0-9:]+|[0-9]+s).*?"
        r"loss:\s*([0-9.]+)\s*-\s*accuracy:\s*([0-9.]+)"
    )
    checkpoint_pattern = re.compile(r"Saved improved checkpoint:.*\(val_loss=([0-9.]+)\)")

    current_epoch = None
    total_epochs = None
    current_progress = None
    completed_epochs = []
    best_val_loss = None

    for line in lines:
        epoch_match = epoch_pattern.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            total_epochs = int(epoch_match.group(2))

        completed_match = completed_pattern.search(line)
        if completed_match:
            loss, accuracy, val_loss, val_accuracy = map(float, completed_match.groups())
            completed_epochs.append(
                {
                    "Epoch": len(completed_epochs) + 1,
                    "Loss": loss,
                    "Accuracy": accuracy,
                    "Validation Loss": val_loss,
                    "Validation Accuracy": val_accuracy,
                }
            )

        progress_match = progress_pattern.search(line)
        if progress_match and current_epoch is not None:
            step, total_steps, eta, loss, accuracy = progress_match.groups()
            current_progress = {
                "step": int(step),
                "total_steps": int(total_steps),
                "eta": eta,
                "loss": float(loss),
                "accuracy": float(accuracy),
            }

        checkpoint_match = checkpoint_pattern.search(line)
        if checkpoint_match:
            best_val_loss = float(checkpoint_match.group(1))

    checkpoint_candidates = sorted(
        Path("results/REAL_TRAINING_RESULTS").glob("*model_karsilastirma/efficientnetv2b0/efficientnetv2b0.keras"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    checkpoint_path = checkpoint_candidates[0] if checkpoint_candidates else None
    run_dir = checkpoint_path.parent if checkpoint_path is not None else None
    live_figure_path = None
    if run_dir is not None:
        candidate = run_dir / "efficientnetv2b0_live_accuracy_loss.png"
        if candidate.exists():
            live_figure_path = candidate

    return {
        "log_path": log_path,
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "progress": current_progress,
        "completed_epochs": completed_epochs,
        "best_val_loss": best_val_loss,
        "checkpoint_path": checkpoint_path,
        "live_figure_path": live_figure_path,
    }


def render_live_training_status() -> None:
    status = load_live_training_status()
    if not status:
        return

    st.markdown('<div class="section-title">Eğitim Süreci Özeti</div>', unsafe_allow_html=True)
    refresh_col, updated_col = st.columns([0.18, 0.82])
    with refresh_col:
        if st.button("Yenile", key="refresh_live_training", use_container_width=True):
            st.rerun()
    updated_col.caption(f"Son güncelleme: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    progress = status.get("progress") or {}
    current_epoch = status.get("current_epoch")
    total_epochs = status.get("total_epochs")
    completed_epochs = status.get("completed_epochs", [])
    checkpoint_path = status.get("checkpoint_path")

    col_1, col_2, col_3, col_4 = st.columns(4)
    col_1.metric("Model", "EfficientNetV2B0")
    col_2.metric("Eğitim Aşaması", f"{current_epoch}/{total_epochs}" if current_epoch and total_epochs else "Tamamlandı")
    col_3.metric("Tamamlanan Epoch", str(len(completed_epochs)))
    col_4.metric("En İyi Val Loss", f"{status['best_val_loss']:.4f}" if status.get("best_val_loss") else "Hazır")

    if progress:
        fraction = min(progress["step"] / progress["total_steps"], 1.0)
        st.progress(fraction)
        st.caption(
            f"Adım {progress['step']}/{progress['total_steps']} | "
            f"ETA {progress['eta']} | "
            f"loss {progress['loss']:.4f} | "
            f"accuracy {progress['accuracy'] * 100:.2f}%"
        )

    if completed_epochs:
        completed_numeric = pd.DataFrame(completed_epochs)
        chart_frame = completed_numeric.set_index("Epoch")
        loss_chart = chart_frame[["Loss", "Validation Loss"]].rename(
            columns={"Loss": "Training Loss", "Validation Loss": "Validation Loss"}
        )
        accuracy_chart = chart_frame[["Accuracy", "Validation Accuracy"]].rename(
            columns={"Accuracy": "Training Accuracy", "Validation Accuracy": "Validation Accuracy"}
        )

        chart_col_1, chart_col_2 = st.columns(2)
        with chart_col_1:
            st.markdown("**Kayıp Eğrisi**")
            st.line_chart(loss_chart, use_container_width=True)
        with chart_col_2:
            st.markdown("**Doğruluk Eğrisi**")
            st.line_chart(accuracy_chart, use_container_width=True)

        live_figure_path = status.get("live_figure_path")
        if live_figure_path is not None:
            modified = datetime.fromtimestamp(live_figure_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            st.image(
                str(live_figure_path),
                caption=f"Eğitim eğrileri | Güncelleme: {modified}",
                use_container_width=True,
            )

        completed = completed_numeric.copy()
        for column in ["Accuracy", "Validation Accuracy"]:
            completed[column] = completed[column].map(lambda value: f"{value * 100:.2f}%")
        for column in ["Loss", "Validation Loss"]:
            completed[column] = completed[column].map(lambda value: f"{value:.4f}")
        st.dataframe(completed, hide_index=True, use_container_width=True)

    if checkpoint_path is not None:
        modified = datetime.fromtimestamp(checkpoint_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        st.caption(f"Nihai model çıktıları hazır. Son model güncellemesi: {modified}.")


def load_case_history() -> pd.DataFrame:
    if not CASES_PATH.exists():
        return pd.DataFrame(
            columns=[
                "date",
                "case_id",
                "patient_id",
                "patient_name",
                "sample_id",
                "image",
                "prediction",
                "confidence",
                "doctor_note",
                "review_status",
            ]
        )
    try:
        return pd.read_csv(CASES_PATH)
    except Exception:
        return pd.DataFrame()


def render_case_statistics() -> None:
    history = load_case_history()
    total_cases = len(history)
    high_risk = int(history["prediction"].isin(HIGH_RISK_CLASSES).sum()) if not history.empty else 0
    comparison = load_experimental_comparison()
    best_auc = float(comparison["AUC"].max()) if not comparison.empty and "AUC" in comparison else 0.0
    class_count = len(CLASS_NAMES)

    st.markdown(
        f"""
        <div class="stat-row">
            <div class="stat-card">
                <div class="stat-icon">📊</div>
                <div class="stat-label">Toplam Analiz</div>
                <div class="stat-value">{total_cases}</div>
            </div>
            <div class="stat-card">
                <div class="stat-icon">🎯</div>
                <div class="stat-label">En İyi AUC</div>
                <div class="stat-value">{best_auc * 100:.2f}%</div>
            </div>
            <div class="stat-card">
                <div class="stat-icon">⚠️</div>
                <div class="stat-label">Yüksek Risk</div>
                <div class="stat-value">{high_risk}</div>
            </div>
            <div class="stat-card">
                <div class="stat-icon">🧬</div>
                <div class="stat-label">Sınıf Sayısı</div>
                <div class="stat-value">{class_count}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_research_achievements() -> None:
    comparison = load_experimental_comparison()
    hybrid_count = int(comparison["Model Key"].astype(str).str.startswith("efficientnetb0_").sum()) if not comparison.empty else 0
    best_auc = float(comparison["AUC"].max()) if not comparison.empty and "AUC" in comparison else 0.0
    image_count = load_dataset_image_count()
    image_label = f"{image_count:,}" if image_count else "-"

    st.markdown('<div class="section-title">📊 Research Achievements</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="achievement-grid">
            <div class="achievement-card"><div class="achievement-label">Models Evaluated</div><div class="achievement-value">{len(comparison)}</div></div>
            <div class="achievement-card"><div class="achievement-label">Hybrid Models</div><div class="achievement-value">{hybrid_count}</div></div>
            <div class="achievement-card"><div class="achievement-label">Cell Classes</div><div class="achievement-value">{len(CLASS_NAMES)}</div></div>
            <div class="achievement-card"><div class="achievement-label">Images</div><div class="achievement-value">{image_label}</div></div>
            <div class="achievement-card"><div class="achievement-label">Best AUC</div><div class="achievement-value">{best_auc * 100:.2f}%</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hall_of_models() -> None:
    comparison = load_experimental_comparison()
    if comparison.empty:
        return

    medals = ["🥇", "🥈", "🥉"]
    cards = []
    for medal, (_, row) in zip(medals, comparison.sort_values("Accuracy", ascending=False).head(3).iterrows()):
        model_name = display_name_for_comparison(str(row.get("Model Key")), str(row.get("Model")))
        cards.append(
            f'<div class="model-rank-card">'
            f'<div class="rank-medal">{medal}</div>'
            f'<div class="rank-model">{model_name}</div>'
            f'<div class="rank-metric">Accuracy: {format_percent(row.get("Accuracy"))}</div>'
            f'<div class="rank-metric">AUC: {format_percent(row.get("AUC"))}</div>'
            f'</div>'
        )

    st.markdown('<div class="section-title">🏆 Hall of Models</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hall-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_workflow_strip() -> None:
    st.markdown(
        """
        <div class="workflow-strip">
            <div class="workflow-step"><strong><span class="workflow-dot"></span>Hasta Bilgisi</strong>Klinik bağlam</div>
            <div class="workflow-arrow">→</div>
            <div class="workflow-step"><strong><span class="workflow-dot"></span>Görüntü</strong>Hücre yükleme</div>
            <div class="workflow-arrow">→</div>
            <div class="workflow-step"><strong><span class="workflow-dot"></span>AI Analizi</strong>Tahmin ve açıklama</div>
            <div class="workflow-arrow">→</div>
            <div class="workflow-step"><strong><span class="workflow-dot"></span>PDF Rapor</strong>Uzman çıktısı</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def confidence_level(probability: float) -> tuple[str, str]:
    if probability >= 0.75:
        return "Yüksek", "Uzman değerlendirmesi için hazır"
    if probability >= 0.45:
        return "Orta", "Morfolojik korelasyon gerekli"
    return "Düşük", "Manuel smear incelemesi gerekli"


def risk_level(class_code: str, probability: float) -> tuple[str, str]:
    if class_code in HIGH_RISK_CLASSES and probability >= 0.45:
        return "Yüksek Risk", "risk-high"
    if probability < 0.45:
        return "Kontrollü İnceleme", "risk-medium"
    return "Standart İzlem", "risk-low"


def save_case_record(case_info: dict, uploaded_file, best_prediction, confidence_label: str) -> None:
    CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "case_id": case_info["case_id"],
        "patient_id": case_info["patient_id"],
        "patient_name": case_info["patient_name"],
        "sample_id": case_info["sample_id"],
        "image": uploaded_file.name,
        "prediction": best_prediction.label,
        "prediction_name": CLASS_FULL_NAMES.get(best_prediction.label, best_prediction.label),
        "confidence": round(best_prediction.probability * 100, 2),
        "confidence_level": confidence_label,
        "doctor": case_info["doctor"],
        "doctor_note": case_info["notes"],
        "review_status": st.session_state.review_status,
    }
    frame = pd.DataFrame([row])
    frame.to_csv(CASES_PATH, mode="a", header=not CASES_PATH.exists(), index=False)


def log_analysis(case_info: dict, uploaded_file, best_prediction) -> None:
    signature = f"{uploaded_file.name}:{best_prediction.label}:{best_prediction.probability:.6f}"
    if st.session_state.last_logged_signature == signature:
        return

    st.session_state.last_logged_signature = signature
    confidence_label, _ = confidence_level(best_prediction.probability)
    save_case_record(case_info, uploaded_file, best_prediction, confidence_label)
    st.session_state.analysis_history.insert(
        0,
        {
            "Vaka": case_info["case_id"],
            "Hasta": case_info["patient_name"],
            "Örnek": case_info["sample_id"],
            "Tahmin": best_prediction.label,
            "Güven": f"{best_prediction.probability * 100:.2f}%",
            "Durum": st.session_state.review_status,
        },
    )
    st.session_state.analysis_history = st.session_state.analysis_history[:8]


def build_pdf_report(
    case_info: dict,
    uploaded_file,
    image: Image.Image,
    overlay: Image.Image | None,
    best_prediction,
    prediction_table: pd.DataFrame,
    confidence_label: str,
    confidence_note: str,
) -> bytes:
    import matplotlib.pyplot as plt

    output = BytesIO()
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")

    fig.text(0.08, 0.95, "Kemik İliği Hücre Analizi Raporu", fontsize=18, weight="bold")
    fig.text(0.08, 0.925, f"Vaka: {case_info['case_id']}   Tarih: {datetime.now():%Y-%m-%d %H:%M}", fontsize=10)

    details = [
        ("Doktor", case_info["doctor"]),
        ("Hasta", case_info["patient_name"]),
        ("Hasta ID", case_info["patient_id"]),
        ("Örnek ID", case_info["sample_id"]),
        ("Ön Tanı", case_info["suspected_disease"]),
        ("Görüntü", uploaded_file.name),
        ("YZ Bulgusu", f"{best_prediction.label} - {CLASS_FULL_NAMES.get(best_prediction.label, best_prediction.label)}"),
        ("Güven", f"{best_prediction.probability * 100:.2f}% ({confidence_label})"),
        ("İnceleme Durumu", st.session_state.review_status),
        ("Değerlendirme Notu", confidence_note),
    ]
    y = 0.89
    for label, value in details:
        fig.text(0.08, y, f"{label}: ", fontsize=10, weight="bold")
        fig.text(0.29, y, str(value), fontsize=10)
        y -= 0.025

    ax_original = fig.add_axes([0.08, 0.48, 0.38, 0.28])
    ax_original.imshow(image.convert("RGB"))
    ax_original.set_title("Orijinal Görüntü", fontsize=11)
    ax_original.axis("off")

    ax_heatmap = fig.add_axes([0.54, 0.48, 0.38, 0.28])
    if overlay is not None:
        ax_heatmap.imshow(overlay)
        ax_heatmap.set_title("YZ Dikkat Haritası", fontsize=11)
    else:
        ax_heatmap.text(0.5, 0.5, "Dikkat haritası oluşturulamadı", ha="center", va="center")
    ax_heatmap.axis("off")

    table_rows = prediction_table[["Sıra", "Sınıf Kodu", "Sınıf Adı", "Güven Oranı"]].values.tolist()
    ax_table = fig.add_axes([0.08, 0.17, 0.84, 0.22])
    ax_table.axis("off")
    ax_table.table(
        cellText=table_rows,
        colLabels=["Sıra", "Sınıf", "Açıklama", "Güven"],
        cellLoc="left",
        loc="center",
    )

    fig.text(0.08, 0.08, "Bu rapor uzman değerlendirmesi ve klinik bağlam ile birlikte yorumlanmalıdır.", fontsize=9)
    fig.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(fig)
    output.seek(0)
    return output.getvalue()


def sidebar_status_class(status: str) -> tuple[str, str]:
    if "Onay" in status:
        return "completed", "🟢 Completed"
    if "Tekrar" in status:
        return "high", "🔴 Review Required"
    return "waiting", "🟡 Waiting for Review"


def sidebar_risk_for_prediction(prediction: str) -> tuple[str, str]:
    if prediction in HIGH_RISK_CLASSES:
        return "side-risk-high", "High Risk"
    if prediction:
        return "side-risk-medium", "Medium Risk"
    return "side-risk-low", "Low Risk"


def render_sidebar() -> None:
    with st.sidebar:
        doctor_name = st.session_state.doctor_display_name or st.session_state.doctor_name
        status_class, status_label = sidebar_status_class(st.session_state.review_status)
        history = load_case_history()
        total_cases = len(history)
        high_risk = int(history["prediction"].isin(HIGH_RISK_CLASSES).sum()) if not history.empty and "prediction" in history else 0
        completed = int(history["review_status"].astype(str).str.contains("Onay", na=False).sum()) if not history.empty and "review_status" in history else 0
        pending = max(total_cases - completed, 0)
        comparison = load_experimental_comparison()
        best_rows = comparison.sort_values("Accuracy", ascending=False).head(3) if not comparison.empty else pd.DataFrame()
        best_model = str(best_rows.iloc[0]["Model"]) if not best_rows.empty else "-"
        best_accuracy = format_percent(best_rows.iloc[0]["Accuracy"]) if not best_rows.empty else "-"
        best_auc = format_percent(best_rows.iloc[0]["AUC"]) if not best_rows.empty else "-"

        st.markdown(
            f"""
            <div class="side-profile">
                <div class="side-profile-name">👨‍⚕️ {doctor_name}</div>
                <div class="side-profile-role">Hematoloji Uzmanı</div>
                <div class="side-online"><span class="side-online-dot"></span>AI System Online</div>
            </div>
            <div class="side-card">
                <div class="side-title">🧪 Active Case</div>
                <div class="side-case-id">{st.session_state.current_case_id or "-"}</div>
                <div class="side-muted">Status</div>
                <div class="side-status {status_class}">{status_label}</div>
            </div>
            <div class="side-card">
                <div class="side-title">📊 Quick Stats</div>
                <div class="side-stat-row"><span>Total Cases</span><strong>{total_cases}</strong></div>
                <div class="side-stat-row"><span>High Risk</span><strong>{high_risk}</strong></div>
                <div class="side-stat-row"><span>Completed</span><strong>{completed}</strong></div>
                <div class="side-stat-row"><span>Pending</span><strong>{pending}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("➕ Yeni Analiz Başlat", use_container_width=True):
            clear_current_case()

        recent_markup = ""
        recent_source = st.session_state.analysis_history[:5]
        if recent_source:
            for item in recent_source:
                prediction = str(item.get("Tahmin", ""))
                risk_class, risk_label = sidebar_risk_for_prediction(prediction)
                recent_markup += (
                    f'<div class="side-recent-item"><strong>{item.get("Vaka", "-")}</strong>'
                    f'{prediction} - <span class="{risk_class}">{risk_label}</span></div>'
                )
        else:
            recent_markup = '<div class="side-muted">Henüz kayıtlı analiz yok.</div>'

        rank_markup = ""
        medals = ["🥇", "🥈", "🥉"]
        if not best_rows.empty:
            for medal, (_, row) in zip(medals, best_rows.iterrows()):
                model_name = display_name_for_comparison(str(row.get("Model Key")), str(row.get("Model")))
                rank_markup += f'<div class="side-rank-item"><strong>{medal} {model_name}</strong>{format_percent(row.get("Accuracy"))} Accuracy</div>'
        else:
            rank_markup = '<div class="side-muted">Model verisi bulunamadı.</div>'

        st.markdown(
            f"""
            <div class="side-card">
                <div class="side-title">📋 Recent Cases</div>
                {recent_markup}
            </div>
            <div class="side-card">
                <div class="side-title">🤖 AI Engine</div>
                <div class="side-engine-row"><span>Model</span><strong>{best_model}</strong></div>
                <div class="side-engine-row"><span>Accuracy</span><strong>{best_accuracy}</strong></div>
                <div class="side-engine-row"><span>AUC</span><strong>{best_auc}</strong></div>
                <div class="side-engine-row"><span>Status</span><strong>ACTIVE</strong></div>
            </div>
            <div class="side-card">
                <div class="side-title">🏆 Model Ranking</div>
                {rank_markup}
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Model detayları"):
            if comparison.empty:
                st.caption("Karşılaştırma verisi bulunamadı.")
            else:
                display = comparison.copy()
                for column in ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]:
                    display[column] = display[column].map(lambda value: f"{value * 100:.2f}%")
                st.dataframe(
                    display.drop(columns=["Model Key", "Run"], errors="ignore"),
                    hide_index=True,
                    use_container_width=True,
                )

        if st.button("🚪 Çıkış Yap", use_container_width=True):
            logout()

        st.markdown(
            """
            <div class="side-footer">
                Bone Marrow AI<br>
                Version 1.0 · Research Edition<br>
                HFÜ Computer Engineering · 2026
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_patient_form():
    st.markdown('<div class="section-title">📋 Vaka Bilgileri</div>', unsafe_allow_html=True)

    skip_details = st.checkbox("Hızlı kayıt", key="skip_case_details")
    priority = st.selectbox(
        "Öncelik",
        ["Rutin", "Öncelikli", "Acil"],
        disabled=skip_details,
        key="case_priority",
    )

    if skip_details:
        return {
            "case_id": st.session_state.current_case_id,
            "doctor": st.session_state.doctor_display_name or st.session_state.doctor_name,
            "patient_name": "-",
            "patient_id": "-",
            "patient_age": "-",
            "patient_sex": "-",
            "sample_id": "-",
            "suspected_disease": "-",
            "notes": "-",
            "priority": "Rutin",
        }

    st.session_state.setdefault(
        "doctor_display_input",
        st.session_state.doctor_display_name or st.session_state.doctor_name,
    )
    doctor_col, disease_col = st.columns([0.85, 1.15])
    with doctor_col:
        doctor_name = st.text_input(
            "Doktor adı",
            placeholder="Dr. Ad Soyad",
            key="doctor_display_input",
        )
        st.session_state.doctor_display_name = doctor_name
    with disease_col:
        suspected_disease = st.text_input(
            "Ön tanı / hastalık adı",
            placeholder="Örn. Akut lösemi şüphesi",
            key="suspected_disease",
        )

    patient_col_1, patient_col_2, patient_col_3 = st.columns([1.2, 0.8, 0.8])
    with patient_col_1:
        patient_name = st.text_input("Hasta adı", placeholder="Ad Soyad", key="patient_name")
    with patient_col_2:
        patient_age = st.number_input("Yaş", min_value=0, max_value=120, value=None, step=1, key="patient_age")
    with patient_col_3:
        patient_sex = st.selectbox("Cinsiyet", ["Belirtilmedi", "Kadın", "Erkek"], key="patient_sex")

    id_col, sample_col = st.columns(2)
    with id_col:
        patient_id = st.text_input("Hasta ID", placeholder="MRN-0001", key="patient_id")
    with sample_col:
        sample_id = st.text_input("Örnek ID", placeholder="BM-2026-001", key="sample_id")

    notes = st.text_area(
        "Kısa klinik not",
        placeholder="Mikroskopi notu, klinik bağlam veya tekrar inceleme isteği",
        height=90,
        key="clinical_notes",
    )

    return {
        "case_id": st.session_state.current_case_id,
        "doctor": doctor_name or st.session_state.doctor_name,
        "patient_name": patient_name or "-",
        "patient_id": patient_id or "-",
        "patient_age": patient_age if patient_age is not None else "-",
        "patient_sex": patient_sex,
        "sample_id": sample_id or "-",
        "suspected_disease": suspected_disease or "-",
        "notes": notes or "-",
        "priority": priority,
    }


def render_case_analysis() -> None:
    case_info = render_patient_form()

    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        st.markdown('<div class="section-title">🖼️ Görüntü Yükleme</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "JPG veya PNG formatında hücre görüntüsü seçin",
            type=["jpg", "jpeg", "png"],
            key=f"uploaded_file_{st.session_state.analysis_upload_key}",
        )

        with st.expander("Sınıf Listesi"):
            class_rows = [
                {"Kod": code, "Açıklama": CLASS_FULL_NAMES.get(code, code)}
                for code in CLASS_NAMES
            ]
            st.dataframe(pd.DataFrame(class_rows), hide_index=True, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">🤖 AI Analizi</div>', unsafe_allow_html=True)
        if uploaded_file is None:
            sample_path = Path("data/raw/bone-marrow-cell-classification/bone_marrow_cell_dataset/ABE/ABE_00001.jpg")
            sample_markup = ""
            if sample_path.exists():
                encoded_sample = encode_image_for_html(sample_path)
                if encoded_sample:
                    sample_markup = (
                        f'<div class="sample-preview">'
                        f'<img src="data:image/jpeg;base64,{encoded_sample}" alt="Sample Bone Marrow Cell">'
                        f'<div class="sample-preview-label">Sample Bone Marrow Cell</div>'
                        f'</div>'
                    )
            empty_state_markup = (
                f'<div class="upload-empty"><div>{sample_markup}'
                f'<strong>Analiz bekleniyor</strong>'
                f'Vaka bilgilerini tamamlayın ve bir hücre görüntüsü yükleyin. '
                f'Sonuç, güven düzeyi ve açıklanabilirlik haritası burada görünecek.'
                f'</div></div>'
            )
            st.markdown(
                empty_state_markup,
                unsafe_allow_html=True,
            )
        else:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Yüklenen görüntü", use_container_width=True)

            if not Path(MODEL_PATH).exists():
                st.error("Görüntü değerlendirme modülü kullanılamıyor.")
                st.stop()

            result = predict_image(image, top_k=5)
            best = result.top_predictions[0]
            best_full_name = CLASS_FULL_NAMES.get(best.label, best.label)
            confidence_label, confidence_note = confidence_level(best.probability)
            risk_text, risk_class = risk_level(best.label, best.probability)
            recommendation = (
                "Hematology Review Suggested"
                if risk_class == "risk-high"
                else "Expert Review Suggested"
                if risk_class == "risk-medium"
                else "Routine Clinical Correlation"
            )
            prediction_card_class = (
                "high"
                if risk_class == "risk-high"
                else "medium"
                if risk_class == "risk-medium"
                else "low"
            )
            log_analysis(case_info, uploaded_file, best)

            st.markdown('<div class="section-title">🎯 AI Prediction Center</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="prediction-grid">
                    <div class="prediction-card">
                        <div class="prediction-label">Primary Prediction</div>
                        <div class="prediction-value">{best.label}</div>
                    </div>
                    <div class="prediction-card">
                        <div class="prediction-label">Confidence</div>
                        <div class="prediction-value">{best.probability * 100:.1f}%</div>
                    </div>
                    <div class="prediction-card {prediction_card_class}">
                        <div class="prediction-label">Risk Level</div>
                        <div class="prediction-value">{risk_text}</div>
                    </div>
                    <div class="prediction-card">
                        <div class="prediction-label">Recommendation</div>
                        <div class="prediction-value" style="font-size:1.05rem;line-height:1.25;">{recommendation}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(float(best.probability))
            st.caption(f"Güven yorumu: {confidence_label}. {confidence_note}.")

            st.markdown(
                f"""
                <div class="finding-card">
                    <div class="finding-label">Tahmin Edilen Hücre</div>
                    <div class="finding-value">{best_full_name} ({best.label})</div>
                    <div class="finding-label">Risk Seviyesi</div>
                    <div class="finding-value {risk_class}">{risk_text}</div>
                    <div class="muted">{confidence_label} güven düzeyi. {confidence_note}.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            review_col_1, review_col_2 = st.columns([1, 1])
            with review_col_1:
                if st.button("Uzman Onayı Ver", use_container_width=True, type="primary"):
                    st.session_state.review_status = "Uzman Tarafından Onaylandı"
                    st.rerun()
            with review_col_2:
                if st.button("Tekrar İnceleme İşaretle", use_container_width=True):
                    st.session_state.review_status = "Tekrar İnceleme Gerekli"
                    st.rerun()

            st.subheader("Ayırıcı Adaylar")
            prediction_table = render_prediction_table(result.top_predictions)

            st.markdown('<div class="section-title">🔬 Explainable Artificial Intelligence (XAI)</div>', unsafe_allow_html=True)
            try:
                overlay = make_gradcam_overlay(image, class_index=CLASS_NAMES.index(best.label))
                image_col, heatmap_col = st.columns(2)
                with image_col:
                    st.image(image, caption="Original Cell Image", use_container_width=True)
                with heatmap_col:
                    st.image(overlay, caption="Grad-CAM Heatmap", use_container_width=True)
                st.markdown(
                    f"""
                    <div class="xai-explanation">
                        <strong>Model Explanation</strong><br>
                        The Grad-CAM heatmap highlights the cell regions that contributed most to the
                        <strong>{best.label}</strong> prediction. This explanation should be interpreted together with
                        morphology and hematology expert review.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                overlay = None
                st.warning(f"Attention map oluşturulamadı: {exc}")

            report = pd.DataFrame(
                [
                    {"Alan": "Vaka No", "Değer": case_info["case_id"]},
                    {"Alan": "Doktor", "Değer": case_info["doctor"]},
                    {"Alan": "Hasta", "Değer": case_info["patient_name"]},
                    {"Alan": "Hasta ID", "Değer": case_info["patient_id"]},
                    {"Alan": "Yaş", "Değer": case_info["patient_age"]},
                    {"Alan": "Cinsiyet", "Değer": case_info["patient_sex"]},
                    {"Alan": "Örnek ID", "Değer": case_info["sample_id"]},
                    {"Alan": "Ön Tanı", "Değer": case_info["suspected_disease"]},
                    {"Alan": "Klinik Not", "Değer": case_info["notes"]},
                    {"Alan": "Dosya", "Değer": uploaded_file.name},
                    {"Alan": "Tahmin", "Değer": best.label},
                    {"Alan": "Tahmin Açıklaması", "Değer": best_full_name},
                    {"Alan": "Güven", "Değer": f"{best.probability * 100:.2f}%"},
                    {"Alan": "Güven Düzeyi", "Değer": confidence_label},
                    {"Alan": "İnceleme Durumu", "Değer": st.session_state.review_status},
                    {"Alan": "Değerlendirme Notu", "Değer": confidence_note},
                ]
            )
            csv_output = pd.concat(
                [report, pd.DataFrame([{}]), prediction_table.rename(columns={"Sınıf Kodu": "Değer"})],
                ignore_index=True,
            ).to_csv(index=False)
            st.download_button(
                "Raporu CSV İndir",
                data=csv_output,
                file_name=f"{case_info['case_id']}_rapor.csv",
                mime="text/csv",
                use_container_width=True,
            )
            pdf_output = build_pdf_report(
                case_info,
                uploaded_file,
                image,
                overlay,
                best,
                prediction_table,
                confidence_label,
                confidence_note,
            )
            st.download_button(
                "PDF Rapor Oluştur",
                data=pdf_output,
                file_name=f"{case_info['case_id']}_rapor.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

def render_case_archive() -> None:
    st.markdown('<div class="section-title">Hasta Vaka Geçmişi</div>', unsafe_allow_html=True)
    history = load_case_history()
    if history.empty:
        st.info("Henüz kayıtlı vaka bulunmuyor.")
        return

    filter_col_1, filter_col_2, filter_col_3 = st.columns([1, 1, 1])
    with filter_col_1:
        patient_query = st.text_input("Hasta ID / Hasta adı", key="history_patient_filter")
    with filter_col_2:
        class_options = ["Tümü", *sorted(history["prediction"].dropna().unique().tolist())]
        prediction_filter = st.selectbox("YZ Bulgusu", class_options, key="history_prediction_filter")
    with filter_col_3:
        status_options = ["Tümü", *sorted(history["review_status"].dropna().unique().tolist())]
        status_filter = st.selectbox("İnceleme Durumu", status_options, key="history_status_filter")

    filtered = history.copy()
    if patient_query:
        query = patient_query.lower()
        filtered = filtered[
            filtered["patient_id"].astype(str).str.lower().str.contains(query, na=False)
            | filtered["patient_name"].astype(str).str.lower().str.contains(query, na=False)
        ]
    if prediction_filter != "Tümü":
        filtered = filtered[filtered["prediction"] == prediction_filter]
    if status_filter != "Tümü":
        filtered = filtered[filtered["review_status"] == status_filter]

    display_columns = [
        "date",
        "case_id",
        "patient_id",
        "patient_name",
        "sample_id",
        "image",
        "prediction",
        "confidence",
        "review_status",
        "doctor_note",
    ]
    available_columns = [column for column in display_columns if column in filtered.columns]
    st.dataframe(filtered[available_columns], hide_index=True, use_container_width=True)

    csv_output = filtered.to_csv(index=False)
    st.download_button(
        "Vaka Geçmişini CSV İndir",
        data=csv_output,
        file_name="case_history.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_model_results() -> None:
    st.markdown('<div class="section-title">Model Performans Sonuçları</div>', unsafe_allow_html=True)
    comparison = load_model_comparison()
    if comparison.empty:
        st.info("Model karşılaştırma verisi bulunamadı.")
        return

    best_row = comparison.iloc[0]
    has_hybrid_results = comparison["Run"].astype(str).eq("hybrid_ai").any()
    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("En İyi Model", str(best_row["Model"]))
    metric_2.metric("Accuracy", f"{best_row['Accuracy'] * 100:.2f}%")
    metric_3.metric("F1-score", f"{best_row['F1-score'] * 100:.2f}%")
    metric_4.metric("AUC", f"{best_row['AUC'] * 100:.2f}%")

    contributions = pd.DataFrame(
        [
            {
                "Katkı": "Karşılaştırmalı model analizi",
                "Açıklama": f"{len(comparison)} farklı model ve hibrit yaklaşım aynı değerlendirme ölçütleriyle karşılaştırıldı.",
            },
            *(
                [
                    {
                        "Katkı": "Hybrid AI yaklaşımı",
                        "Açıklama": "EfficientNetB0 özellik çıkarıcı olarak kullanıldı; SVM, Random Forest, AdaBoost, kNN, MLP ve Naive Bayes sınıflandırıcıları test edildi.",
                    }
                ]
                if has_hybrid_results
                else []
            ),
            {
                "Katkı": "Özel mimari",
                "Açıklama": "BM-CustomNet modeli transfer learning modelleriyle aynı tabloda değerlendirildi.",
            },
            {
                "Katkı": "Dengesiz veri yönetimi",
                "Açıklama": "Dengeli alt küme seçimi, sınıf ağırlıkları ve veri artırma birlikte kullanıldı.",
            },
            {
                "Katkı": "Açıklanabilir klinik arayüz",
                "Açıklama": "Vaka bazlı tahmin, Top-5 olasılık, Grad-CAM ısı haritası ve PDF rapor üretimi tek arayüzde sunuldu.",
            },
        ]
    )
    st.markdown('<div class="section-title">Araştırmanın Katkıları</div>', unsafe_allow_html=True)
    st.dataframe(contributions, hide_index=True, use_container_width=True)

    experiment_setup = pd.DataFrame(
        [
            {
                "Bölüm": "Veri hazırlama",
                "Çalışma": "Görüntüler yeniden boyutlandırıldı, normalize edildi ve eğitim setinde augmentation uygulandı.",
            },
            {
                "Bölüm": "Model ailesi",
                "Çalışma": f"{len(comparison)} farklı model karşılaştırıldı; transfer learning, BM-CustomNet ve hibrit AI sonuçları birlikte değerlendirildi.",
            },
            {
                "Bölüm": "Veri dengesizliği",
                "Çalışma": "Dengeli alt küme, sınıf ağırlıkları ve görüntü artırma birlikte kullanıldı.",
            },
            {
                "Bölüm": "Değerlendirme",
                "Çalışma": "Accuracy, precision, recall, F1-score, AUC, ROC eğrisi ve karışıklık matrisi raporlandı.",
            },
            {
                "Bölüm": "Ek deneyler",
                "Çalışma": "Parametre optimizasyonu, ablasyon çalışması ve çapraz doğrulama sonuçları ayrıca sunuldu.",
            },
        ]
    )
    st.markdown('<div class="section-title">Deneysel Kurulum</div>', unsafe_allow_html=True)
    st.dataframe(experiment_setup, hide_index=True, use_container_width=True)

    display = comparison.copy()
    for column in ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]:
        display[column] = display[column].map(lambda value: f"{value * 100:.2f}%")
    st.markdown('<div class="section-title">Model Karşılaştırma Tablosu</div>', unsafe_allow_html=True)
    st.dataframe(display.drop(columns=["Model Key", "Run"], errors="ignore"), hide_index=True, use_container_width=True)

    hybrid_tables = []
    for hybrid_path in sorted(Path("results/FINAL_PROJECT_RESULTS").glob("hybrid_ai*/hybrid_model_comparison.csv")):
        table = load_optional_table(hybrid_path)
        if table.empty:
            continue
        table["Run"] = hybrid_path.parent.name
        hybrid_tables.append(table)
    if hybrid_tables:
        hybrid_summary = pd.concat(hybrid_tables, ignore_index=True)
        hybrid_summary = hybrid_summary.sort_values("Accuracy", ascending=False)
        best_hybrid_run = str(hybrid_summary.iloc[0].get("Run", "hybrid_ai"))
        hybrid_features = load_optional_table(
            Path("results/FINAL_PROJECT_RESULTS") / best_hybrid_run / "hybrid_feature_extraction_summary.csv"
        )
        if not hybrid_features.empty:
            st.markdown('<div class="section-title">Hybrid AI Özellik Çıkarma Özeti</div>', unsafe_allow_html=True)
            st.dataframe(hybrid_features, hide_index=True, use_container_width=True)
        hybrid_display = hybrid_summary.copy()
        for column in ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]:
            if column in hybrid_display:
                hybrid_display[column] = hybrid_display[column].map(lambda value: f"{float(value) * 100:.2f}%")
        st.markdown('<div class="section-title">Hybrid AI Karşılaştırması</div>', unsafe_allow_html=True)
        st.dataframe(
            hybrid_display.drop(columns=["Model", "Feature Layer"], errors="ignore").head(12),
            hide_index=True,
            use_container_width=True,
        )

    best_auc_row = comparison.sort_values("AUC", ascending=False).iloc[0]
    result_summary = pd.DataFrame(
        [
            {
                "Ölçüt": "En yüksek accuracy",
                "Model": str(best_row["Model"]),
                "Sonuç": f"{best_row['Accuracy'] * 100:.2f}%",
            },
            {
                "Ölçüt": "En yüksek AUC",
                "Model": str(best_auc_row["Model"]),
                "Sonuç": f"{best_auc_row['AUC'] * 100:.2f}%",
            },
            {
                "Ölçüt": "Karşılaştırılan model sayısı",
                "Model": "Deney seti",
                "Sonuç": str(len(comparison)),
            },
        ]
    )
    st.markdown('<div class="section-title">Sonuç Değerlendirmesi</div>', unsafe_allow_html=True)
    st.dataframe(result_summary, hide_index=True, use_container_width=True)

    final_decision = pd.DataFrame(
        [
            {
                "Başlık": "Final model",
                "Değerlendirme": str(best_row["Model"]),
            },
            {
                "Başlık": "Seçim gerekçesi",
                "Değerlendirme": "Karşılaştırmalı test sonuçlarında en yüksek accuracy değerini verdi.",
            },
            {
                "Başlık": "Raporlanan kanıtlar",
                "Değerlendirme": "ROC eğrisi, karışıklık matrisi, sınıflandırma raporu ve metrik tabloları.",
            },
        ]
    )
    st.markdown('<div class="section-title">Final Model Seçimi</div>', unsafe_allow_html=True)
    st.dataframe(final_decision, hide_index=True, use_container_width=True)

    statistics = load_optional_table("results/FINAL_PROJECT_RESULTS/statistical_analysis.csv")
    if not statistics.empty:
        st.markdown('<div class="section-title">İstatistiksel Analiz</div>', unsafe_allow_html=True)
        st.dataframe(statistics, hide_index=True, use_container_width=True)

    best_model = str(best_row.get("Model Key", best_row["Model"]))
    final_model_dir = Path("results/FINAL_PROJECT_RESULTS") / best_model
    display_model_dir = Path("results/FINAL_PROJECT_RESULTS") / str(best_row["Model"])
    best_run_dir = final_model_dir
    summary_path = display_model_dir / "model_summary.csv"
    if not summary_path.exists():
        summary_path = best_run_dir / f"{best_model}_model_summary.csv"
    if summary_path.exists():
        try:
            summary = pd.read_csv(summary_path)
            st.markdown('<div class="section-title">Model Özeti</div>', unsafe_allow_html=True)
            st.dataframe(summary, hide_index=True, use_container_width=True)
        except Exception:
            pass

    evidence_options = []
    for _, row in comparison.iterrows():
        model_name = str(row["Model"])
        model_key = str(row.get("Model Key", model_name))
        images = collect_model_evidence_images(model_key, model_name)
        tables = collect_model_evidence_tables(model_key, model_name)
        if images or tables:
            evidence_options.append((model_name, model_key, images, tables))

    if evidence_options:
        st.markdown('<div class="section-title">Seçilen Modelin Final Değerlendirmesi</div>', unsafe_allow_html=True)
        option_labels = [item[0] for item in evidence_options]
        default_index = next(
            (index for index, (_, key, _, _) in enumerate(evidence_options) if key == best_model),
            0,
        )
        selected_label = st.selectbox(
            "Ayrıntılı değerlendirme modeli",
            option_labels,
            index=default_index,
            key=f"final_evidence_model_{best_model}",
        )
        _, _, selected_images, selected_tables = evidence_options[option_labels.index(selected_label)]
        if selected_images:
            image_columns = st.columns(2)
            for shown, (label, path) in enumerate(selected_images):
                modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                with image_columns[shown % 2]:
                    st.image(
                        str(path),
                        caption=f"{selected_label} - {label}",
                        use_container_width=True,
                    )
        if selected_tables:
            st.markdown('<div class="section-title">Seçili Model Sayısal Kanıtları</div>', unsafe_allow_html=True)
            confusion_metric_path = next(
                (path for label, path in selected_tables if label == "Karışıklık Matrisi Tablosu"),
                None,
            )
            if confusion_metric_path is not None:
                medical_metrics = summarize_confusion_metrics(confusion_metric_path)
                if not medical_metrics.empty:
                    st.markdown('<div class="section-title">Tıbbi Değerlendirme Metrikleri</div>', unsafe_allow_html=True)
                    st.dataframe(medical_metrics, hide_index=True, use_container_width=True)
            tabs = st.tabs([label for label, _ in selected_tables])
            for tab, (_, path) in zip(tabs, selected_tables):
                with tab:
                    table = load_optional_table(path)
                    if table.empty:
                        st.info("Tablo verisi bulunamadı.")
                        continue
                    first_column = str(table.columns[0])
                    if first_column.startswith("Unnamed"):
                        table = table.rename(columns={table.columns[0]: "Sınıf"})
                    st.dataframe(table, hide_index=True, use_container_width=True)

    secondary_sections = [
        ("Ablasyon Testleri", [Path("results/FINAL_PROJECT_RESULTS/ablation/ablation_tests.csv")], "*ablasyon_testleri*/ablasyon_testleri_ozeti.csv"),
        ("Çapraz Doğrulama", [Path("results/FINAL_PROJECT_RESULTS/cross_validation/cross_validation_folds.csv")], "*cross_validation*/cross_validation_folds.csv"),
        ("Çapraz Doğrulama Ortalama ve Standart Sapma", [Path("results/FINAL_PROJECT_RESULTS/cross_validation/cross_validation_mean_std.csv")], "*cross_validation*/cross_validation_mean_std.csv"),
        (
            "Parametre Optimizasyonu",
            [
                Path("results/FINAL_PROJECT_RESULTS/secondary_experiments/parameter_optimization_summary.csv"),
                Path("results/FINAL_PROJECT_RESULTS/optimization/optimization_summary.csv"),
            ],
            "*parametre_optimizasyonu*/parametre_optimizasyonu_ozeti.csv",
        ),
        (
            "En İyi Parametreler",
            [
                Path("results/FINAL_PROJECT_RESULTS/secondary_experiments/parameter_optimization_best_values.csv"),
                Path("results/FINAL_PROJECT_RESULTS/optimization/best_values.csv"),
            ],
            "*parametre_optimizasyonu*/parametre_optimizasyonu_en_iyi_degerler.csv",
        ),
    ]
    for title, final_candidates, pattern in secondary_sections:
        matches = [path for path in final_candidates if path.exists()]
        matches.extend(sorted(Path("results").glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True))
        if not matches:
            continue
        table = load_optional_table(matches[0])
        if table.empty:
            continue
        st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
        st.dataframe(table, hide_index=True, use_container_width=True)


def render_dashboard() -> None:
    if not st.session_state.current_case_id:
        st.session_state.current_case_id = generate_case_id()

    render_sidebar()

    st.markdown('<div class="app-shell">', unsafe_allow_html=True)
    render_top_bar()
    render_ai_command_center()
    render_dashboard_header()
    render_model_status()
    render_case_statistics()
    render_workflow_strip()
    render_research_achievements()
    render_hall_of_models()

    analysis_tab, archive_tab, model_tab, experimental_tab = st.tabs(
        ["Dashboard", "Clinical Cases", "Model Comparison", "AI Research Evidence"]
    )
    with analysis_tab:
        render_case_analysis()
    with archive_tab:
        render_case_archive()
    with model_tab:
        render_model_results()
    with experimental_tab:
        render_experimental_results()

    st.markdown(
        """
        <div class="footer-note">
            Developed for Academic Research<br>
            Department of Computer Engineering · 2026
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


apply_styles()
initialize_session()

if st.query_params.get("logout") == "1":
    st.query_params.clear()
    logout()

if not st.session_state.authenticated:
    render_login()
    st.stop()

render_dashboard()
