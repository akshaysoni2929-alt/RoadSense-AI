import streamlit as st
import time
import streamlit.components.v1 as components
import cv2
from pathlib import Path
import tempfile
import folium
import json
import os
import math
import pandas as pd
import html as htmllib

from speed_engine import (
    calculate_turn_radius,
    calculate_safe_speed_and_physics
)
from vision_engine import (
    get_yolo_model,
    get_voice_alert_text,
    process_video_frame
)
from alert_coordinator import (
    clear_pending_alerts,
    dispatch_next_alert,
    enqueue_alert,
    generate_road_risk_event,
)
from video_pipeline import (
    MAX_VIDEO_SIZE_BYTES,
    OUTPUT_VIDEO_EXTENSION,
    OUTPUT_VIDEO_FORMAT,
    VideoProcessingError,
    process_video_file,
    remove_temp_file,
    stage_uploaded_video,
    uploaded_file_digest,
    validate_video_file,
)

# App.py only reads these generated data files. Avoid importing osm_engine
# here because that also imports the much heavier OSMnx/GeoPandas stack.
PROJECT_ROOT = Path(__file__).resolve().parent
CSV_FILE = PROJECT_ROOT / "data" / "osm" / "nh52_curvature.csv"
GEOJSON_FILE = PROJECT_ROOT / "data" / "osm" / "nh52_segments.geojson"

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RoadSense-AI | Road Safety Intelligence",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. SESSION STATE
# =========================================================

if "video_events" not in st.session_state:
    st.session_state.video_events = []

if "last_voice_alerts" not in st.session_state:
    st.session_state.last_voice_alerts = {}

if "processed_video_id" not in st.session_state:
    st.session_state.processed_video_id = None

if "processed_video_path" not in st.session_state:
    st.session_state.processed_video_path = None

if "last_browser_speech_at" not in st.session_state:
    st.session_state.last_browser_speech_at = 0.0

# =========================================================
# 3. UI HELPERS (HTML builders, logo, alert boxes)
# =========================================================

def _h(s):
    """Collapse multi-line HTML into one line so Markdown never
    mistakes indented HTML for a code block."""
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def esc(x):
    return htmllib.escape(str(x))


def box(kind, text, icon=""):
    """Custom alert box. kind: danger | ok | info | warn.
    Colours are set explicitly per theme, so text is always visible."""
    return _h(
        f"""
        <div class="rs-box rs-{kind}">
            <span class="rs-ico">{icon}</span>
            <span class="rs-msg">{text}</span>
        </div>
        """
    )


def show(target, kind, text, icon=""):
    """Render a custom box in st / st.empty() / any container."""
    target.markdown(box(kind, text, icon), unsafe_allow_html=True)


def logo_svg(uid, size=56):
    """Inline SVG logo: road in perspective with radar arcs."""
    return _h(
        f"""
        <svg class="rs-logo" width="{size}" height="{size}" viewBox="0 0 64 64"
             xmlns="http://www.w3.org/2000/svg" aria-label="RoadSense-AI logo">
            <defs>
                <linearGradient id="rsg{uid}" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stop-color="#00E5FF"/>
                    <stop offset="1" stop-color="#7C4DFF"/>
                </linearGradient>
            </defs>
            <rect x="2" y="2" width="60" height="60" rx="16"
                  fill="rgba(0,229,255,0.08)" stroke="url(#rsg{uid})" stroke-width="2"/>
            <path d="M20 54 L30 28 H34 L44 54 Z" fill="rgba(0,229,255,0.10)"
                  stroke="url(#rsg{uid})" stroke-width="2.2" stroke-linejoin="round"/>
            <path d="M32 50 V45 M32 41 V36 M32 32 V30" stroke="#00E5FF"
                  stroke-width="2.4" stroke-linecap="round"/>
            <path d="M16 22 Q32 6 48 22" fill="none" stroke="url(#rsg{uid})"
                  stroke-width="2.2" stroke-linecap="round"/>
            <path d="M22 25 Q32 15 42 25" fill="none" stroke="url(#rsg{uid})"
                  stroke-width="2.2" stroke-linecap="round" opacity="0.75"/>
            <circle cx="32" cy="22" r="2" fill="#00E5FF"/>
        </svg>
        """
    )


def hud_card(label, value, unit, sub, tone="", bar=None):
    unit_html = f'<span class="hud-unit">{unit}</span>' if unit else ""
    bar_html = (
        f'<div class="hud-bar"><span class="{tone}" style="width:{bar}%"></span></div>'
        if bar is not None else ""
    )
    return _h(
        f"""
        <div class="hud-card" tabindex="0">
            <div class="hud-label">{label}</div>
            <div class="hud-val {tone}">{value}{unit_html}</div>
            <div class="hud-sub">{sub}</div>
            {bar_html}
        </div>
        """
    )

# =========================================================
# 4. THEME SELECTION
# =========================================================

st.sidebar.markdown(
    _h(
        f"""
        <div class="brand-area">
            <div class="brand-icon">{logo_svg("sb", 46)}</div>
            <div>
                <div class="brand-title">RoadSense-AI</div>
                <div class="brand-subtitle">Road intelligence system</div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🎨 Appearance")

theme_choice = st.sidebar.radio(
    "Select Dashboard Theme",
    ["🌙 Dark Cockpit", "☀️ Light Mode"],
    index=0,
    horizontal=False
)

is_dark = theme_choice == "🌙 Dark Cockpit"

# Carto dark_matter now needs an API key ("API KEY REQUIRED" watermark),
# so both themes use free OpenStreetMap tiles. Dark mode is achieved
# with a CSS filter injected inside the map itself (see section 14).
map_style = "OpenStreetMap"

THEMES = {
    "dark": {
        "APP_BG": "#050B16",
        "SIDEBAR_BG": "#070F1D",
        "PANEL_BG": "#0A1628",
        "CARD_BG": "rgba(14,28,52,0.82)",
        "TEXT": "#E6F1FF",
        "MUTED": "#8FA8C8",
        "BORDER": "rgba(0,229,255,0.24)",
        "BORDER_STRONG": "rgba(0,229,255,0.55)",
        "INPUT_BG": "#0E1C34",
        "MENU_BG": "#0E1C34",
        "NEON": "#00E5FF",
        "NEON2": "#7C4DFF",
        "NEON_SOFT": "rgba(0,229,255,0.12)",
        "NEON2_SOFT": "rgba(124,77,255,0.14)",
        "GOOD": "#00FF9D",
        "WARN": "#FFB020",
        "DANGER": "#FF3D71",
        "GLOW": "0 0 22px rgba(0,229,255,0.40)",
        "DANGER_BG": "rgba(255,61,113,0.14)",
        "DANGER_TEXT": "#FFD9E2",
        "OK_BG": "rgba(0,255,157,0.10)",
        "OK_TEXT": "#C8FFE9",
        "INFO_BG": "rgba(0,229,255,0.10)",
        "INFO_TEXT": "#CFF7FF",
        "WARN_BG": "rgba(255,176,32,0.13)",
        "WARN_TEXT": "#FFE9BF",
        "MAP_FILTER": "invert(100%) hue-rotate(180deg) brightness(95%) contrast(90%) saturate(0.75)",
        "MAP_UI_BG": "#0E1C34",
        "MAP_UI_TEXT": "#E6F1FF",
    },
    "light": {
        "APP_BG": "#EFF5FF",
        "SIDEBAR_BG": "#FFFFFF",
        "PANEL_BG": "#FFFFFF",
        "CARD_BG": "rgba(255,255,255,0.95)",
        "TEXT": "#0B1B33",
        "MUTED": "#51637F",
        "BORDER": "rgba(0,119,255,0.24)",
        "BORDER_STRONG": "rgba(0,119,255,0.60)",
        "INPUT_BG": "#FFFFFF",
        "MENU_BG": "#FFFFFF",
        "NEON": "#0077FF",
        "NEON2": "#6D28D9",
        "NEON_SOFT": "rgba(0,119,255,0.10)",
        "NEON2_SOFT": "rgba(109,40,217,0.10)",
        "GOOD": "#0A9F6B",
        "WARN": "#B45309",
        "DANGER": "#D61F4F",
        "GLOW": "0 6px 22px rgba(0,119,255,0.28)",
        "DANGER_BG": "#FFE9EE",
        "DANGER_TEXT": "#7A0A26",
        "OK_BG": "#E3F8EF",
        "OK_TEXT": "#065F3F",
        "INFO_BG": "#E6F1FF",
        "INFO_TEXT": "#0B3A78",
        "WARN_BG": "#FFF4E0",
        "WARN_TEXT": "#7A4306",
        "MAP_FILTER": "none",
        "MAP_UI_BG": "#FFFFFF",
        "MAP_UI_TEXT": "#0B1B33",
    },
}

T = THEMES["dark" if is_dark else "light"]

# =========================================================
# 5. COMPLETE UI STYLING
# =========================================================

css = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --app-bg: __APP_BG__;
    --sidebar-bg: __SIDEBAR_BG__;
    --panel-bg: __PANEL_BG__;
    --card-bg: __CARD_BG__;
    --text: __TEXT__;
    --muted: __MUTED__;
    --border: __BORDER__;
    --border-strong: __BORDER_STRONG__;
    --input-bg: __INPUT_BG__;
    --menu-bg: __MENU_BG__;
    --neon: __NEON__;
    --neon2: __NEON2__;
    --neon-soft: __NEON_SOFT__;
    --neon2-soft: __NEON2_SOFT__;
    --good: __GOOD__;
    --warn: __WARN__;
    --danger: __DANGER__;
    --glow: __GLOW__;
    --danger-bg: __DANGER_BG__;
    --danger-text: __DANGER_TEXT__;
    --ok-bg: __OK_BG__;
    --ok-text: __OK_TEXT__;
    --info-bg: __INFO_BG__;
    --info-text: __INFO_TEXT__;
    --warn-bg: __WARN_BG__;
    --warn-text: __WARN_TEXT__;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    -webkit-tap-highlight-color: transparent;
}

.stApp {
    background:
        radial-gradient(900px 420px at 8% -8%, var(--neon-soft), transparent 60%),
        radial-gradient(800px 420px at 100% 0%, var(--neon2-soft), transparent 60%),
        var(--app-bg);
    color: var(--text);
}

[data-testid="stMain"] { background: transparent; }

/* ---------- LAYOUT ---------- */

[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 0.8rem !important;
    padding-bottom: 1.2rem !important;
    max-width: 1500px;
}

header[data-testid="stHeader"] { background: transparent; }

header[data-testid="stHeader"] *,
[data-testid="stToolbar"] *,
[data-testid="stSidebarCollapseButton"] *,
[data-testid="stExpandSidebarButton"] * {
    color: var(--text) !important;
}

hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, transparent, var(--border-strong), transparent) !important;
    opacity: 0.7;
}

/* ---------- TEXT (visible in both themes) ---------- */

.stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label p,
[data-testid="stCheckbox"] label span {
    color: var(--text) !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: var(--muted) !important;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background: var(--sidebar-bg) !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid var(--border);
    box-shadow: 4px 0 24px rgba(0,0,0,0.10);
}

[data-testid="stSidebar"] h3 {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.3px;
    padding-left: 10px;
    border-left: 3px solid var(--neon);
}

.brand-area {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 2px 10px 2px;
}

.brand-icon { line-height: 0; }

.brand-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 0.5px;
    background: linear-gradient(90deg, var(--neon), var(--neon2));
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-subtitle {
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 0.6px;
    margin-top: 3px;
}

.rs-logo { filter: drop-shadow(0 0 8px var(--neon-soft)) drop-shadow(0 0 6px var(--neon)); }

/* ---------- SELECT / INPUTS / MENUS ---------- */

[data-baseweb="select"] > div {
    background: var(--input-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    transition: all .2s ease;
}

[data-baseweb="select"] > div:hover,
[data-baseweb="select"] > div:focus-within {
    border-color: var(--neon) !important;
    box-shadow: var(--glow);
}

[data-baseweb="select"] * { color: var(--text) !important; }
[data-baseweb="select"] svg { fill: var(--neon) !important; }

input, textarea {
    background: var(--input-bg) !important;
    color: var(--text) !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background: var(--menu-bg) !important;
    border: 1px solid var(--border) !important;
}

[data-baseweb="popover"] *,
[data-baseweb="menu"] *,
[role="listbox"] * { color: var(--text) !important; }

[role="option"] { background: var(--menu-bg) !important; }
[role="option"]:hover,
[role="option"][aria-selected="true"] { background: var(--neon-soft) !important; }

/* ---------- SLIDER / CHECKBOX / RADIO ---------- */

[data-testid="stSliderThumbValue"] { color: var(--neon) !important; font-weight: 700; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: var(--muted) !important; }

[data-testid="stCheckbox"] label,
[data-testid="stRadio"] label { min-height: 40px; align-items: center; }

/* ---------- HERO ---------- */

.rs-hero {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 18px;
    padding: 26px 32px;
    margin-bottom: 20px;
    border-radius: 22px;
    background: linear-gradient(135deg, var(--card-bg), var(--panel-bg));
    border: 1px solid var(--border-strong);
    box-shadow: var(--glow), inset 0 0 40px var(--neon-soft);
}

.rs-hero::after {
    content: "";
    position: absolute;
    top: 0; left: -40%;
    width: 40%; height: 100%;
    background: linear-gradient(90deg, transparent, var(--neon-soft), transparent);
    animation: rs-scan 5s linear infinite;
    pointer-events: none;
}

@keyframes rs-scan { to { left: 120%; } }

.rs-hero-left { display: flex; align-items: center; gap: 20px; position: relative; z-index: 1; }

.rs-title {
    font-family: 'Orbitron', sans-serif;
    font-weight: 800;
    font-size: 2.3rem;
    letter-spacing: 2px;
    line-height: 1.1;
    background: linear-gradient(90deg, var(--neon), var(--neon2));
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 10px var(--neon-soft));
}

.rs-tagline { color: var(--text); font-size: 1rem; font-weight: 500; margin-top: 6px; }

.rs-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }

.rs-chips span {
    font-size: 12px;
    font-weight: 600;
    color: var(--neon);
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--neon-soft);
}

.rs-status {
    position: relative;
    z-index: 1;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 18px;
    border-radius: 999px;
    border: 1px solid var(--good);
    color: var(--good);
    background: var(--ok-bg);
    font-weight: 700;
    font-size: 12px;
    letter-spacing: 0.8px;
}

.rs-dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    background: var(--good);
    box-shadow: 0 0 8px var(--good);
    animation: rs-pulse 1.4s infinite;
}

@keyframes rs-pulse { 50% { opacity: .3; transform: scale(.7); } }

/* ---------- SECTION HEADINGS ---------- */

.section-heading {
    font-family: 'Orbitron', sans-serif;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.6px;
    color: var(--text);
    margin: 8px 0 4px 0;
}

.section-description {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 12px;
}

/* ---------- TELEMETRY CARDS ---------- */

.hud-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    box-sizing: border-box;
    height: 150px;
    min-height: 150px;
    padding: 12px 10px;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: stretch;
    backdrop-filter: blur(10px);
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
    outline: none;
    cursor: default;
}

.hud-card:hover,
.hud-card:active,
.hud-card:focus {
    transform: translateY(-4px);
    border-color: var(--neon);
    box-shadow: var(--glow);
}

.hud-label {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.2px;
    font-weight: 700;
}

.hud-val {
    font-family: 'Orbitron', sans-serif;
    font-size: 27px;
    font-weight: 800;
    color: var(--text);
    margin-top: 10px;
}

.hud-unit { font-size: 13px; margin-left: 5px; font-weight: 600; }

.hud-val.danger { color: var(--danger); text-shadow: 0 0 14px var(--danger); }
.hud-val.neon   { color: var(--neon);   text-shadow: 0 0 14px var(--neon-soft), 0 0 4px var(--neon-soft); }
.hud-val.good   { color: var(--good);   text-shadow: 0 0 14px var(--good); }
.hud-val.warn   { color: var(--warn);   text-shadow: 0 0 14px var(--warn); }

.hud-sub { font-size: 11px; color: var(--muted); margin-top: 6px; }

.speedometer-card {
    align-items: center;
    padding: 12px 8px;
}

.speedometer-gauge {
    width: 88px;
    height: 88px;
    flex: 0 0 88px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 5px auto 2px auto;
    border-radius: 50%;
}

.speedometer-center {
    width: 68px;
    height: 68px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: var(--panel-bg);
    box-shadow: inset 0 0 12px rgba(0,0,0,0.22);
}

.speedometer-value {
    color: var(--text);
    font-family: 'Orbitron', sans-serif;
    font-size: 20px;
    font-weight: 800;
    line-height: 1.15;
}

.speedometer-unit {
    color: var(--neon);
    font-size: 10px;
    font-weight: 700;
    margin-top: 2px;
}

.speedometer-card .hud-sub {
    margin-top: 2px;
}

.hud-bar {
    height: 5px;
    border-radius: 99px;
    background: var(--neon-soft);
    margin: 10px 14px 0 14px;
    overflow: hidden;
}

.hud-bar span { display: block; height: 100%; border-radius: 99px; background: var(--neon); }
.hud-bar span.danger { background: var(--danger); box-shadow: 0 0 8px var(--danger); }
.hud-bar span.warn   { background: var(--warn); }
.hud-bar span.good   { background: var(--good); }

/* ---------- ALERT BOXES (explicit colours, always visible) ---------- */

.rs-box {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 15px 20px;
    margin: 12px 0;
    border-radius: 14px;
    font-size: 14.5px;
    font-weight: 500;
    line-height: 1.5;
}

.rs-box .rs-ico { font-size: 22px; line-height: 1; }
.rs-box .rs-msg, .rs-box .rs-msg * { color: inherit !important; }

.rs-danger {
    background: var(--danger-bg);
    color: var(--danger-text);
    border: 1px solid var(--danger);
    box-shadow: 0 0 18px var(--danger-bg);
    animation: rs-alert-pulse 1.8s ease-in-out infinite;
}

@keyframes rs-alert-pulse {
    50% { box-shadow: 0 0 26px var(--danger); }
}

.rs-ok   { background: var(--ok-bg);   color: var(--ok-text);   border: 1px solid var(--good); }
.rs-info { background: var(--info-bg); color: var(--info-text); border: 1px solid var(--border-strong); }
.rs-warn { background: var(--warn-bg); color: var(--warn-text); border: 1px solid var(--warn); }

/* native alerts fallback */
[data-testid="stAlert"] {
    background: var(--info-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px;
}
[data-testid="stAlert"] * { color: var(--info-text) !important; }

/* GPS warning uses a pale surface in both themes; pin its text to a dark
   foreground so the app's dark-theme text rules cannot wash it out. */
#rs-gps-warning,
#rs-gps-warning * {
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    opacity: 1 !important;
}

/* ---------- BUTTONS ---------- */

.stButton > button {
    min-height: 44px;
    border-radius: 12px;
    font-weight: 650;
    border: 1px solid var(--neon);
    background: var(--neon-soft);
    color: var(--text) !important;
    transition: all .2s ease;
}

.stButton > button *  { color: var(--text) !important; }

.stButton > button:hover,
.stButton > button:active,
.stButton > button:focus {
    background: var(--neon-soft);
    box-shadow: var(--glow);
    border-color: var(--neon);
}

/* ---------- FILE UPLOADER ---------- */

[data-testid="stFileUploader"] {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 12px;
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--input-bg) !important;
    border: 1.5px dashed var(--neon) !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderFile"] * { color: var(--text) !important; }

[data-testid="stFileUploaderDropzone"] small { color: var(--muted) !important; }

[data-testid="stFileUploaderDropzone"] button {
    background: transparent !important;
    color: var(--neon) !important;
    border: 1px solid var(--neon) !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploaderDropzone"] button * { color: var(--neon) !important; }

[data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--neon-soft) !important;
    box-shadow: var(--glow);
}

[data-testid="stTooltipIcon"] svg { color: var(--muted) !important; }

/* ---------- METRIC (Hazard Nodes) ---------- */

[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--border);
    padding: 14px 16px;
    border-radius: 16px;
    transition: all .25s ease;
}

[data-testid="stMetric"]:hover { border-color: var(--neon); box-shadow: var(--glow); }

[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * { color: var(--text) !important; }

[data-testid="stMetricValue"] {
    font-family: 'Orbitron', sans-serif;
    text-shadow: 0 0 10px var(--neon-soft);
}

/* ---------- VIDEO / IMAGE / MAP ---------- */

[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid var(--border-strong);
    box-shadow: var(--glow);
}

iframe[title*="folium"] {
    border-radius: 16px;
    border: 1px solid var(--border-strong);
    box-shadow: var(--glow);
}

[data-testid="stProgressBar"] { padding-top: 5px; }

/* ---------- EVENT SUMMARY ---------- */

.rs-event {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 8px;
    border-radius: 12px;
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-left: 3px solid var(--neon);
    color: var(--text);
    transition: all .2s ease;
}

.rs-event:hover { border-color: var(--neon); box-shadow: var(--glow); }
.rs-event b { color: var(--text); }
.rs-event .rs-dist { margin-left: auto; color: var(--neon); font-weight: 700; }

/* ---------- FOOTER ---------- */

.rs-footer { text-align: center; padding: 12px 0; }
.rs-footer .t1 { font-family: 'Orbitron', sans-serif; font-size: 13px; font-weight: 700; color: var(--text); }
.rs-footer .t2 { font-size: 12px; color: var(--muted); margin-top: 6px; }
.rs-footer .t3 { font-size: 11px; color: var(--muted); margin-top: 4px; }

/* ---------- SCROLLBAR ---------- */


/* ---------- SCROLLBAR ---------- */

html {
    scrollbar-width: auto;
    scrollbar-color: #00AFC7 #0A1628;
}

body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    scrollbar-width: auto !important;
    scrollbar-color: #00AFC7 #0A1628 !important;
}

::-webkit-scrollbar {
    width: 12px !important;
    height: 12px !important;
}

::-webkit-scrollbar-thumb {
    background: #00AFC7 !important;
    border: 2px solid #0A1628;
    border-radius: 99px;
}

::-webkit-scrollbar-track {
    background: #0A1628 !important;
}

::-webkit-scrollbar-thumb:hover {
    background: #00E5FF !important;
}

/* =====================================================
   MOBILE LAYOUT  (phones, viewport <= 700px)
   Everything below lives inside this media query, so the
   desktop/laptop styles above are not affected.

   Rows are matched by what they CONTAIN (:has) and their
   direct children (> *) instead of Streamlit's internal
   test-ids, because those names differ between Streamlit
   versions ("column" vs "stColumn").
   ===================================================== */

@media (max-width: 700px) {

    /* ---------- page frame ---------- */

    [data-testid="stMainBlockContainer"],
    .block-container {
        padding: 3.4rem 0.75rem 1.5rem !important;
    }

    /* ---------- header ---------- */

    .rs-hero {
        flex-direction: column;
        align-items: stretch;
        flex-wrap: nowrap;
        gap: 12px;
        padding: 16px 14px;
        margin-bottom: 16px;
        border-radius: 18px;
    }

    /* logo + title on one row, description and chips below */
    .rs-hero-left {
        display: grid;
        grid-template-columns: auto minmax(0, 1fr);
        grid-template-areas:
            "logo title"
            "tag  tag"
            "chips chips";
        column-gap: 12px;
        row-gap: 10px;
        align-items: center;
        width: 100%;
        min-width: 0;
    }

    .rs-hero-logo { grid-area: logo; line-height: 0; }
    .rs-hero-text { display: contents; }
    .rs-logo { width: 52px; height: 52px; }

    .rs-title {
        grid-area: title;
        min-width: 0;
        font-size: clamp(1.1rem, 6.1vw, 1.6rem);
        letter-spacing: 0.4px;
        line-height: 1.15;
        white-space: nowrap;
    }

    .rs-tagline {
        grid-area: tag;
        margin-top: 0;
        font-size: 0.9rem;
        line-height: 1.45;
    }

    .rs-chips {
        grid-area: chips;
        gap: 6px;
        margin-top: 0;
    }

    .rs-chips span {
        max-width: 100%;
        padding: 4px 10px;
        font-size: 10.5px;
        line-height: 1.35;
        white-space: normal;
    }

    .rs-status {
        align-self: flex-start;
        padding: 6px 12px;
        font-size: 10.5px;
        letter-spacing: 0.3px;
    }

    /* ---------- section headings ---------- */

    .section-heading {
        font-family: 'Inter', sans-serif;
        font-size: 1rem;
        line-height: 1.4;
        letter-spacing: 0;
        overflow-wrap: anywhere;
    }

    .section-description {
        font-size: 0.84rem;
        line-height: 1.45;
        margin-bottom: 10px;
    }

    /* ---------- telemetry cards: speedometer full width, then 2 x 2 ---------- */

    [data-testid="stHorizontalBlock"]:has(.hud-card) {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 10px !important;
        align-items: stretch !important;
    }

    [data-testid="stHorizontalBlock"]:has(.hud-card) > * {
        width: auto !important;
        min-width: 0 !important;
        flex: none !important;
        padding: 0 !important;
    }

    [data-testid="stHorizontalBlock"]:has(.hud-card) > *:first-child {
        grid-column: 1 / -1;
    }

    /* Streamlit gives markdown blocks a -1rem bottom margin; inside the
       card grid that makes each row 16px shorter than its card. */
    [data-testid="stHorizontalBlock"]:has(.hud-card) [data-testid="stMarkdownContainer"] {
        margin-bottom: 0 !important;
    }

    .hud-card {
        height: 122px;
        min-height: 122px;
        padding: 10px 8px 12px;
        border-radius: 15px;
    }

    /* touch screens keep :hover "stuck"; don't lift cards there */
    .hud-card:hover,
    .hud-card:active,
    .hud-card:focus {
        transform: none;
    }

    /* two-line label slot keeps the values aligned across cards */
    .hud-label {
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 2.7em;
        font-size: 10px;
        letter-spacing: 0.5px;
        line-height: 1.35;
        overflow-wrap: anywhere;
    }

    .hud-val {
        margin-top: 6px;
        font-size: clamp(20px, 6.2vw, 26px);
        line-height: 1.2;
        overflow-wrap: anywhere;
    }

    .hud-unit { font-size: 11px; margin-left: 4px; }

    .hud-sub {
        margin-top: 6px;
        font-size: 10px;
        line-height: 1.35;
        overflow-wrap: anywhere;
    }

    .hud-bar { margin: auto 10px 0 10px; }
    .hud-val + .hud-sub + .hud-bar { margin-top: 8px; }

    /* speedometer: gauge on the left, label + source on the right */
    .hud-card.speedometer-card {
        height: auto;
        min-height: 0;
        display: grid;
        grid-template-columns: 92px auto;
        grid-template-areas:
            "gauge label"
            "gauge sub";
        column-gap: 18px;
        row-gap: 2px;
        align-items: center;
        justify-content: center;
        text-align: left;
        padding: 12px 18px;
    }

    .speedometer-card .hud-label {
        grid-area: label;
        align-self: end;
        justify-content: flex-start;
        min-height: 0;
        font-size: 11px;
    }

    .speedometer-card .hud-sub {
        grid-area: sub;
        align-self: start;
        margin-top: 0;
        font-size: 11px;
    }

    .speedometer-gauge {
        grid-area: gauge;
        width: 88px;
        height: 88px;
        flex: none;
        margin: 0;
    }

    .speedometer-center { width: 68px; height: 68px; }

    /* ---------- metric rows (NH52 + GPS): two columns, odd one spans ---------- */

    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]):not(:has(.rs-ws-anchor)) {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 10px !important;
    }

    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]):not(:has(.rs-ws-anchor)) > * {
        width: auto !important;
        min-width: 0 !important;
        flex: none !important;
        padding: 0 !important;
    }

    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]):not(:has(.rs-ws-anchor)) > *:last-child:nth-child(odd) {
        grid-column: 1 / -1;
    }

    [data-testid="stMetric"] { padding: 12px 14px; }
    /* Streamlit truncates metric labels with "..."; let them wrap on phones */
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }
    [data-testid="stMetricValue"] { font-size: 1.35rem !important; }

    /* ---------- alert boxes ---------- */

    .rs-box {
        gap: 12px;
        padding: 12px 14px;
        margin: 10px 0;
        border-radius: 12px;
        font-size: 13.5px;
        line-height: 1.5;
        overflow-wrap: anywhere;
    }

    .rs-box .rs-ico { font-size: 20px; flex: 0 0 auto; }
    .rs-box .rs-msg { min-width: 0; }

    /* ---------- AI Vision + Map: stack full width ---------- */

    [data-testid="stHorizontalBlock"]:has(.rs-ws-anchor) {
        display: flex !important;
        flex-direction: column !important;
        flex-wrap: nowrap !important;
        gap: 1.4rem !important;
    }

    [data-testid="stHorizontalBlock"]:has(.rs-ws-anchor) > * {
        width: 100% !important;
        min-width: 0 !important;
        flex: none !important;
    }

    /* ---------- controls: comfortable touch targets ---------- */

    .stButton > button { width: 100%; min-height: 48px; }
    [data-baseweb="select"] > div { min-height: 46px; }

    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label { min-height: 44px; }

    [data-testid="stFileUploader"] { padding: 10px; }

    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }

    /* ---------- map ---------- */

    iframe[title*="folium"] { max-width: 100%; }

    /* ---------- event list + footer ---------- */

    .rs-event {
        gap: 10px;
        padding: 10px 12px;
        font-size: 14px;
    }

    .rs-footer .t1 { font-size: 12px; }
    .rs-footer .t2,
    .rs-footer .t3 { overflow-wrap: anywhere; }
}

/* very small phones (<= 360px wide) */
@media (max-width: 360px) {
    [data-testid="stMainBlockContainer"],
    .block-container { padding-left: 0.6rem !important; padding-right: 0.6rem !important; }

    .rs-hero { padding: 14px 12px; }
    .rs-logo { width: 46px; height: 46px; }
    .rs-title { font-size: clamp(1rem, 5.6vw, 1.3rem); }
    .rs-chips span { font-size: 10px; padding: 4px 8px; }

    .hud-card { padding: 10px 6px 12px; }
    .hud-card.speedometer-card { padding: 12px 12px; column-gap: 12px; }
    .hud-val { font-size: clamp(18px, 6vw, 22px); }
}

</style>
"""

for key, value in T.items():
    css = css.replace(f"__{key}__", value)

st.markdown(css, unsafe_allow_html=True)

# =========================================================
# 6. AI MODEL
# =========================================================

@st.cache_resource
def load_ai():
    return get_yolo_model()

# =========================================================
# 7. VOICE ALERT FUNCTION
# =========================================================

def speak_realtime_browser(text, lang_choice):
    lang_map = {
        "Hindi (हिंदी)": "hi-IN",
        "English": "en-IN",
        "Marathi (मराठी)": "mr-IN",
        "Tamil (தமிழ்)": "ta-IN",
        "Telugu (తెలుగు)": "te-IN"
    }

    bcp_lang = lang_map.get(lang_choice, "hi-IN")

    safe_text = json.dumps(str(text))
    safe_lang = json.dumps(bcp_lang)

    js_code = f"""
    <script>
        const synth = window.speechSynthesis;
        if (synth && window.SpeechSynthesisUtterance) {{
            const message = new SpeechSynthesisUtterance({safe_text});
            const language = {safe_lang};
            message.lang = language;
            message.rate = 1.0;
            const baseLanguage = language.slice(0, 2).toLowerCase();
            let submitted = false;
            const submitSpeech = () => {{
                if (submitted) return;
                submitted = true;
                const voices = synth.getVoices();
                const voice = voices.find(
                    item => item.lang.toLowerCase().startsWith(baseLanguage)
                );
                if (voice) message.voice = voice;
                // Browser speechSynthesis serializes utterances; never cancel
                // an existing warning when another event arrives.
                synth.speak(message);
            }};
            if (synth.getVoices().length) {{
                submitSpeech();
            }} else {{
                synth.addEventListener("voiceschanged", submitSpeech, {{once:true}});
                window.setTimeout(submitSpeech, 700);
            }}
        }}
    </script>
    """

    components.html(js_code, height=1)
    # =========================================================
# YOLO DETECTION -> VOICE ALERT CONNECTION
# =========================================================

def speak_yolo_hazard(
    close_hazard,
    video_timestamp_ms=None,
    source_id="webcam",
    include_gps_telemetry=False,
):
    """Create a visible YOLO warning and enqueue it through the shared queue."""
    if not close_hazard:
        if enable_audio:
            next_alert = dispatch_next_alert(st.session_state)
            if next_alert:
                speak_realtime_browser(
                    next_alert["message"], next_alert["language"]
                )
                st.session_state.last_browser_speech_at = time.time()
        return None

    hazard_name = display_detection_label(str(close_hazard).upper())
    alert_text = get_voice_alert_text(
        road_type,
        display_safe_speed if include_gps_telemetry and gps_active else None,
        voice_lang,
        close_hazard=hazard_name,
        current_speed=(
            display_speed if include_gps_telemetry and gps_active else None
        ),
        risk_score=(
            display_risk if include_gps_telemetry and gps_active else None
        ),
        stopping_distance=(
            display_stopping_dist
            if include_gps_telemetry and gps_active else None
        ),
        curve_distance=(
            gps_data.get("curve_distance")
            if include_gps_telemetry and gps_active else None
        ),
        curve_radius=(
            display_radius if include_gps_telemetry and gps_active else None
        ),
    )
    hazard_key = str(close_hazard).casefold()
    priority = (
        88 if hazard_key in {"person", "pedestrian", "bicycle", "motorcycle"}
        else 76
    )
    if include_gps_telemetry and gps_active:
        if display_is_overspeeding:
            priority += 8
        if display_risk >= 70:
            priority += 8
        curve_distance = gps_data.get("curve_distance")
        if curve_distance is not None and curve_distance <= display_stopping_dist:
            priority = max(priority, 100)

    if enable_audio:
        alert_event = {
            "key": f"vision:{source_id}:{hazard_key}",
            "priority": priority,
            "cooldown": 5,
        }
        if video_timestamp_ms is not None:
            alert_event["timestamp_ms"] = int(video_timestamp_ms)
        enqueue_alert(
            st.session_state,
            alert_event,
            alert_text,
            voice_lang,
        )
        next_alert = dispatch_next_alert(st.session_state)
        if next_alert:
            speak_realtime_browser(
                next_alert["message"],
                next_alert["language"]
            )
            st.session_state.last_browser_speech_at = time.time()
            if next_alert["key"] == alert_event["key"]:
                st.session_state.last_voice_alerts[hazard_name] = time.time()

    return alert_text

# =========================================================
# Language Selection
# =========================================================

st.sidebar.markdown("---")

voice_lang = st.sidebar.selectbox(
    "🗣️ Regional Voice Alert / क्षेत्रीय आवाज़ अलर्ट",
    [
        "Hindi (हिंदी)",
        "English",
        "Marathi (मराठी)",
        "Tamil (தமிழ்)",
        "Telugu (తెలుగు)"
    ]
)


def ui_text(english_text, hindi_text):
    if voice_lang == "Hindi (हिंदी)":
        return hindi_text
    return english_text


def display_option(value, hindi_options):
    if voice_lang == "Hindi (हिंदी)":
        return hindi_options.get(value, value)
    return value


def display_detection_label(label):
    if voice_lang != "Hindi (हिंदी)":
        return label

    hindi_labels = {
        "PERSON": "व्यक्ति",
        "BICYCLE": "साइकिल",
        "CAR": "कार",
        "MOTORCYCLE": "मोटरसाइकिल",
        "BUS": "बस",
        "TRAIN": "ट्रेन",
        "TRUCK": "ट्रक",
        "BOAT": "नाव",
        "TRAFFIC LIGHT": "ट्रैफ़िक लाइट",
        "FIRE HYDRANT": "फायर हाइड्रेंट",
        "STOP SIGN": "स्टॉप साइन",
        "PARKING METER": "पार्किंग मीटर",
        "BENCH": "बेंच",
        "BIRD": "पक्षी",
        "CAT": "बिल्ली",
        "DOG": "कुत्ता",
        "HORSE": "घोड़ा",
        "SHEEP": "भेड़",
        "COW": "गाय",
        "ELEPHANT": "हाथी",
        "BEAR": "भालू",
        "ZEBRA": "ज़ेब्रा",
        "GIRAFFE": "जिराफ़",
        "BACKPACK": "बैग",
        "UMBRELLA": "छाता",
        "HANDBAG": "हैंडबैग",
        "SUITCASE": "सूटकेस",
        "FRISBEE": "फ्रिस्बी",
        "SKIS": "स्की",
        "SNOWBOARD": "स्नोबोर्ड",
        "SPORTS BALL": "खेल की गेंद",
        "KITE": "पतंग",
        "BASEBALL BAT": "बेसबॉल बैट",
        "BASEBALL GLOVE": "बेसबॉल दस्ताना",
        "SKATEBOARD": "स्केटबोर्ड",
        "SURFBOARD": "सर्फ़बोर्ड",
        "TENNIS RACKET": "टेनिस रैकेट",
        "BOTTLE": "बोतल",
        "WINE GLASS": "गिलास",
        "CUP": "कप",
        "FORK": "काँटा",
        "KNIFE": "चाकू",
        "SPOON": "चम्मच",
        "BOWL": "कटोरा",
        "BANANA": "केला",
        "APPLE": "सेब",
        "SANDWICH": "सैंडविच",
        "ORANGE": "संतरा",
        "BROCCOLI": "ब्रोकली",
        "CARROT": "गाजर",
        "HOT DOG": "हॉट डॉग",
        "PIZZA": "पिज़्ज़ा",
        "DONUT": "डोनट",
        "CAKE": "केक",
        "CHAIR": "कुर्सी",
        "COUCH": "सोफ़ा",
        "POTTED PLANT": "गमले का पौधा",
        "BED": "बिस्तर",
        "DINING TABLE": "खाने की मेज़",
        "TOILET": "शौचालय",
        "TV": "टीवी",
        "LAPTOP": "लैपटॉप",
        "MOUSE": "माउस",
        "REMOTE": "रिमोट",
        "KEYBOARD": "कीबोर्ड",
        "CELL PHONE": "मोबाइल फ़ोन",
        "MICROWAVE": "माइक्रोवेव",
        "OVEN": "ओवन",
        "TOASTER": "टोस्टर",
        "SINK": "सिंक",
        "REFRIGERATOR": "फ़्रिज",
        "BOOK": "किताब",
        "CLOCK": "घड़ी",
        "VASE": "फूलदान",
        "SCISSORS": "कैंची",
        "TEDDY BEAR": "टेडी बियर",
        "HAIR DRIER": "हेयर ड्रायर",
        "TOOTHBRUSH": "टूथब्रश",
    }
    return hindi_labels.get(str(label).upper(), label)


# =========================================================
# 8. HEADER
# =========================================================

st.markdown(
    _h(
        f"""
        <div class="rs-hero">
            <div class="rs-hero-left">
                <div class="rs-hero-logo">{logo_svg("hero", 76)}</div>
                <div class="rs-hero-text">
                    <div class="rs-title">RoadSense-AI</div>
            <div class="rs-tagline">{ui_text("AI-powered rural road safety and hazard intelligence", "AI से ग्रामीण सड़कों की सुरक्षा और खतरों की जानकारी")}</div>
                    <div class="rs-chips">
                        <span>{ui_text("Computer Vision", "कैमरे से सड़क की पहचान")}</span>
                        <span>{ui_text("Physics Engine", "गति और सुरक्षा गणना")}</span>
                        <span>{ui_text("Intelligent Alerts", "स्मार्ट अलर्ट")}</span>
                    </div>
                </div>
            </div>
            <div class="rs-status"><span class="rs-dot"></span>{ui_text("PROTOTYPE ONLINE", "प्रोटोटाइप चालू है")}</div>
        </div>
        """
    ),
    unsafe_allow_html=True
)



# =========================================================
# 9. SIDEBAR CONTROLS
# =========================================================

# Dashboard Settings
st.sidebar.markdown(
    f"### {ui_text('🎛️ Telemetry & Road Simulator', '🎛️ वाहन और सड़क सिम्युलेटर')}"
)

enable_audio = st.sidebar.checkbox(
    ui_text(
        "🔊 Enable Live Voice Synthesis",
        "🔊 लाइव आवाज़ अलर्ट चालू करें"
    ),
    value=True
)
if not enable_audio:
    clear_pending_alerts(st.session_state, "")

st.sidebar.markdown("---")

# Vehicle Parameters
st.sidebar.markdown(
    f"### {ui_text('🚗 Vehicle Parameters', '🚗 वाहन की जानकारी')}"
)

current_speed = st.sidebar.slider(
    ui_text("Current Speed (km/h)", "मौजूदा गति (km/h)"),
    20, 120, 80, 5
)

base_speed = st.sidebar.selectbox(
    ui_text(
        "Highway Base Limit (km/h)",
        "हाईवे की गति सीमा (km/h)"
    ),
    [80, 100, 60],
    index=0
)

st.sidebar.markdown("---")

# Road Conditions
st.sidebar.markdown(
    f"### {ui_text('🛤️ Road Conditions', '🛤️ सड़क की स्थिति')}"
)

road_type = st.sidebar.selectbox(
    ui_text("Upcoming Road Geometry", "आगे सड़क का मोड़"),
    [
        "Straight Highway",
        "Moderate Curve",
        "Sharp Blind Turn"
    ],
    index=2,
    format_func=lambda value: display_option(value, {
        "Straight Highway": "सीधा हाईवे",
        "Moderate Curve": "हल्का मोड़",
        "Sharp Blind Turn": "तेज़ और अंधा मोड़"
    })
)

radius_source = st.sidebar.selectbox(
    ui_text(
        "📍 Curve Radius Data Source",
        "📍 मोड़ की जानकारी का स्रोत"
    ),
    [
        "Simulator Demo",
        "NH52 OSM Median"
    ],
    format_func=lambda value: display_option(value, {
        "Simulator Demo": "सिम्युलेटर डेटा",
        "NH52 OSM Median": "NH52 सड़क डेटा"
    })
)

weather = st.sidebar.selectbox(
    ui_text("Weather & Friction", "मौसम और सड़क की पकड़"),
    [
        "Clear Day",
        "Night / Dense Fog / Rain"
    ],
    index=0,
    format_func=lambda value: display_option(value, {
        "Clear Day": "साफ मौसम",
        "Night / Dense Fog / Rain": "रात / घना कोहरा / बारिश"
    })
)

zone = st.sidebar.selectbox(
    ui_text("Roadside Zone", "सड़क के आसपास का क्षेत्र"),
    [
        "Open Highway",
        "Village / School Cluster"
    ],
    index=0,
    format_func=lambda value: display_option(value, {
        "Open Highway": "खुला हाईवे",
        "Village / School Cluster": "गाँव / स्कूल क्षेत्र"
    })
)

st.sidebar.markdown("---")

st.sidebar.caption(
    ui_text(
        "RoadSense-AI Prototype | Research & Demonstration Use",
        "RoadSense-AI प्रोटोटाइप | शोध और प्रदर्शन के लिए"
    )
)




# =========================================================
# 10. PHYSICS + OSM INTEGRATION
# =========================================================

def get_nh52_median_radius():

    if not CSV_FILE.exists():
        return None

    try:
        df = pd.read_csv(CSV_FILE)

        if "radius_m" not in df.columns:
            return None

        values = pd.to_numeric(
            df["radius_m"],
            errors="coerce"
        ).dropna()

        values = values[
            values.apply(math.isfinite)
            & (values > 0)
        ]

        if values.empty:
            return None

        return round(float(values.median()), 1)

    except Exception as error:
        print("OSM radius loading error:", error)
        return None


osm_median_radius = get_nh52_median_radius()


if radius_source == "NH52 OSM Median":

    if osm_median_radius is not None:

        turn_radius = osm_median_radius
        radius_source_label = ui_text(
            "NH52 Study-Area Median",
            "NH52 क्षेत्र का औसत मोड़"
        )

    else:

        turn_radius = calculate_turn_radius(road_type)
        radius_source_label = ui_text(
            "Simulator Fallback",
            "सिम्युलेटर वैकल्पिक डेटा"
        )

        st.warning(
            ui_text(
                "NH52 curvature CSV unavailable. "
                "Using simulator radius instead.",
                "NH52 की मोड़ वाली CSV फ़ाइल उपलब्ध नहीं है। "
                "इसके बजाय सिम्युलेटर का डेटा इस्तेमाल हो रहा है।"
            )
        )

else:

    turn_radius = calculate_turn_radius(road_type)
    radius_source_label = ui_text(
        "Simulator Demo",
        "सिम्युलेटर डेटा"
    )


safe_speed, stopping_dist, risk_score = (
    calculate_safe_speed_and_physics(
        base_speed,
        turn_radius,
        weather,
        zone,
        current_speed
    )
)

is_overspeeding = current_speed > safe_speed
gps_mode = st.sidebar.toggle(
    ui_text("📡 GPS MODE (live)", "📡 GPS मोड (लाइव)")
)

if gps_mode:
    from live_drive import live_panel
    live_panel(
        base_speed,
        weather,
        zone,
        voice_lang,
        enable_audio,
        speech_callback=speak_realtime_browser
    )
else:
    st.session_state["gps_telemetry"] = None
    # =========================================================
# GPS DATA -> MAIN DASHBOARD CONNECTION
# =========================================================

gps_data = st.session_state.get("gps_telemetry")

gps_active = (
    gps_mode
    and isinstance(gps_data, dict)
    and time.time() - gps_data.get("timestamp", 0) <= 10
)

if gps_active:
    display_speed = gps_data["speed"]
    display_safe_speed = gps_data["safe_speed"]
    display_stopping_dist = gps_data["stopping_distance"]
    display_risk = gps_data["risk"]
    display_radius = gps_data["curve_radius"]

    display_speed_source = "Live GPS"
    display_radius_source = "Live GPS + OSM"

else:
    display_speed = current_speed
    display_safe_speed = safe_speed
    display_stopping_dist = stopping_dist
    display_risk = risk_score
    display_radius = turn_radius

    display_speed_source = "Simulator Input"
    display_radius_source = radius_source_label

display_is_overspeeding = display_speed > display_safe_speed



# =========================================================
# 11. TELEMETRY DASHBOARD
# =========================================================

st.markdown(
    f'<div class="section-heading">{ui_text("📊 Vehicle & Road Telemetry", "📊 वाहन और सड़क की जानकारी")}</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="section-description">{ui_text("Current simulator readings and calculated road conditions", "सिम्युलेटर की मौजूदा रीडिंग और सड़क की स्थिति")}</div>',
    unsafe_allow_html=True
)

# ---------------- SPEEDOMETER CALCULATION ----------------

try:
    speed_value = float(display_speed)
    if not math.isfinite(speed_value):
        speed_value = 0.0
except (TypeError, ValueError):
    speed_value = 0.0

GAUGE_MAX = 160

gauge_percent = max(0, min(1, speed_value / GAUGE_MAX))

gauge_color = "#ff4545" if display_is_overspeeding else "#00e5ff"

# ---------------- CURVE RADIUS ----------------

try:
    radius_value = float(display_radius)
    radius_valid = math.isfinite(radius_value)
except (TypeError, ValueError):
    radius_valid = False
    radius_value = 0.0

radius_display = round(radius_value, 1) if radius_valid else "—"

radius_label = (
    "Sharp Curve" if radius_valid and radius_value < 50
    else display_radius_source if radius_valid
    else ui_text("No curve detected", "कोई मोड़ नहीं मिला")
)

# ---------------- TELEMETRY CARDS ----------------

c1, c2, c3, c4, c5 = st.columns(5)


with c1:
    st.markdown(
        _h(f"""
        <div class="hud-card speedometer-card" tabindex="0">
            <div class="hud-label">{ui_text("Vehicle Speed", "वाहन की गति")}</div>
            <div class="speedometer-gauge" style="background: conic-gradient(from -90deg, {gauge_color} 0deg {gauge_percent * 360}deg, rgba(150,170,190,0.18) {gauge_percent * 360}deg 360deg);">
                <div class="speedometer-center">
                    <div class="speedometer-value">{speed_value:.1f}</div>
                    <div class="speedometer-unit">km/h</div>
                </div>
            </div>
            <div class="hud-sub">{display_speed_source}</div>
        </div>
        """),
        unsafe_allow_html=True
    )


with c2:
    st.markdown(
        hud_card(
            ui_text("Safe Speed", "सुरक्षित गति"),
            display_safe_speed,
            "km/h",
            ui_text("Calculated Limit", "गणना की गई सीमा"),
            tone="neon"
        ),
        unsafe_allow_html=True
    )

with c3:
    st.markdown(
        hud_card(
            ui_text("Stopping Distance", "रुकने की अनुमानित दूरी"),
            display_stopping_dist,
            "m",
            ui_text("Estimated SSD", "अनुमानित रुकने की दूरी")
        ),
        unsafe_allow_html=True
    )

with c4:
    st.markdown(
        hud_card(
            ui_text("Curve Radius", "मोड़ की त्रिज्या"),
            radius_display,
            "m",
            radius_label
        ),
        unsafe_allow_html=True
    )

with c5:
    rk_tone = (
        "danger" if display_risk > 50
        else "warn" if display_risk > 20
        else "good"
    )

    risk_label = (
        ui_text("HIGH", "ज़्यादा")
        if display_risk > 50
        else ui_text("MODERATE", "मध्यम")
        if display_risk > 20
        else ui_text("LOW", "कम")
    )

    risk_bar = max(0, min(100, float(display_risk)))

    st.markdown(
        hud_card(
            ui_text("Risk Index", "जोखिम स्तर"),
            f"{display_risk}%",
            risk_label,
            ui_text("Risk Index", "जोखिम स्तर"),
            tone=rk_tone,
            bar=risk_bar
        ),
        unsafe_allow_html=True
    )

# =========================================================
# NH52 REAL ROAD CURVATURE DATA
# =========================================================

st.markdown("---")

st.markdown(
    f'<div class="section-heading">{ui_text("🛣️ NH52 Road Geometry Analysis", "🛣️ NH52 सड़क के मोड़ों का विश्लेषण")}</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="section-description">{ui_text("Actual curvature calculations extracted from OpenStreetMap", "OpenStreetMap से मिले सड़क के मोड़ों की गणना")}</div>',
    unsafe_allow_html=True
)

if CSV_FILE.exists():

    try:
        curvature_df = pd.read_csv(CSV_FILE)

        if not curvature_df.empty:

            radius_values = pd.to_numeric(
                curvature_df["radius_m"],
                errors="coerce"
            )

            radius_values = radius_values[
                radius_values.notna()
                & (radius_values != float("inf"))
                & (radius_values != float("-inf"))
            ]

            if not radius_values.empty:

                smallest_radius = radius_values.min()
                median_radius = radius_values.median()

                g1, g2, g3 = st.columns(3)

                with g1:
                    st.metric(
                        ui_text("Smallest Extracted Radius", "सबसे छोटा दर्ज मोड़"),
                        f"{smallest_radius:.2f} m"
                    )

                with g2:
                    st.metric(
                        ui_text("Median Radius", "औसत मोड़"),
                        f"{median_radius:.2f} m"
                    )

                with g3:
                    st.metric(
                        ui_text("Valid Curvature Points", "सही मोड़ डेटा की संख्या"),
                        len(radius_values)
                    )

                with st.expander(ui_text("View Curvature Records", "मोड़ का पूरा डेटा देखें")):

                    st.dataframe(
                        curvature_df,
                        use_container_width=True,
                        hide_index=True
                    )

                show(
                    st,
                    "ok",
                    ui_text("NH52 curvature data loaded from local CSV.", "NH52 के मोड़ का डेटा CSV फ़ाइल से लोड हुआ।"),
                    "✅"
                )

            else:
                show(
                    st,
                    "warn",
                    ui_text("No finite curvature values available.", "मोड़ का सही डेटा उपलब्ध नहीं है।"),
                    "⚠️"
                )

        else:
            show(
                st,
                "warn",
                ui_text("Curvature CSV is empty. Run osm_engine.py first.", "Curvature CSV खाली है। पहले osm_engine.py चलाएँ।"),
                "⚠️"
            )

    except Exception as error:

        show(
            st,
            "danger",
            ui_text(f"Curvature data error: {esc(error)}", f"मोड़ के डेटा में त्रुटि: {esc(error)}"),
            "❌"
        )

else:

    show(
        st,
        "warn",
        ui_text("NH52 curvature CSV not found. Run osm_engine.py first.", "NH52 की curvature CSV नहीं मिली। पहले osm_engine.py चलाएँ।"),
        "⚠️"
    )


st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# 12. OVERSPEEDING ALERT
# =========================================================

if display_is_overspeeding:

    alert_text = get_voice_alert_text(
       road_type,
       display_safe_speed,
       voice_lang
    )

    st.markdown(
        box(
            "danger",
            f"<b>{ui_text('OVERSPEEDING ALERT', 'तेज़ गति का अलर्ट')} ({esc(voice_lang)}):</b> {esc(alert_text)}",
            "🚨"
        ),
        unsafe_allow_html=True
    )

    if enable_audio and not gps_mode:
        road_event = generate_road_risk_event(
            safe_speed=display_safe_speed,
            current_speed=display_speed,
            risk_score=display_risk,
            stopping_distance=display_stopping_dist,
            curve_distance=None,
            gps_valid=True,
        )
        enqueue_alert(
            st.session_state,
            road_event,
            alert_text,
            voice_lang,
        )
        next_alert = dispatch_next_alert(st.session_state)
        if next_alert:
            speak_realtime_browser(
                next_alert["message"],
                next_alert["language"]
            )
            st.session_state.last_browser_speech_at = time.time()

else:
    st.markdown(
        box(
            "ok",
            ui_text(f"Vehicle speed is within the calculated limit of {safe_speed} km/h.", f"वाहन की गति सुरक्षित सीमा {safe_speed} km/h के अंदर है।"),
            "✅"
        ),
        unsafe_allow_html=True
    )


@st.fragment(run_every=1)
def alert_queue_pump():
    """Drain queued voice alerts even after uploaded-video inference ends."""
    if not enable_audio:
        return
    next_alert = dispatch_next_alert(st.session_state)
    if next_alert:
        speak_realtime_browser(
            next_alert["message"],
            next_alert["language"]
        )
        st.session_state.last_browser_speech_at = time.time()


alert_queue_pump()

# =========================================================
# 13. MAIN WORKSPACE
# =========================================================

st.markdown("---")

left_col, right_col = st.columns(
    [1.35, 1],
    gap="large"
)



# =========================================================
# 14. AI VISION PANEL
# =========================================================

with left_col:

    st.markdown(
        f'<div class="section-heading rs-ws-anchor">{ui_text("📷 AI Vision Monitoring", "📷 AI कैमरा निगरानी")}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="section-description">{ui_text("YOLOv8-Nano based road object and hazard detection", "YOLOv8-Nano से सड़क की चीज़ों और खतरों की पहचान")}</div>',
        unsafe_allow_html=True
    )

    input_mode = st.radio(
        ui_text("Select Camera Source", "कैमरा स्रोत चुनें"),
        [
            ui_text("📁 Upload Highway Dashcam Video", "📁 हाईवे डैशकैम वीडियो अपलोड करें"),
            ui_text("🎥 Live Laptop Webcam", "🎥 लैपटॉप वेबकैम चालू करें")
        ],
        horizontal=True
    )

    video_box = st.empty()
    log_box = st.empty()

    # Only pass synchronized, live values to camera inference. A simulator or
    # unrelated current GPS fix must not be represented as recorded-video data.
    vision_speed = display_speed if gps_active else None
    vision_safe_speed = display_safe_speed if gps_active else None
    vision_stopping_dist = display_stopping_dist if gps_active else 0
    vision_overspeeding = display_is_overspeeding if gps_active else False
    vision_risk = display_risk if gps_active else None
    vision_curve_radius = display_radius if gps_active else None
    vision_curve_distance = (
        gps_data.get("curve_distance") if gps_active else None
    )

    # -----------------------------------------------------
    # UPLOADED VIDEO MODE
    # -----------------------------------------------------

    if input_mode == ui_text(
        "📁 Upload Highway Dashcam Video",
        "📁 हाईवे डैशकैम वीडियो अपलोड करें"
    ):

        uploaded_video = st.file_uploader(
            ui_text(
                "Upload Rural Road / Highway Video",
                "ग्रामीण सड़क या हाईवे का वीडियो अपलोड करें"
            ),
            type=["mp4", "avi", "mov", "mkv"],
            help=ui_text(
                "Supported formats: MP4, AVI, MOV and MKV",
                "ये फ़ॉर्मैट चलेंगे: MP4, AVI, MOV और MKV"
            ),
            key="roadsense_video_upload"
        )

        run_ai = st.checkbox(
            ui_text("▶️ Start AI Detection", "▶️ AI पहचान शुरू करें"),
            value=False
        )

        already_processed = False
        video_id = None
        if uploaded_video:
            if uploaded_video.size > MAX_VIDEO_SIZE_BYTES:
                show(
                    st, "danger",
                    ui_text(
                        "Video exceeds the 200 MB upload limit.",
                        "वीडियो 200 MB की अपलोड सीमा से बड़ा है।"
                    ),
                    "❌"
                )
            else:
                try:
                    video_id = uploaded_file_digest(uploaded_video)
                except VideoProcessingError as error:
                    show(st, "danger", esc(error), "❌")

        previous_video_id = st.session_state.get("processed_video_id")
        previous_output = st.session_state.get("processed_video_path")
        if video_id and previous_video_id and video_id != previous_video_id:
            remove_temp_file(previous_output)
            st.session_state.processed_video_id = None
            st.session_state.processed_video_path = None
            previous_video_id = None

        if uploaded_video and video_id:
            already_processed = (
                st.session_state.get("processed_video_id") == video_id
                and bool(st.session_state.get("processed_video_path"))
                and os.path.isfile(st.session_state.processed_video_path)
            )

        if uploaded_video and not run_ai:
            # Keep the existing uploader and panel. This preview makes a
            # completed transfer visible before the user starts YOLO.
            if st.session_state.get("processed_video_id") == video_id:
                st.session_state.processed_video_id = None
            upload_media_type = str(uploaded_video.type or "").lower()
            if not upload_media_type.startswith("video/"):
                upload_media_type = {
                    ".mp4": "video/mp4",
                    ".avi": "video/x-msvideo",
                    ".mov": "video/quicktime",
                    ".mkv": "video/x-matroska",
                }.get(Path(uploaded_video.name).suffix.lower(), "video/mp4")
            video_box.video(
                uploaded_video,
                format=upload_media_type,
                width="stretch",
            )
            st.caption(
                ui_text(
                    f"Upload received · {uploaded_video.size / (1024 * 1024):.1f} MB. Enable AI Detection to analyze it.",
                    f"वीडियो मिल गया · {uploaded_video.size / (1024 * 1024):.1f} MB। जाँच के लिए AI पहचान चालू करें।"
                )
            )
        elif not uploaded_video:
            remove_temp_file(st.session_state.get("processed_video_path"))
            st.session_state.processed_video_path = None
            st.session_state.processed_video_id = None
            show(
                st, "info",
                ui_text(
                    "Upload a road video and enable AI Detection to begin analysis.",
                    "जाँच शुरू करने के लिए सड़क का वीडियो अपलोड करें और AI पहचान चालू करें।"
                ),
                "👆"
            )

        reprocess_requested = False
        if uploaded_video and run_ai and video_id:
            reprocess_requested = st.button(
                ui_text(
                    "🔄 Reprocess this video",
                    "🔄 इसी वीडियो को फिर से प्रोसेस करें"
                ),
                disabled=not already_processed,
                key=f"reprocess_video_{video_id[:12]}"
            )

        if uploaded_video and run_ai and video_id and (
            not already_processed or reprocess_requested
        ):
            if reprocess_requested:
                st.session_state.video_events = []
                clear_pending_alerts(st.session_state, "vision:")
                sent = st.session_state.setdefault("alert_last_sent", {})
                st.session_state["alert_last_sent"] = {
                    key: value for key, value in sent.items()
                    if not key.startswith("vision:")
                }
                priorities = st.session_state.setdefault(
                    "alert_last_priority", {}
                )
                st.session_state["alert_last_priority"] = {
                    key: value for key, value in priorities.items()
                    if not key.startswith("vision:")
                }

            staged_path = None
            output_path = None
            progress = st.progress(0)
            status_text = st.empty()
            frame_text = st.empty()

            try:
                if uploaded_video.size > MAX_VIDEO_SIZE_BYTES:
                    raise VideoProcessingError(
                        "Video exceeds the 200 MB upload limit."
                    )

                show(
                    status_text, "info",
                    ui_text("Preparing the uploaded video...", "अपलोड किए गए वीडियो की तैयारी हो रही है..."),
                    "⏳"
                )
                staged = stage_uploaded_video(uploaded_video)
                staged_path = staged.path
                if staged.digest != video_id:
                    raise VideoProcessingError(
                        "The uploaded file changed while it was being prepared. Upload it again."
                    )
                validate_video_file(staged_path)

                previous_output = st.session_state.get("processed_video_path")
                if previous_output:
                    remove_temp_file(previous_output)
                st.session_state.processed_video_path = None

                with tempfile.NamedTemporaryFile(
                    suffix=OUTPUT_VIDEO_EXTENSION,
                    prefix="roadsense_annotated_",
                    delete=False,
                ) as output_file:
                    output_path = output_file.name

                show(
                    status_text, "info",
                    ui_text("Loading AI model...", "AI मॉडल लोड हो रहा है..."),
                    "⏳"
                )
                model = load_ai()
                show(
                    status_text, "info",
                    ui_text("AI detection started...", "AI पहचान शुरू हो गई है..."),
                    "🧠"
                )

                def uploaded_frame_processor(frame, cached_model):
                    # A prerecorded clip has no synchronized GPS/vehicle
                    # timeline. Do not stamp simulator or unrelated live GPS
                    # physics onto its frames or speech alerts.
                    return process_video_frame(
                        frame,
                        cached_model,
                        None,
                        None,
                        0,
                        False,
                        risk_score=None,
                        curve_radius=None,
                        curve_distance=None,
                    )

                def record_video_event(event):
                    timestamp_ms = event["timestamp_ms"]
                    minutes, remainder = divmod(timestamp_ms, 60_000)
                    seconds = remainder / 1000.0
                    time_label = f"{minutes:02d}:{seconds:05.2f}"
                    label = display_detection_label(event["label"])
                    alert_text = speak_yolo_hazard(
                        event["label"],
                        video_timestamp_ms=timestamp_ms,
                        source_id=video_id[:16],
                        include_gps_telemetry=False,
                    )
                    st.session_state.video_events.append({
                        "label": event["label"],
                        "dist": event["dist"],
                        "distance_type": event.get("distance_type", "estimated"),
                        "timestamp_ms": timestamp_ms,
                        "source": "uploaded_video",
                    })
                    if len(st.session_state.video_events) > 200:
                        del st.session_state.video_events[:-200]
                    show(
                        log_box, "warn",
                        ui_text("AI detected:", "AI ने यह पहचाना:")
                        + f" {esc(label)} · {esc(time_label)} · {esc(alert_text)}",
                        "⚠️"
                    )

                def update_video_progress(
                    processed_rgb,
                    processed_count,
                    timestamp_ms,
                    close_hazard,
                    frame_events,
                    reported_frames,
                ):
                    # Drain pending speech even on frames without a new event.
                    if not frame_events:
                        speak_yolo_hazard(
                            None,
                            source_id=video_id[:16],
                            include_gps_telemetry=False,
                        )
                    refresh = (
                        processed_count % 4 == 0
                        or (
                            reported_frames is not None
                            and processed_count >= reported_frames
                        )
                    )
                    if not refresh:
                        return
                    video_box.image(
                        processed_rgb,
                        channels="RGB",
                        width="stretch"
                    )
                    if reported_frames:
                        progress.progress(
                            min(processed_count / reported_frames, 1.0)
                        )
                        frame_text.caption(
                            ui_text(
                                f"Processed {processed_count} / {reported_frames} frames · video time {timestamp_ms / 1000:.2f} s",
                                f"{processed_count} / {reported_frames} फ़्रेम प्रोसेस हुए · वीडियो समय {timestamp_ms / 1000:.2f} सेकंड"
                            )
                        )
                    else:
                        frame_text.caption(
                            ui_text(
                                f"Processed frames: {processed_count} · video time {timestamp_ms / 1000:.2f} s",
                                f"प्रोसेस हुए फ़्रेम: {processed_count} · वीडियो समय {timestamp_ms / 1000:.2f} सेकंड"
                            )
                        )

                report = process_video_file(
                    staged_path,
                    output_path,
                    model,
                    uploaded_frame_processor,
                    on_frame=update_video_progress,
                    on_event=record_video_event,
                )
                progress.progress(1.0)
                st.session_state.processed_video_id = video_id
                st.session_state.processed_video_path = output_path
                fps_note = (
                    ui_text(" · FPS estimated from missing metadata", " · FPS की जानकारी न मिलने पर अनुमान लगाया गया")
                    if report.fps_was_estimated else ""
                )
                show(
                    status_text, "ok",
                    ui_text(
                        f"Video processing completed · {report.processed_frames} frames · server staging {staged.staging_seconds:.2f}s · YOLO inference {report.inference_seconds:.2f}s · total decode, inference and output {report.processing_seconds:.2f}s{fps_note}",
                        f"वीडियो प्रोसेसिंग पूरी हुई · {report.processed_frames} फ़्रेम · सर्वर तैयारी {staged.staging_seconds:.2f}s · YOLO जाँच {report.inference_seconds:.2f}s · डिकोड, जाँच और आउटपुट का कुल समय {report.processing_seconds:.2f}s{fps_note}"
                    ),
                    "✅"
                )
                show(
                    st, "info",
                    ui_text(
                        "This annotated recording contains YOLO object detection only. It has no synchronized GPS coordinates or road-physics timeline.",
                        "इस रिकॉर्डिंग में YOLO से वस्तुओं की पहचान दिखाई गई है। इसमें समकालिक GPS स्थान या सड़क-भौतिकी की समयरेखा नहीं है।"
                    ),
                    "ℹ️"
                )
                with open(output_path, "rb") as processed_video:
                    video_box.video(
                        processed_video,
                        format=OUTPUT_VIDEO_FORMAT,
                        width="stretch",
                    )

                # One normal rerun displays the persisted output and does not
                # repeat inference because the content hash is now recorded.
                st.rerun()

            except Exception as error:
                import logging
                logging.getLogger(__name__).exception(
                    "Uploaded-video processing failed"
                )
                if output_path:
                    remove_temp_file(output_path)
                st.session_state.processed_video_path = None
                st.session_state.processed_video_id = None
                show(
                    st, "danger",
                    ui_text(
                        f"Video processing error: {esc(error)}",
                        f"वीडियो प्रोसेसिंग में त्रुटि: {esc(error)}"
                    ),
                    "❌"
                )
            finally:
                remove_temp_file(staged_path)

        elif uploaded_video and run_ai and already_processed:
            processed_path = st.session_state.processed_video_path
            with open(processed_path, "rb") as processed_video:
                video_box.video(
                    processed_video,
                    format=OUTPUT_VIDEO_FORMAT,
                    width="stretch",
                )
            show(
                st, "ok",
                ui_text(
                    "This video has already been processed. Use Reprocess this video to run YOLO again.",
                    "यह वीडियो प्रोसेस हो चुका है। YOLO को फिर चलाने के लिए इसी वीडियो को फिर से प्रोसेस करें।"
                ),
                "✅"
            )

    # -----------------------------------------------------
    # LIVE WEBCAM MODE
    # -----------------------------------------------------

    else:

        show(
            st, "info",
            ui_text(
                "Webcam mode captures a short analysis session from your laptop camera.",
                "वेबकैम मोड लैपटॉप कैमरे से थोड़ी देर का वीडियो लेकर जाँच करता है।"
            ),
            "🎥"
        )

        if st.button(
            ui_text(
                "🎥 Start Webcam Analysis",
                "🎥 वेबकैम से जाँच शुरू करें"
            )
        ):

            cap = cv2.VideoCapture(0)

            if not cap.isOpened():

                show(
                    st, "danger",
                    ui_text(
                        "Webcam access is unavailable.",
                        "वेबकैम का उपयोग नहीं हो पा रहा है।"
                    ),
                    "❌"
                )

            else:

                progress = st.progress(0)
                status_text = st.empty()

                try:

                    model = load_ai()

                    max_frames = 150
                    processed_count = 0

                    while processed_count < max_frames:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        processed_rgb, close_hazard, new_events = (
                            process_video_frame(
                                frame,
                                model,
                                vision_speed,
                                vision_safe_speed,
                                vision_stopping_dist,
                                vision_overspeeding,
                                risk_score=vision_risk,
                                curve_radius=vision_curve_radius,
                                curve_distance=vision_curve_distance
                            )
                        )

                        video_box.image(
                            processed_rgb,
                            channels="RGB",
                            width="stretch"
                        )

                        # Route each close-object event through the same
                        # coordinator. Dispatch also drains queued warnings.
                        if new_events:
                            for event in new_events:
                                st.session_state.video_events.append({
                                    "label": event["label"],
                                    "dist": event["dist"],
                                    "distance_type": event.get("distance_type", "estimated"),
                                    "source": "webcam",
                                })
                                if len(st.session_state.video_events) > 200:
                                    del st.session_state.video_events[:-200]
                                speak_yolo_hazard(
                                    event["label"],
                                    source_id="webcam",
                                    include_gps_telemetry=True,
                                )
                                show(
                                    log_box, "warn",
                                    ui_text("AI detected:", "AI ने यह पहचाना:")
                                    + " " + esc(display_detection_label(event["label"])),
                                    "⚠️"
                                )
                        else:
                            speak_yolo_hazard(
                                None,
                                source_id="webcam",
                                include_gps_telemetry=True,
                            )

                        processed_count += 1

                        progress.progress(
                            processed_count / max_frames
                        )

                        show(
                            status_text, "info",
                            ui_text(
                                f"Analyzing webcam frame {processed_count}/{max_frames}",
                                f"वेबकैम फ़्रेम की जाँच {processed_count}/{max_frames}"
                            ),
                            "🧠"
                        )

                    show(
                        status_text, "ok",
                        ui_text(
                            "Webcam analysis session completed.",
                            "वेबकैम से जाँच पूरी हुई।"
                        ),
                        "✅"
                    )

                except Exception as e:

                    show(
                        st, "danger",
                        ui_text(
                            f"Webcam error: {esc(e)}",
                            f"वेबकैम में त्रुटि: {esc(e)}"
                        ),
                        "❌"
                    )

                finally:
                    cap.release()



# =========================================================
# 15. HAZARD MAP
# =========================================================

with right_col:

    st.markdown(
        f'<div class="section-heading">{ui_text("🗺️ Road Hazard Map", "🗺️ सड़क के खतरों का मैप")}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="section-description">{ui_text("Verified NH52 geometry from local OSM data and current GPS when available", "स्थानीय OSM डेटा से NH52 सड़क और उपलब्ध होने पर मौजूदा GPS स्थान")}</div>',
        unsafe_allow_html=True
    )

    road_geojson = None
    road_points = []
    if GEOJSON_FILE.exists():
        try:
            with GEOJSON_FILE.open("r", encoding="utf-8") as geojson_file:
                candidate_geojson = json.load(geojson_file)

            def collect_lon_lat(value, output):
                if not isinstance(value, list):
                    return
                if (len(value) >= 2
                        and isinstance(value[0], (int, float))
                        and isinstance(value[1], (int, float))):
                    output.append((float(value[0]), float(value[1])))
                    return
                for child in value:
                    collect_lon_lat(child, output)

            nh52_features = [
                feature for feature in candidate_geojson.get("features", [])
                if "NH52" in str(
                    (feature.get("properties") or {}).get("ref", "")
                ).upper().replace(" ", "")
            ]
            for feature in nh52_features:
                geometry = feature.get("geometry") or {}
                collect_lon_lat(geometry.get("coordinates"), road_points)
            if nh52_features and road_points:
                road_geojson = {
                    "type": "FeatureCollection",
                    "features": nh52_features,
                }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            st.warning(
                ui_text(
                    f"Local OSM road geometry could not be loaded: {esc(error)}",
                    f"स्थानीय OSM सड़क डेटा लोड नहीं हुआ: {esc(error)}"
                )
            )

    gps_position = st.session_state.get("gps_position")
    gps_position_fresh = (
        gps_mode
        and isinstance(gps_position, dict)
        and 0 <= time.time() - gps_position.get("timestamp", 0) <= 10
    )
    verified_fix = None
    weak_gps_accuracy = None
    if gps_position_fresh:
        try:
            gps_lat = float(gps_position["lat"])
            gps_lon = float(gps_position["lon"])
            gps_accuracy = float(gps_position["accuracy"])
            if (math.isfinite(gps_lat) and math.isfinite(gps_lon)
                    and math.isfinite(gps_accuracy)
                    and -90 <= gps_lat <= 90
                    and -180 <= gps_lon <= 180):
                if gps_accuracy <= 30 and gps_position.get("verified"):
                    verified_fix = (gps_lat, gps_lon)
                elif gps_accuracy > 30:
                    weak_gps_accuracy = gps_accuracy
        except (KeyError, TypeError, ValueError, OverflowError):
            verified_fix = None

    road_geometry_outside_current_area = False
    if verified_fix and road_geojson and road_points:
        current_lat, current_lon = verified_fix
        nearest_osm_distance_m = min(
            math.hypot(
                (point[1] - current_lat) * 111_000,
                (point[0] - current_lon) * 111_000
                * math.cos(math.radians(current_lat))
            )
            for point in road_points
        )
        if nearest_osm_distance_m > 25_000:
            # Do not make a distant reference road look like the road under
            # the current vehicle. Keep the GPS marker; leave the OSM overlay
            # off until geometry is actually near this fix.
            road_geojson = None
            road_points = []
            road_geometry_outside_current_area = True

    if verified_fix:
        gps_fix_label = ui_text("Available", "उपलब्ध")
    elif weak_gps_accuracy is not None:
        gps_fix_label = ui_text(
            f"Weak · {weak_gps_accuracy:.0f} m",
            f"कमज़ोर · {weak_gps_accuracy:.0f} m"
        )
    else:
        gps_fix_label = ui_text("Unavailable", "उपलब्ध नहीं")

    st.metric(
        ui_text("Verified GPS Fix", "पुष्टि किया गया GPS स्थान"),
        gps_fix_label
    )

    map_points = road_points[:]
    if verified_fix:
        map_points.append((verified_fix[1], verified_fix[0]))

    if map_points:
        if verified_fix:
            map_center = [verified_fix[0], verified_fix[1]]
        else:
            map_center = [
                sum(point[1] for point in road_points) / len(road_points),
                sum(point[0] for point in road_points) / len(road_points),
            ]

        m = folium.Map(
            location=map_center,
            zoom_start=14 if verified_fix else 12,
            tiles=map_style
        )
    else:
        m = None

    # Folium is rendered in its own iframe, so page CSS cannot reach the
    # tiles. This style block is injected into the map document itself.
    map_css = """
    <style>
        .leaflet-tile-pane { filter: __MAP_FILTER__; }
        .leaflet-bar a, .leaflet-bar a:hover {
            background: __MAP_UI_BG__; color: __MAP_UI_TEXT__;
            border-color: __BORDER__;
        }
        .leaflet-popup-content-wrapper, .leaflet-popup-tip {
            background: __MAP_UI_BG__; color: __MAP_UI_TEXT__;
        }
        .leaflet-tooltip {
            background: __MAP_UI_BG__; color: __MAP_UI_TEXT__;
            border: 1px solid __BORDER_STRONG__;
        }
        .leaflet-control-attribution {
            background: __MAP_UI_BG__ !important; color: __MAP_UI_TEXT__ !important;
            opacity: 0.85;
        }
        .leaflet-control-attribution a { color: __NEON__ !important; }
    </style>
    """

    for key, value in T.items():
        map_css = map_css.replace(f"__{key}__", value)

    if m is not None:
        m.get_root().header.add_child(folium.Element(map_css))

        if road_geojson:
            road_layer = folium.GeoJson(
                road_geojson,
                name="OpenStreetMap NH52 geometry",
                style_function=lambda _feature: {
                    "color": T["NEON"],
                    "weight": 5,
                    "opacity": 0.9,
                },
                tooltip="NH52 · OpenStreetMap road geometry",
            ).add_to(m)
            if not verified_fix:
                m.fit_bounds(road_layer.get_bounds(), padding=(18, 18))

        if verified_fix:
            accuracy_radius = float(gps_position.get("accuracy", 0) or 0)
            if math.isfinite(accuracy_radius) and accuracy_radius > 0:
                folium.Circle(
                    [verified_fix[0], verified_fix[1]],
                    radius=accuracy_radius,
                    color=T["NEON"],
                    fill=False,
                    tooltip=ui_text(
                        f"GPS accuracy radius: {accuracy_radius:.0f} m",
                        f"GPS सटीकता दायरा: {accuracy_radius:.0f} m"
                    ),
                ).add_to(m)
            folium.Marker(
                [verified_fix[0], verified_fix[1]],
                tooltip=ui_text("Verified current GPS location", "पुष्टि किया गया मौजूदा GPS स्थान"),
                popup=ui_text("Current GPS fix", "मौजूदा GPS स्थान"),
                icon=folium.Icon(color="green", icon="info-sign"),
            ).add_to(m)

        components.html(m.get_root().render(), height=430, scrolling=False)
    else:
        st.info(
            ui_text(
                "No verified map geometry or current GPS fix is available, so no map is shown.",
                "पुष्टि किया गया सड़क डेटा या मौजूदा GPS स्थान उपलब्ध नहीं है, इसलिए मैप नहीं दिखाया गया।"
            )
        )

    if road_geojson and verified_fix:
        map_note = ui_text(
            "The line is bundled NH52 geometry from OSM. The marker and accuracy ring show a validated current GPS fix. Video detections are not assigned fabricated map locations.",
            "रेखा bundled OSM डेटा की NH52 ज्योमेट्री है। मार्कर और सटीकता घेरा पुष्टि किया गया मौजूदा GPS स्थान दिखाते हैं। वीडियो पहचान को बनावटी जगह नहीं दी जाती।"
        )
    elif road_geojson:
        map_note = ui_text(
            "The line is bundled NH52 geometry from OSM. No validated live GPS fix is currently available; video detections have no map coordinates.",
            "रेखा bundled OSM डेटा की NH52 ज्योमेट्री है। अभी पुष्टि किया गया GPS स्थान उपलब्ध नहीं है; वीडियो पहचान के GPS coordinates नहीं हैं।"
        )
    elif road_geometry_outside_current_area:
        map_note = ui_text(
            "Verified GPS is shown. The bundled NH52 reference geometry is over 25 km away, so it is not drawn as the current road.",
            "पुष्टि किया गया GPS स्थान दिखाया गया है। Bundled NH52 reference सड़क 25 km से ज़्यादा दूर है, इसलिए उसे मौजूदा सड़क के रूप में नहीं दिखाया।"
        )
    else:
        map_note = ui_text(
            "Only the validated GPS fix is shown. The bundled NH52 geometry is unavailable.",
            "केवल पुष्टि किया गया GPS स्थान दिखाया गया है। Bundled NH52 सड़क डेटा उपलब्ध नहीं है।"
        )
    st.caption(map_note)

# =========================================================
# 16. EVENT SUMMARY
# =========================================================

st.markdown("---")

st.markdown(
    f'<div class="section-heading">{ui_text("📋 Detection Event Summary", "📋 पहचानी गई घटनाओं का सार")}</div>',
    unsafe_allow_html=True
)

if st.session_state.video_events:

    st.caption(
        ui_text(f"Events recorded in this session: {len(st.session_state.video_events)}", f"इस सेशन में दर्ज घटनाएँ: {len(st.session_state.video_events)}")
    )

    for i, event in enumerate(
        reversed(st.session_state.video_events[-10:]),
        start=1
    ):
        event_time = ""
        if event.get("timestamp_ms") is not None:
            event_minutes, event_remainder = divmod(
                int(event["timestamp_ms"]), 60_000
            )
            event_time = (
                f"<span>{ui_text('Video', 'वीडियो')} "
                f"{event_minutes:02d}:{event_remainder / 1000.0:05.2f}</span>"
            )
        distance_label = (
            f"~{esc(event['dist'])} m"
            if event.get("distance_type") == "estimated"
            else f"{esc(event['dist'])} m"
        )

        st.markdown(
            _h(
                f"""
                <div class="rs-event">
                    <span>{i}.</span>
                    <b>{esc(display_detection_label(event['label']))}</b>
                    {event_time}
                    <span class="rs-dist">{distance_label}</span>
                </div>
                """
            ),
            unsafe_allow_html=True
        )

else:

    show(
        st, "info",
        ui_text("No AI detection events recorded in this session yet.", "इस सेशन में अभी तक AI से कोई घटना नहीं पहचानी गई है।"),
        "📭"
    )

# =========================================================
# 17. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    _h(
        f"""
        <div class="rs-footer">
            <div class="t1">RoadSense-AI</div>
            <div class="t2">{ui_text("Rural Road Safety & Intelligence Prototype", "ग्रामीण सड़क सुरक्षा और जानकारी का प्रोटोटाइप")}</div>
            <div class="t3">{ui_text("Research & Demonstration Use | Not a Certified Driving Safety System", "शोध और प्रदर्शन के लिए | यह प्रमाणित ड्राइविंग सुरक्षा सिस्टम नहीं है")}</div>
        </div>
        """
    ),
    unsafe_allow_html=True
)
