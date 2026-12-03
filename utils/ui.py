"""Styling and HTML helpers for the Streamlit front end."""
from __future__ import annotations

from collections import Counter

import streamlit as st

CSS = """
<style>
/* Streamlit ki upar wali bar ko transparent karein aur title ke liye jagah banayein */
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1200px; }

/* Title */
.app-title {
    font-size: 2.3rem; font-weight: 800; letter-spacing: .3px;
    line-height: 1.35; padding-bottom: .15rem; margin: 0;
    background: linear-gradient(90deg, #ff6a3d, #ffb347);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.app-subtitle {
    color: #9aa4b2; margin-top: .1rem; margin-bottom: 1.4rem;
    padding-bottom: 1.1rem; border-bottom: 1px solid #262d38;
}

/* Alert banners */
.alert {
    border-radius: 12px; padding: 16px 20px; margin: 10px 0 18px 0;
    font-weight: 600; font-size: 1.05rem; display: flex; gap: 12px; align-items: center;
}
.alert-fire {
    background: linear-gradient(90deg, #7f1010, #c62828); color: #fff;
    border: 1px solid #ff5252; box-shadow: 0 0 18px rgba(255, 82, 82, .45);
    animation: pulse 1.1s infinite;
}
.alert-smoke {
    background: linear-gradient(90deg, #4a4a4a, #6b6b6b); color: #fff;
    border: 1px solid #b0b0b0; box-shadow: 0 0 14px rgba(200, 200, 200, .25);
    animation: pulse 1.4s infinite;
}
.alert-ok {
    background: #0f2a1c; color: #7ee2a8; border: 1px solid #1f6b43;
}
@keyframes pulse { 0%{opacity:1} 50%{opacity:.78} 100%{opacity:1} }

/* Metric cards */
.metric-card {
    background: #161b22; border: 1px solid #262d38; border-radius: 12px;
    padding: 14px 18px; text-align: center; margin-bottom: .5rem;
    transition: border-color .2s, transform .2s;
}
.metric-card:hover { border-color: #ff6a3d; transform: translateY(-2px); }
.metric-card .value { font-size: 1.8rem; font-weight: 700; color: #f0f3f6; }
.metric-card .label { font-size: .8rem; color: #8b95a3; text-transform: uppercase; letter-spacing: 1px; }

/* Sidebar, uploader, images */
section[data-testid="stSidebar"] { border-right: 1px solid #262d38; }
[data-testid="stFileUploader"] section { border: 1px dashed #3a4350; border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 10px; border: 1px solid #262d38; }
h2, h3 { margin-top: .6rem; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def render_header() -> None:
    st.markdown('<p class="app-title">🔥 Fire &amp; Smoke Detection System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">Real-time detection powered by YOLOv8 · OpenCV · Streamlit</p>',
        unsafe_allow_html=True,
    )


def alert_html(counts: Counter) -> str:
    """Return the banner HTML for the current detections (fire takes priority)."""
    fire, smoke = counts.get("fire", 0), counts.get("smoke", 0)
    if fire:
        extra = f" and {smoke} smoke region(s)" if smoke else ""
        return (
            f'<div class="alert alert-fire">🚨 FIRE DETECTED — {fire} fire region(s){extra}. '
            "Take immediate action.</div>"
        )
    if smoke:
        return (
            f'<div class="alert alert-smoke">⚠️ SMOKE DETECTED — {smoke} smoke region(s). '
            "Possible fire hazard.</div>"
        )
    return '<div class="alert alert-ok">✅ No fire or smoke detected.</div>'


def safe_html_metric(label: str, value) -> str:
    return (
        f'<div class="metric-card"><div class="value">{value}</div>'
        f'<div class="label">{label}</div></div>'
    )
