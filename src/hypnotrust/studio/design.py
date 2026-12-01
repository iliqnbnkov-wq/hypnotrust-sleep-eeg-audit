"""Shared workspace and chart presentation."""

from __future__ import annotations

import streamlit as st

UI_FONT = "Segoe UI, system-ui, sans-serif"
PALETTE = ("#007a75", "#2f62aa", "#9d5a12", "#874e98", "#56644a", "#a83b48", "#427684", "#675692")
DARK_PALETTE = ("#4bd6c5", "#89b9ff", "#ffbe6f", "#e4a0f4", "#b3d680", "#ff9ca7", "#7ed7e3", "#bba4fc")

LIGHT = {"surface": "#fbfcfe", "ink": "#142b3c", "grid": "#dae4eb", "muted": "#496273",
         "raw": PALETTE[0], "filtered": PALETTE[1], "stage": "#4959a0", "palette": PALETTE}
DARK = {"surface": "#101d29", "ink": "#e9f2f8", "grid": "#324756", "muted": "#adc4d2",
        "raw": DARK_PALETTE[0], "filtered": DARK_PALETTE[1], "stage": "#b2b8ff", "palette": DARK_PALETTE}


def plot_tokens() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def workspace_style() -> None:
    css = """
<style>
:root { --ht-radius: .4rem; --ht-ink: STUDIO_INK; }
[data-testid="stAppViewContainer"] { font-family: Segoe UI, system-ui, sans-serif; }
[data-testid="stMainBlockContainer"] { max-width: 1720px; padding: 2.4rem clamp(1.05rem,2.25vw,2.8rem) 2.2rem; }
[data-testid="stMainBlockContainer"] h1 { font-size: clamp(1.75rem,2.2vw,2.35rem); line-height: 1.16; padding: .18rem 0 .28rem; letter-spacing: -.025em; }
[data-testid="stMainBlockContainer"] h2 { font-size: 1.36rem; padding: .35rem 0 .22rem; }
[data-testid="stMainBlockContainer"] h3 { font-size: 1.08rem; padding: .26rem 0; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .6rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .45rem; }
[data-testid="stSidebar"] .st-key-studio_nav [data-testid="stVerticalBlock"] { gap: .1rem; }
.st-key-studio_nav [data-testid="stButton"] button { justify-content: flex-start; text-align: left; min-height: 1.95rem; padding: .14rem .55rem; border-radius: var(--ht-radius); }
.st-key-studio_nav [data-testid="stButton"] button > div { width: 100%; }
.st-key-studio_nav [data-testid="stButton"] p { font-size: .91rem; line-height: 1.22; text-align: left; }
.st-key-studio_nav [data-testid="stCaptionContainer"] { padding: .2rem .55rem 0; font-weight: 650; }
.ht-brand { padding: .18rem 0 .5rem; border-bottom: 1px solid currentColor; line-height: 1.25; }
.ht-brand strong { font-size: 1.35rem; letter-spacing: -.04em; }
.ht-brand span { display: block; opacity: .8; font-size: .82rem; }
.st-key-studio_context [data-testid="stCaptionContainer"] { line-height: 1.2; margin-top: -.25rem; }
.st-key-overview_metrics [data-testid="stMetricValue"] { font-size: clamp(1.5rem,2.3vw,2.12rem); font-variant-numeric: tabular-nums; }
.st-key-overview_metrics [data-testid="stMetricLabel"] p { white-space: normal; font-size: .85rem; }
.st-key-lab_toolbar [data-testid="stVerticalBlock"] { gap: .45rem; }
.st-key-lab_toolbar [data-testid="stButton"] button { padding: .21rem .48rem; min-height: 2.1rem; }
[data-testid="stDataFrame"] { border-radius: var(--ht-radius); }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: var(--ht-ink); font-weight: 650; }
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
}
</style>
"""
    st.markdown(css.replace("STUDIO_INK", plot_tokens()["ink"]), unsafe_allow_html=True)
