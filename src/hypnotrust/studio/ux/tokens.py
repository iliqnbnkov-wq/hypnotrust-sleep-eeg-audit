"""Centralized biomedical workstation design tokens, CSS styling, and chart theming."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Literal

from functools import lru_cache
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ThemeMode = Literal["light", "dark"]

UI_FONT_STACK = "'IBM Plex Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"
MONO_FONT_STACK = "'JetBrains Mono', 'Cascadia Code', Consolas, ui-monospace, monospace"


@dataclass(frozen=True)
class WorkstationTokens:
    mode: ThemeMode
    bg_app: str
    bg_sidebar: str
    bg_surface: str
    bg_surface_alt: str
    bg_elevated: str
    border: str
    border_strong: str
    ink: str
    ink_secondary: str
    ink_muted: str
    accent: str
    accent_subtle: str
    accent_ink: str
    focus_ring: str
    selection_bg: str
    grid: str
    zero_line: str
    raw_trace: str
    filtered_trace: str
    stage_trace: str
    palette: tuple[str, ...]
    stage_colors: dict[str, str]
    event_colors: dict[str, str]
    status_styles: dict[str, tuple[str, str, str]]  # bg, fg, border
    radius_sm: str = "3px"
    radius_md: str = "4px"
    spacing_xs: str = "4px"
    spacing_sm: str = "8px"
    spacing_md: str = "12px"
    spacing_lg: str = "18px"


LIGHT_TOKENS = WorkstationTokens(
    mode="light",
    bg_app="#F3F6F9",
    bg_sidebar="#E9EFF5",
    bg_surface="#FFFFFF",
    bg_surface_alt="#F8FAFC",
    bg_elevated="#FFFFFF",
    border="#CBD6E2",
    border_strong="#9FB1C4",
    ink="#0F2233",
    ink_secondary="#2B4358",
    ink_muted="#51687D",
    accent="#075A59",
    accent_subtle="#E2F1F0",
    accent_ink="#FFFFFF",
    focus_ring="#0A7C7A",
    selection_bg="rgba(7, 90, 89, 0.14)",
    grid="#DCE5EE",
    zero_line="#B9C8D7",
    raw_trace="#075A59",
    filtered_trace="#1D56A8",
    stage_trace="#3D4E99",
    palette=(
        "#075A59", "#1D56A8", "#9D5A12", "#7B3E8F",
        "#4B6442", "#B23242", "#2C7388", "#5E4F96",
    ),
    stage_colors={
        "Wake": "#B25E14",
        "REM": "#7B3E8F",
        "N1": "#2C7388",
        "N2": "#1D56A8",
        "N3": "#075A59",
        "Unknown": "#6B7C8D",
    },
    event_colors={
        "signal_quality": "#B23242",
        "technical_artifact": "#A85610",
        "spectral_deviation": "#7B3E8F",
        "temporal_deviation": "#1D56A8",
        "stage_uncertainty": "#2C7388",
        "unusual_transition": "#8E4B68",
        "sleep_architecture": "#075A59",
        "respiratory_observation": "#3B6C4E",
        "quality": "#B23242",
        "deviations": "#A85610",
        "staging": "#2C7388",
    },
    status_styles={
        "ok": ("#E6F4EE", "#0F5B3D", "#A9DEC7"),
        "info": ("#E8F1FA", "#164A84", "#B3CEF0"),
        "warn": ("#FDF3E4", "#8A4B08", "#EED0A2"),
        "danger": ("#FBEAEA", "#921F2B", "#EAB5BB"),
        "neutral": ("#EDF2F7", "#3D5266", "#CBD6E2"),
        "synthetic": ("#F2ECFA", "#5B2D8A", "#D3BEEF"),
    },
)

DARK_TOKENS = WorkstationTokens(
    mode="dark",
    bg_app="#0B131D",
    bg_sidebar="#0F1A26",
    bg_surface="#111E2C",
    bg_surface_alt="#162535",
    bg_elevated="#1A2C3E",
    border="#2B3E52",
    border_strong="#445E78",
    ink="#E6EFF7",
    ink_secondary="#C2D4E4",
    ink_muted="#8FA7BD",
    accent="#2AB3A6",
    accent_subtle="#13383B",
    accent_ink="#061517",
    focus_ring="#4FD4C6",
    selection_bg="rgba(42, 179, 166, 0.22)",
    grid="#203142",
    zero_line="#364C63",
    raw_trace="#3FD3C3",
    filtered_trace="#77B1FF",
    stage_trace="#A6B0FF",
    palette=(
        "#3FD3C3", "#77B1FF", "#F5B461", "#D898F0",
        "#98CC74", "#F28B95", "#6CD2E0", "#B4A3FA",
    ),
    stage_colors={
        "Wake": "#F5B461",
        "REM": "#D898F0",
        "N1": "#6CD2E0",
        "N2": "#77B1FF",
        "N3": "#3FD3C3",
        "Unknown": "#8FA7BD",
    },
    event_colors={
        "signal_quality": "#F28B95",
        "technical_artifact": "#F5B461",
        "spectral_deviation": "#D898F0",
        "temporal_deviation": "#77B1FF",
        "stage_uncertainty": "#6CD2E0",
        "unusual_transition": "#E89BC0",
        "sleep_architecture": "#3FD3C3",
        "respiratory_observation": "#98CC74",
        "quality": "#F28B95",
        "deviations": "#F5B461",
        "staging": "#6CD2E0",
    },
    status_styles={
        "ok": ("#103329", "#74DFB3", "#1F5D4B"),
        "info": ("#132B47", "#8AC0FF", "#284F7D"),
        "warn": ("#382610", "#F7C379", "#69481E"),
        "danger": ("#3C181E", "#F79AA3", "#6E2B36"),
        "neutral": ("#1B2A3A", "#B7C9DA", "#33485E"),
        "synthetic": ("#2B1E42", "#CFA8FF", "#4E3678"),
    },
)


def active_theme_mode() -> ThemeMode:
    """Resolve the active theme mode from UX state or Streamlit context."""
    override = st.session_state.get("ux_theme_mode")
    if override in {"light", "dark"}:
        return override
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def get_tokens(mode: ThemeMode | None = None) -> WorkstationTokens:
    resolved = mode or active_theme_mode()
    return DARK_TOKENS if resolved == "dark" else LIGHT_TOKENS


def status_pill_html(label: str, tone: str = "neutral", tokens: WorkstationTokens | None = None) -> str:
    tk = tokens or get_tokens()
    bg, fg, border = tk.status_styles.get(tone, tk.status_styles["neutral"])
    return (
        f'<span class="ht-pill" style="background:{bg};color:{fg};border-color:{border};">'
        f"{escape(label)}</span>"
    )


def inject_workstation_css(tokens: WorkstationTokens) -> None:
    """Apply restrained, high-density biomedical workstation styling."""
    css = f"""
<style>
:root {{
    --ht-bg-app: {tokens.bg_app};
    --ht-bg-sidebar: {tokens.bg_sidebar};
    --ht-bg-surface: {tokens.bg_surface};
    --ht-bg-surface-alt: {tokens.bg_surface_alt};
    --ht-bg-elevated: {tokens.bg_elevated};
    --ht-border: {tokens.border};
    --ht-border-strong: {tokens.border_strong};
    --ht-ink: {tokens.ink};
    --ht-ink-secondary: {tokens.ink_secondary};
    --ht-ink-muted: {tokens.ink_muted};
    --ht-accent: {tokens.accent};
    --ht-accent-subtle: {tokens.accent_subtle};
    --ht-accent-ink: {tokens.accent_ink};
    --ht-focus: {tokens.focus_ring};
    --ht-radius-sm: {tokens.radius_sm};
    --ht-radius-md: {tokens.radius_md};
    --ht-font-ui: {UI_FONT_STACK};
    --ht-font-mono: {MONO_FONT_STACK};
}}

[data-testid="stAppViewContainer"],
[data-testid="stApp"] {{
    background-color: var(--ht-bg-app);
    color: var(--ht-ink);
    font-family: var(--ht-font-ui);
}}

[data-testid="stHeader"] {{
    background-color: var(--ht-bg-app);
    border-bottom: 1px solid var(--ht-border);
}}

[data-testid="stSidebar"] {{
    background-color: var(--ht-bg-sidebar);
    border-right: 1px solid var(--ht-border);
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding: 0.65rem 0.75rem 1rem;
}}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.35rem;
}}

[data-testid="stMainBlockContainer"] {{
    max-width: 1840px;
    padding: 2.75rem 1.25rem 1.1rem;
}}

[data-testid="stMainBlockContainer"] h1 {{
    font-size: 1.35rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
    padding: 0;
    color: var(--ht-ink);
}}

[data-testid="stMainBlockContainer"] h2 {{
    font-size: 1.08rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    padding: 0.2rem 0 0.15rem;
    color: var(--ht-ink);
}}

[data-testid="stMainBlockContainer"] h3 {{
    font-size: 0.95rem;
    font-weight: 600;
    padding: 0.15rem 0;
    color: var(--ht-ink-secondary);
}}

[data-testid="stAppDeployButton"] {{
    display: none;
}}

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] >
[data-testid="stLayoutWrapper"]:has(> .st-key-ux_record_context),
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > .st-key-ux_record_context {{
    position: sticky;
    top: 3.65rem;
    z-index: 3;
    background: var(--ht-bg-app);
    padding-block: 0.25rem;
}}

.st-key-ux_record_context, .st-key-ux_lab_timeline {{
    gap: 0.4rem;
}}

[data-testid="stExpander"] summary {{
    background-color: var(--ht-bg-surface-alt);
    color: var(--ht-ink);
}}

[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] summary:focus-visible {{
    background-color: var(--ht-accent-subtle);
    color: var(--ht-ink);
}}

[data-testid="stCaptionContainer"] p {{
    color: var(--ht-ink-muted) !important;
}}

[data-baseweb="select"] svg {{
    color: var(--ht-ink-muted);
}}

.st-key-ux_signal_inspection [data-testid="stTable"] {{
    overflow-x: auto;
}}

.st-key-ux_signal_inspection [data-testid="stTable"] :is(th, td) {{
    border-color: var(--ht-border);
    color: var(--ht-ink);
    padding: 0.25rem 0.45rem;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}}

.st-key-ux_signal_inspection [data-testid="stTable"] th {{
    background-color: var(--ht-bg-surface-alt);
}}

@container (max-width: 760px) {{
    .st-key-ux_signal_inspection > [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap;
    }}
    .st-key-ux_signal_inspection > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        flex-basis: 100%;
        min-width: 0;
    }}
}}
.st-key-ux_signal_inspection {{
    container-type: inline-size;
}}

/* Sidebar brand & nav */
.ht-sidebar-brand {{
    padding: 0.25rem 0.2rem 0.55rem;
    border-bottom: 1px solid var(--ht-border);
    margin-bottom: 0.2rem;
}}
.ht-sidebar-brand-title {{
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ht-ink);
    line-height: 1.15;
}}
.ht-sidebar-brand-sub {{
    font-size: 0.74rem;
    color: var(--ht-ink-muted);
    font-family: var(--ht-font-mono);
    letter-spacing: 0.02em;
    text-transform: uppercase;
    margin-top: 2px;
}}

.st-key-ux_nav [data-testid="stVerticalBlock"] {{
    gap: 2px;
}}
.st-key-ux_nav [data-testid="stCaptionContainer"] {{
    padding: 0.42rem 0.35rem 0.1rem;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ht-ink-muted);
}}
.st-key-ux_nav [data-testid="stButton"] button {{
    justify-content: flex-start;
    text-align: left;
    min-height: 1.92rem;
    padding: 0.2rem 0.55rem;
    border-radius: var(--ht-radius-sm);
    font-size: 0.86rem;
    border: 1px solid transparent;
}}
.st-key-ux_nav [data-testid="stButton"] button[kind="tertiary"] {{
    color: var(--ht-ink-secondary);
}}
.st-key-ux_nav [data-testid="stButton"] button[kind="tertiary"]:hover {{
    background-color: var(--ht-bg-surface-alt);
    border-color: var(--ht-border);
}}
.st-key-ux_nav [data-testid="stButton"] button[kind="primary"] {{
    background-color: var(--ht-accent);
    color: var(--ht-accent-ink);
    font-weight: 600;
}}
.st-key-ux_nav [data-testid="stButton"] button p {{
    font-size: 0.86rem;
    line-height: 1.2;
    text-align: left;
}}

/* Top Workspace Bar */
.ht-topbar {{
    background: var(--ht-bg-surface);
    border: 1px solid var(--ht-border);
    border-radius: var(--ht-radius-md);
    padding: 0.5rem 0.8rem;
    margin-bottom: 0.45rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.55rem 1rem;
}}
.ht-topbar-left {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
}}
.ht-topbar-title {{
    font-size: 1.12rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ht-ink);
}}
.ht-topbar-meta {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem 0.9rem;
    font-size: 0.8rem;
    color: var(--ht-ink-secondary);
    font-variant-numeric: tabular-nums;
}}
.ht-kv {{
    display: inline-flex;
    align-items: baseline;
    gap: 0.3rem;
}}
.ht-kv-k {{
    color: var(--ht-ink-muted);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.ht-kv-v {{
    color: var(--ht-ink);
    font-weight: 600;
    font-family: var(--ht-font-mono);
    font-size: 0.8rem;
}}

.ht-pill {{
    display: inline-flex;
    align-items: center;
    padding: 0.1rem 0.45rem;
    border-radius: 3px;
    border: 1px solid;
    font-size: 0.72rem;
    font-weight: 600;
    line-height: 1.35;
    letter-spacing: 0.01em;
    white-space: nowrap;
}}

/* Compact KPI strip */
.ht-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}}
.ht-kpi-card {{
    background: var(--ht-bg-surface);
    border: 1px solid var(--ht-border);
    border-radius: var(--ht-radius-md);
    padding: 0.5rem 0.7rem;
}}
.ht-kpi-label {{
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ht-ink-muted);
    margin-bottom: 0.15rem;
}}
.ht-kpi-value {{
    font-size: 1.28rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    font-family: var(--ht-font-mono);
    color: var(--ht-ink);
    line-height: 1.2;
}}
.ht-kpi-sub {{
    font-size: 0.73rem;
    color: var(--ht-ink-muted);
    margin-top: 0.15rem;
}}

/* Evidence Panel */
.ht-evidence-card {{
    background: var(--ht-bg-surface);
    border: 1px solid var(--ht-border);
    border-radius: var(--ht-radius-md);
    padding: 0.65rem 0.75rem;
    margin-bottom: 0.5rem;
}}
.ht-evidence-header {{
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ht-ink-muted);
    border-bottom: 1px solid var(--ht-border);
    padding-bottom: 0.35rem;
    margin-bottom: 0.5rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    justify-content: space-between;
    align-items: center;
}}
.ht-evidence-row {{
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.22rem 0;
    border-bottom: 1px solid var(--ht-bg-surface-alt);
    font-size: 0.81rem;
}}
.ht-evidence-row .k {{
    color: var(--ht-ink-muted);
    flex-shrink: 0;
}}
.ht-evidence-row .v {{
    color: var(--ht-ink);
    font-family: var(--ht-font-mono);
    text-align: right;
    word-break: break-word;
}}

/* Bottom Operational Status Bar */
.ht-statusbar {{
    margin-top: 0.9rem;
    background: var(--ht-bg-surface);
    border: 1px solid var(--ht-border);
    border-radius: var(--ht-radius-md);
    padding: 0.38rem 0.75rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem 1rem;
    font-family: var(--ht-font-mono);
    font-size: 0.75rem;
    color: var(--ht-ink-secondary);
    font-variant-numeric: tabular-nums;
}}
.ht-statusbar-group {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem 0.9rem;
}}
.ht-sep {{
    color: var(--ht-border-strong);
}}

/* Widget refinements */
[data-testid="stMetric"] {{
    background: var(--ht-bg-surface);
    border: 1px solid var(--ht-border);
    border-radius: var(--ht-radius-md);
    padding: 0.5rem 0.7rem;
}}
[data-testid="stMetricValue"] {{
    font-variant-numeric: tabular-nums;
    font-family: var(--ht-font-mono);
    font-size: 1.35rem;
    color: var(--ht-ink);
}}
[data-testid="stMetricLabel"] p {{
    font-size: 0.78rem;
    color: var(--ht-ink-muted);
}}
[data-testid="stDataFrame"] {{
    border: 1px solid var(--ht-border);
    border-radius: var(--ht-radius-md);
}}
[data-testid="stTabs"] button[role="tab"] {{
    font-size: 0.86rem;
    padding: 0.38rem 0.75rem;
    color: var(--ht-ink-muted);
}}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: var(--ht-ink);
    font-weight: 650;
}}
.st-key-ux_lab_toolbar [data-testid="stVerticalBlock"] {{
    gap: 0.35rem;
}}
.st-key-ux_lab_toolbar [data-testid="stButton"] button {{
    min-height: 2.0rem;
    padding: 0.15rem 0.45rem;
    font-size: 0.82rem;
}}
button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {{
    outline: 2px solid var(--ht-focus) !important;
    outline-offset: 1px !important;
}}

/* Ensure clean readability when UX theme toggle differs from Streamlit config base */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"] {{
    color: var(--ht-ink);
}}
[data-testid="stCaptionContainer"] p {{
    color: var(--ht-ink-muted);
}}
[data-testid="stWidgetLabel"] p {{
    color: var(--ht-ink-secondary);
    font-size: 0.82rem;
}}
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"] {{
    background-color: var(--ht-bg-surface);
    border-color: var(--ht-border);
    border-radius: var(--ht-radius-md);
    color: var(--ht-ink);
}}
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-testid="stNumberInputContainer"] {{
    background-color: var(--ht-bg-surface) !important;
    border-color: var(--ht-border) !important;
    color: var(--ht-ink) !important;
}}
[data-baseweb="select"] span,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-testid="stNumberInputContainer"] input {{
    color: var(--ht-ink) !important;
}}
[data-baseweb="tag"] {{
    background-color: var(--ht-accent-subtle) !important;
    border: 1px solid var(--ht-border-strong) !important;
    color: var(--ht-ink) !important;
}}
[data-baseweb="tag"] span {{
    color: var(--ht-ink) !important;
}}
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"],
[data-testid="stPopover"] > div > button,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-segmented_control"],
[data-baseweb="button-group"] button {{
    background-color: var(--ht-bg-surface-alt) !important;
    border-color: var(--ht-border) !important;
    color: var(--ht-ink-secondary) !important;
}}
button[data-testid="stBaseButton-segmented_control"] *,
[data-testid="stPopover"] button *,
[data-testid="stBaseButton-secondary"] *,
[data-testid="stDownloadButton"] button * {{
    color: var(--ht-ink-secondary) !important;
}}
button[data-testid="stBaseButton-segmented_controlActive"],
button[data-testid="stBaseButton-segmented_controlActive"]:hover,
[data-baseweb="button-group"] button[aria-checked="true"],
[data-baseweb="button-group"] button[aria-pressed="true"],
[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {{
    background-color: var(--ht-accent) !important;
    border-color: var(--ht-accent) !important;
    color: var(--ht-accent-ink) !important;
}}
button[data-testid="stBaseButton-segmented_controlActive"] *,
[data-baseweb="button-group"] button[aria-checked="true"] *,
[data-baseweb="button-group"] button[aria-pressed="true"] *,
[data-testid="stBaseButton-primary"] *,
[data-testid="stFormSubmitButton"] button[kind="primary"] * {{
    color: var(--ht-accent-ink) !important;
}}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] ul {{
    background-color: var(--ht-bg-surface) !important;
    color: var(--ht-ink) !important;
    border: 1px solid var(--ht-border) !important;
}}
[data-baseweb="popover"] [role="option"] {{
    color: var(--ht-ink) !important;
}}
[data-baseweb="popover"] [role="option"]:hover {{
    background-color: var(--ht-accent-subtle) !important;
}}

@media (max-width: 1100px) {{
    [data-testid="stMainBlockContainer"] {{
        padding: 3.0rem 0.85rem 1rem;
    }}
}}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


@lru_cache(maxsize=4)
def _plot_template(name: str) -> go.layout.Template:
    """Resolve a named Plotly template once.

    Passing the name makes Plotly look it up and copy it for every figure (~20 ms each,
    several figures per rerun). Passing the resolved object gives the same layout for
    about a third of the cost.
    """
    return pio.templates[name]


def ux_plot_layout(
    fig: go.Figure,
    x_title: str | None = None,
    y_title: str | None = None,
    height: int = 340,
    *,
    tokens: WorkstationTokens | None = None,
    show_legend: bool = True,
) -> go.Figure:
    tk = tokens or get_tokens()
    fig.update_layout(
        template=_plot_template("plotly_dark" if tk.mode == "dark" else "plotly_white"),
        height=height,
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin={"l": 56, "r": 18, "t": 36, "b": 42},
        paper_bgcolor=tk.bg_surface,
        plot_bgcolor=tk.bg_surface,
        colorway=tk.palette,
        font={"color": tk.ink, "family": UI_FONT_STACK, "size": 11.5},
        showlegend=show_legend,
        legend={"orientation": "h", "y": 1.07, "x": 1.0, "xanchor": "right", "font": {"size": 11}},
        hoverlabel={
            "bgcolor": tk.bg_elevated,
            "bordercolor": tk.border_strong,
            "font": {"color": tk.ink, "family": MONO_FONT_STACK, "size": 11},
        },
    )
    fig.update_xaxes(
        gridcolor=tk.grid,
        zerolinecolor=tk.zero_line,
        linecolor=tk.border,
        tickfont={"color": tk.ink_muted, "size": 10.5},
        title_font={"color": tk.ink_secondary, "size": 11},
    )
    fig.update_yaxes(
        gridcolor=tk.grid,
        zerolinecolor=tk.zero_line,
        linecolor=tk.border,
        tickfont={"color": tk.ink_muted, "size": 10.5},
        title_font={"color": tk.ink_secondary, "size": 11},
    )
    return fig


def ux_plot(ui, fig: go.Figure, key: str, *, export: bool = False, fixed_axes: bool = False) -> None:
    st.plotly_chart(
        fig, width="stretch", theme=None, key=key,
        config={"displaylogo": False, "displayModeBar": not fixed_axes},
    )
    if export:
        st.download_button(
            ui.t("figure_html"),
            data=lambda: fig.to_html(include_plotlyjs=True, full_html=True).encode("utf-8"),
            file_name=f"{key}.html",
            mime="text/html",
            on_click="ignore",
            key=f"{key}_export",
        )
