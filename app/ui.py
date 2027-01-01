"""Visual layer for the Clienteling Assistant.

Everything that is about looks (theme CSS, hero, KPI tiles, client cards, badges and
Plotly styling) lives here so that streamlit_app.py stays about the data and the logic.
No number is hard-coded in this file: callers pass in values computed from the data.
"""

from __future__ import annotations

import html

import streamlit as st

# Palette: warm ivory canvas, aubergine and terracotta for depth, champagne gold for accents.
IVORY = "#FBF6EE"
SAND = "#F3E9DA"
LINE = "#EADBC5"
INK = "#2B2320"
MUTED = "#7A6A5C"
AUBERGINE = "#3D1F3A"
PLUM = "#5B2A56"
TERRACOTTA = "#B4543A"
GOLD = "#B8922F"
SAGE = "#5E8F78"
STONE = "#8F877D"

SEGMENT_COLORS = {
    "Top clients": PLUM,
    "Loyal regulars": TERRACOTTA,
    "Lapsing clients": GOLD,
    "New and promising": SAGE,
    "Dormant": STONE,
}

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp, [data-testid="stAppViewContainer"] {{
  background: radial-gradient(1200px 500px at 85% -10%, #F6E7D3 0%, {IVORY} 55%);
  color: {INK};
  font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; max-width: 1200px; }}

h1, h2, h3, .serif {{
  font-family: 'Playfair Display', Georgia, serif !important;
  color: {AUBERGINE} !important;
  letter-spacing: .2px;
}}
h3 {{ margin-top: .6rem; }}

/* ---------- Hero ---------- */
.hero {{
  position: relative; overflow: hidden; color: {IVORY};
  background: linear-gradient(120deg, {AUBERGINE} 0%, {PLUM} 58%, {TERRACOTTA} 125%);
  border-radius: 24px; padding: 34px 42px 32px; margin-bottom: 14px;
  box-shadow: 0 16px 44px rgba(61,31,58,.24);
}}
.hero::after {{
  content: ""; position: absolute; right: -70px; top: -90px; width: 300px; height: 300px; border-radius: 50%;
  background: radial-gradient(circle at 30% 30%, rgba(230,201,122,.55), rgba(230,201,122,0) 70%);
}}
.hero-eyebrow {{ text-transform: uppercase; letter-spacing: 3.2px; font-size: 12px; color: #E6C97A; }}
.hero-title {{ font-family: 'Playfair Display', serif; font-size: 42px; line-height: 1.08; margin: 8px 0 8px; color: {IVORY}; }}
.hero-sub {{ font-size: 16px; opacity: .9; max-width: 700px; line-height: 1.5; }}

/* ---------- Notes ---------- */
.pill {{
  display: inline-block; background: {SAND}; color: #6B5A4A; border: 1px solid {LINE};
  border-radius: 999px; padding: 6px 15px; font-size: 12.5px; margin: 2px 8px 14px 0;
}}
.pill.accent {{ background: #F6E3DC; border-color: #EBC7BA; color: #8E3A22; }}

/* ---------- KPI tiles ---------- */
.kpi-row {{ display: grid; grid-template-columns: repeat(var(--n, 4), 1fr); gap: 14px; margin: 6px 0 20px; }}
.kpi {{
  background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 16px 20px;
  border-top: 4px solid var(--accent, {GOLD});
  transition: transform .18s ease, box-shadow .18s ease;
}}
.kpi:hover {{ transform: translateY(-3px); box-shadow: 0 12px 28px rgba(91,42,86,.13); }}
.kpi-label {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 1.6px; color: {MUTED}; }}
.kpi-value {{ font-family: 'Playfair Display', serif; font-size: 30px; color: {AUBERGINE}; margin-top: 2px; }}
.kpi-note {{ font-size: 12.5px; color: {MUTED}; }}

/* ---------- Client cards ---------- */
.card {{
  background: #fff; border: 1px solid {LINE}; border-left: 6px solid var(--seg, {GOLD});
  border-radius: 16px; padding: 15px 20px; margin-bottom: 11px;
  transition: transform .18s ease, box-shadow .18s ease;
}}
.card:hover {{ transform: translateX(3px); box-shadow: 0 10px 26px rgba(43,35,32,.10); }}
.card.hold {{ background: #FCFAF6; border-left-color: #CFC4D6; }}
.card-top {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
.rank {{
  width: 34px; height: 34px; border-radius: 50%; background: var(--seg, {GOLD}); color: #fff;
  display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 14px; flex: none;
}}
.card-id {{ font-family: 'Playfair Display', serif; font-size: 20px; color: {INK}; }}
.card-prio {{ margin-left: auto; font-size: 12.5px; color: {MUTED}; }}
.card-prio b {{ font-family: 'Playfair Display', serif; font-size: 20px; color: {AUBERGINE}; margin-left: 4px; }}
.card-action {{ margin-top: 9px; font-weight: 600; color: {AUBERGINE}; }}
.card-reason {{ margin-top: 3px; color: #5E5148; font-size: 14.5px; line-height: 1.5; }}

.badge {{
  display: inline-block; border-radius: 999px; padding: 3px 11px; font-size: 11.5px; font-weight: 600;
  letter-spacing: .4px; background: var(--bg); color: var(--fg);
}}

/* ---------- Segment cards ---------- */
.seg-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 6px 0 18px; }}
.seg {{
  background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 16px 16px 14px;
  border-top: 5px solid var(--seg);
}}
.seg-name {{ font-family: 'Playfair Display', serif; font-size: 17px; color: {INK}; }}
.seg-big {{ font-family: 'Playfair Display', serif; font-size: 28px; color: var(--seg); margin-top: 6px; }}
.seg-line {{ font-size: 12.5px; color: {MUTED}; }}

/* ---------- Callout ---------- */
.callout {{
  background: linear-gradient(90deg, #F6ECDD, #FBF6EE); border: 1px solid {LINE}; border-radius: 16px;
  padding: 14px 20px; margin: 4px 0 16px; color: #4C3F36; line-height: 1.55;
}}
.callout b {{ color: {AUBERGINE}; }}

/* ---------- Tabs ---------- */
[role="tablist"] {{ gap: 8px; border-bottom: none !important; box-shadow: none !important; }}
[role="tablist"] [role="tab"], [data-testid="stTab"], button[data-baseweb="tab"] {{
  border-radius: 999px !important; padding: 8px 20px !important; background: {SAND} !important; height: auto !important;
}}
[role="tablist"] [role="tab"] p, [data-testid="stTab"] p, button[data-baseweb="tab"] p {{
  color: #6B5A4A !important; font-weight: 500;
}}
[role="tablist"] [role="tab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] {{ background: {AUBERGINE} !important; }}
[role="tab"][aria-selected="true"] p {{ color: {IVORY} !important; }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display: none !important; }}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{ background: {SAND}; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {{ color: {INK} !important; }}
.side-brand {{ font-family: 'Playfair Display', serif; font-size: 22px; color: {AUBERGINE}; margin-bottom: 2px; }}
.side-sub {{ font-size: 12.5px; color: {MUTED}; margin-bottom: 10px; }}

/* ---------- Inputs ---------- */
div[data-baseweb="select"] > div {{ background: #fff !important; border-color: {LINE} !important; border-radius: 12px !important; color: {INK} !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] input {{ color: {INK} !important; }}
span[data-baseweb="tag"] {{ background-color: {PLUM} !important; color: {IVORY} !important; border-radius: 999px !important; }}
span[data-baseweb="tag"] span {{ color: {IVORY} !important; }}

.stButton > button, .stDownloadButton > button {{
  border-radius: 999px; border: 1px solid {AUBERGINE}; background: {AUBERGINE}; color: {IVORY}; padding: 8px 22px;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: {TERRACOTTA}; border-color: {TERRACOTTA}; color: #fff; }}

[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 14px; overflow: hidden; }}
[data-testid="stExpander"] {{ background: rgba(255,255,255,.6); border: 1px solid {LINE}; border-radius: 14px; }}

@media (max-width: 900px) {{
  .kpi-row {{ grid-template-columns: repeat(2, 1fr); }}
  .seg-grid {{ grid-template-columns: repeat(2, 1fr); }}
  .hero-title {{ font-size: 30px; }}
  .hero {{ padding: 26px 24px; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _e(value: object) -> str:
    return html.escape(str(value))


def hero(title: str, subtitle: str, eyebrow: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-eyebrow">{_e(eyebrow)}</div>'
        f'<div class="hero-title">{_e(title)}</div><div class="hero-sub">{_e(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def pill(text: str, accent: bool = False) -> str:
    """Return pill HTML (so callers can place several pills on one line)."""
    return f'<span class="pill{" accent" if accent else ""}">{text}</span>'


def kpi_row(items: list[tuple[str, str, str, str]]) -> None:
    """items: (label, value, note, accent colour)."""
    cells = "".join(
        f'<div class="kpi" style="--accent:{c}"><div class="kpi-label">{_e(label)}</div>'
        f'<div class="kpi-value">{_e(value)}</div><div class="kpi-note">{_e(note)}</div></div>'
        for label, value, note, c in items
    )
    st.markdown(f'<div class="kpi-row" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "segment") -> str:
    if kind == "segment":
        color = SEGMENT_COLORS.get(text, STONE)
        bg, fg = color + "22", color
    elif kind == "reconnect":
        bg, fg = "#FBE3DA", "#9A3B22"
    elif kind == "hold":
        bg, fg = "#EFE8F5", PLUM
    else:
        bg, fg = SAND, MUTED
    return f'<span class="badge" style="--bg:{bg};--fg:{fg}">{_e(text)}</span>'


def client_card(
    client_id: object,
    segment: str,
    action: str,
    reason: str,
    rank: object | None = None,
    priority: str = "",
    reconnect: bool = False,
    hold_days: int | None = None,
) -> None:
    """One client as a card. `priority` is blank for suppressed clients, so no score is shown."""
    color = SEGMENT_COLORS.get(segment, STONE)
    badges = badge(segment)
    if reconnect:
        badges += " " + badge("Reconnect", "reconnect")
    if hold_days is not None:
        badges += " " + badge(f"Hold, contacted {hold_days} d ago", "hold")
    rank_html = f'<div class="rank">{_e(rank)}</div>' if rank is not None else ""
    prio_html = f'<div class="card-prio">Priority<b>{_e(priority)}</b></div>' if priority else ""
    st.markdown(
        f'<div class="card{" hold" if hold_days is not None else ""}" style="--seg:{color}">'
        f'<div class="card-top">{rank_html}<div class="card-id">Client {_e(client_id)}</div>{badges}{prio_html}</div>'
        f'<div class="card-action">{_e(action)}</div><div class="card-reason">{_e(reason)}</div></div>',
        unsafe_allow_html=True,
    )


def segment_cards(items: list[dict]) -> None:
    """items: dicts with name, clients (str), share_clients (str), share_revenue (str)."""
    cells = "".join(
        f'<div class="seg" style="--seg:{SEGMENT_COLORS.get(i["name"], STONE)}">'
        f'<div class="seg-name">{_e(i["name"])}</div><div class="seg-big">{_e(i["share_revenue"])}</div>'
        f'<div class="seg-line">of revenue from {_e(i["share_clients"])} of clients</div>'
        f'<div class="seg-line">{_e(i["clients"])} clients</div></div>'
        for i in items
    )
    st.markdown(f'<div class="seg-grid">{cells}</div>', unsafe_allow_html=True)


def callout(html_text: str) -> None:
    st.markdown(f'<div class="callout">{html_text}</div>', unsafe_allow_html=True)


def style_fig(fig, height: int = 340):
    fig.update_layout(
        font=dict(family="DM Sans, sans-serif", color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=78, b=10),
        title=dict(y=0.93, x=0.0, xanchor="left", yanchor="top"),
        title_font=dict(family="Playfair Display, serif", size=20, color=AUBERGINE),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#EFE3CF", zeroline=False)
    return fig
