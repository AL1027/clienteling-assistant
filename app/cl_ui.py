"""Visual layer for the Clienteling Assistant: theme CSS and reusable components.

No number is hard-coded here: callers pass in values computed from the data.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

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
PLAYBOOK_COLORS = {
    "Call personally": TERRACOTTA,
    "Invite and thank": PLUM,
    "Nurture": SAGE,
}

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp, [data-testid="stAppViewContainer"] {{
  background: radial-gradient(1100px 480px at 100% -8%, #F6E3CD 0%, {IVORY} 55%);
  color: {INK};
  font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}
header[data-testid="stHeader"] {{ background: rgba(251,246,238,.85); backdrop-filter: blur(6px); }}
.block-container {{ padding-top: 4.4rem; max-width: 1240px; }}
section[data-testid="stSidebar"] {{ display: none; }}
[data-testid="stSidebarCollapsedControl"] {{ display: none; }}

h1, h2, h3, .serif {{
  font-family: 'Playfair Display', Georgia, serif !important;
  color: {AUBERGINE} !important;
  letter-spacing: .2px;
}}

/* ---------- Brand bar ---------- */
.brand {{ display: flex; align-items: center; gap: 14px; padding: 4px 0 2px; }}
.brand-mark {{
  width: 46px; height: 46px; border-radius: 14px; flex: none;
  background: linear-gradient(135deg, {AUBERGINE}, {TERRACOTTA});
  display: flex; align-items: center; justify-content: center;
  font-family: 'Playfair Display', serif; font-size: 24px; color: #F4DFA0;
  box-shadow: 0 8px 20px rgba(61,31,58,.25);
}}
.brand-name {{ font-family: 'Playfair Display', serif; font-size: 25px; color: {AUBERGINE}; line-height: 1.1; }}
.brand-sub {{ font-size: 12px; letter-spacing: 2.4px; text-transform: uppercase; color: {MUTED}; }}

.pill {{
  display: inline-block; background: {SAND}; color: #6B5A4A; border: 1px solid {LINE};
  border-radius: 999px; padding: 5px 14px; font-size: 12.5px; margin: 2px 8px 8px 0;
}}
.pill.accent {{ background: #F6E3DC; border-color: #EBC7BA; color: #8E3A22; }}

/* ---------- Page heading ---------- */
.page-head {{ margin: 10px 0 14px; }}
.page-title {{ font-family: 'Playfair Display', serif; font-size: 36px; color: {AUBERGINE}; line-height: 1.1; }}
.page-sub {{ color: {MUTED}; font-size: 15.5px; margin-top: 4px; max-width: 760px; line-height: 1.5; }}

/* ---------- Stat strip ---------- */
.strip {{
  display: grid; grid-template-columns: repeat(var(--n, 4), 1fr);
  background: #fff; border: 1px solid {LINE}; border-radius: 20px; margin: 6px 0 22px; overflow: hidden;
}}
.stat {{ padding: 16px 22px; border-right: 1px solid {LINE}; position: relative; }}
.stat:last-child {{ border-right: none; }}
.stat::before {{ content: ""; position: absolute; left: 0; top: 16px; bottom: 16px; width: 4px; border-radius: 0 4px 4px 0; background: var(--accent); }}
.stat-label {{ font-size: 11.5px; letter-spacing: 1.6px; text-transform: uppercase; color: {MUTED}; }}
.stat-value {{ font-family: 'Playfair Display', serif; font-size: 34px; color: {AUBERGINE}; line-height: 1.15; }}
.stat-note {{ font-size: 12.5px; color: {MUTED}; }}

/* ---------- Board ---------- */
.col-head {{
  display: flex; align-items: baseline; gap: 10px; padding: 10px 4px 6px;
  border-bottom: 3px solid var(--c); margin-bottom: 12px;
}}
.col-title {{ font-family: 'Playfair Display', serif; font-size: 21px; color: {AUBERGINE}; }}
.col-count {{
  background: var(--c); color: #fff; border-radius: 999px; padding: 1px 10px; font-size: 12.5px; font-weight: 600;
}}
.col-hint {{ font-size: 12.5px; color: {MUTED}; margin: -6px 2px 12px; line-height: 1.4; min-height: 34px; }}
.empty {{ border: 1.5px dashed {LINE}; border-radius: 16px; padding: 22px; text-align: center; color: {MUTED}; font-size: 14px; }}

/* ---------- Ticket (client card) ---------- */
.ticket {{
  background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 14px 16px 13px;
  position: relative; overflow: hidden; margin-bottom: 4px;
  transition: transform .18s ease, box-shadow .18s ease;
}}
.ticket::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--seg); }}
.ticket:hover {{ transform: translateY(-3px); box-shadow: 0 14px 30px rgba(43,35,32,.11); }}
.ticket.hold {{ background: #FCFAF6; }}
.ticket.hold::before {{ background: #CFC4D6; }}
.t-top {{ display: flex; align-items: center; gap: 9px; flex-wrap: wrap; padding-left: 6px; }}
.t-rank {{
  width: 30px; height: 30px; border-radius: 50%; background: var(--seg); color: #fff; flex: none;
  display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 13px;
}}
.t-id {{ font-family: 'Playfair Display', serif; font-size: 19px; color: {INK}; }}
.t-prio {{ margin-left: auto; text-align: right; line-height: 1; }}
.t-prio small {{ display: block; font-size: 10px; letter-spacing: 1.4px; text-transform: uppercase; color: {MUTED}; margin-bottom: 2px; }}
.t-prio b {{ font-family: 'Playfair Display', serif; font-size: 22px; color: {AUBERGINE}; }}
.t-action {{ margin: 10px 0 2px 6px; font-weight: 600; font-size: 14.5px; color: {AUBERGINE}; }}
.t-reason {{ margin-left: 6px; color: #5E5148; font-size: 13.5px; line-height: 1.5; }}
.t-reason.clamp {{ display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }}

.badge {{
  display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: 11px; font-weight: 600;
  letter-spacing: .4px; background: var(--bg); color: var(--fg);
}}

/* ---------- Profile ---------- */
.profile {{
  background: linear-gradient(160deg, {AUBERGINE} 0%, {PLUM} 70%, #7A3A4F 120%); color: {IVORY};
  border-radius: 24px; padding: 26px 28px; box-shadow: 0 16px 40px rgba(61,31,58,.22);
}}
.profile-eyebrow {{ font-size: 11.5px; letter-spacing: 2.6px; text-transform: uppercase; color: #E6C97A; }}
.profile-id {{ font-family: 'Playfair Display', serif; font-size: 40px; line-height: 1.1; margin: 4px 0 10px; }}
.profile .badge {{ background: rgba(255,255,255,.16); color: #fff; }}
.nba {{ margin-top: 18px; background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18); border-radius: 16px; padding: 14px 16px; }}
.nba-label {{ font-size: 11px; letter-spacing: 1.8px; text-transform: uppercase; color: #E6C97A; }}
.nba-action {{ font-weight: 600; font-size: 16.5px; margin: 4px 0; }}
.nba-reason {{ font-size: 14px; opacity: .92; line-height: 1.5; }}

.facts {{ background: #fff; border: 1px solid {LINE}; border-radius: 20px; padding: 6px 20px; }}
.fact {{ display: flex; gap: 12px; padding: 12px 0; border-bottom: 1px solid #F1E7D6; font-size: 14.5px; line-height: 1.5; }}
.fact:last-child {{ border-bottom: none; }}
.fact-dot {{ width: 9px; height: 9px; border-radius: 50%; background: {GOLD}; margin-top: 7px; flex: none; }}
.mini-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.mini {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px; padding: 12px 16px; }}
.mini-label {{ font-size: 11px; letter-spacing: 1.4px; text-transform: uppercase; color: {MUTED}; }}
.mini-value {{ font-family: 'Playfair Display', serif; font-size: 25px; color: {AUBERGINE}; }}

/* ---------- Segments ---------- */
.seg-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 6px 0 18px; }}
.seg {{ background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 16px 16px 14px; border-top: 5px solid var(--seg); }}
.seg-name {{ font-family: 'Playfair Display', serif; font-size: 17px; color: {INK}; }}
.seg-big {{ font-family: 'Playfair Display', serif; font-size: 28px; color: var(--seg); margin-top: 6px; }}
.seg-line {{ font-size: 12.5px; color: {MUTED}; }}

.callout {{
  background: linear-gradient(90deg, #F6ECDD, {IVORY}); border: 1px solid {LINE}; border-radius: 16px;
  padding: 14px 20px; margin: 4px 0 16px; color: #4C3F36; line-height: 1.55;
}}
.callout b {{ color: {AUBERGINE}; }}
.step {{ display: flex; gap: 14px; background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 16px 20px; margin-bottom: 10px; }}
.step-n {{ font-family: 'Playfair Display', serif; font-size: 30px; color: {TERRACOTTA}; line-height: 1; flex: none; width: 34px; }}
.step b {{ color: {AUBERGINE}; }}
.step p {{ margin: 2px 0 0; color: #5E5148; font-size: 14.5px; line-height: 1.55; }}

/* ---------- Native widgets ---------- */
[role="tablist"] {{ gap: 8px; }}
div[data-baseweb="select"] > div {{ background: #fff !important; border-color: {LINE} !important; border-radius: 12px !important; color: {INK} !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] input {{ color: {INK} !important; }}
span[data-baseweb="tag"] {{ background-color: {PLUM} !important; color: {IVORY} !important; border-radius: 999px !important; }}
span[data-baseweb="tag"] span {{ color: {IVORY} !important; }}

button[data-testid="stBaseButton-secondary"] {{
  border-radius: 999px; border: 1px solid {PLUM}; background: transparent; color: {PLUM}; padding: 2px 16px; font-size: 13px;
}}
button[data-testid="stBaseButton-secondary"]:hover {{ background: {PLUM}; color: #fff; border-color: {PLUM}; }}
button[data-testid="stBaseButton-primary"], .stDownloadButton button {{
  border-radius: 999px; border: 1px solid {AUBERGINE}; background: {AUBERGINE}; color: {IVORY}; padding: 6px 22px;
}}
button[data-testid="stBaseButton-primary"]:hover, .stDownloadButton button:hover {{ background: {TERRACOTTA}; border-color: {TERRACOTTA}; color: #fff; }}

[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 14px; overflow: hidden; }}
[data-testid="stExpander"] {{ background: rgba(255,255,255,.65); border: 1px solid {LINE}; border-radius: 16px; }}
[data-testid="stPopoverButton"] {{ border-radius: 999px; }}

@media (max-width: 900px) {{
  .strip {{ grid-template-columns: repeat(2, 1fr); }}
  .stat {{ border-bottom: 1px solid {LINE}; }}
  .seg-grid {{ grid-template-columns: repeat(2, 1fr); }}
  .mini-grid {{ grid-template-columns: repeat(2, 1fr); }}
  .page-title {{ font-size: 28px; }}
  .profile-id {{ font-size: 32px; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _e(value: object) -> str:
    return html.escape(str(value))


def brand(name: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="brand"><div class="brand-mark">C</div><div>'
        f'<div class="brand-name">{_e(name)}</div><div class="brand-sub">{_e(subtitle)}</div></div></div>',
        unsafe_allow_html=True,
    )


def pill(text: str, accent: bool = False) -> str:
    """Return pill HTML. `text` may contain trusted markup (callers pass their own constants)."""
    return f'<span class="pill{" accent" if accent else ""}">{text}</span>'


def page_head(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-head"><div class="page-title">{_e(title)}</div>'
        f'<div class="page-sub">{_e(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def stat_strip(items: list[tuple[str, str, str, str]]) -> None:
    """items: (label, value, note, accent colour)."""
    cells = "".join(
        f'<div class="stat" style="--accent:{c}"><div class="stat-label">{_e(label)}</div>'
        f'<div class="stat-value">{_e(value)}</div><div class="stat-note">{_e(note)}</div></div>'
        for label, value, note, c in items
    )
    st.markdown(f'<div class="strip" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def column_header(title: str, count: int, hint: str, color: str) -> None:
    st.markdown(
        f'<div class="col-head" style="--c:{color}"><span class="col-title">{_e(title)}</span>'
        f'<span class="col-count" style="--c:{color}">{count}</span></div>'
        f'<div class="col-hint">{_e(hint)}</div>',
        unsafe_allow_html=True,
    )


def empty_state(text: str) -> None:
    st.markdown(f'<div class="empty">{_e(text)}</div>', unsafe_allow_html=True)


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


def ticket(
    client_id: object,
    segment: str,
    action: str,
    reason: str,
    rank: object | None = None,
    priority: str = "",
    reconnect: bool = False,
    hold_days: int | None = None,
    clamp: bool = True,
) -> None:
    """One client as a ticket. `priority` is blank for suppressed clients, so no score shows."""
    color = SEGMENT_COLORS.get(segment, STONE)
    badges = badge(segment)
    if reconnect:
        badges += " " + badge("Reconnect", "reconnect")
    if hold_days is not None:
        badges += " " + badge(f"Hold, contacted {hold_days} d ago", "hold")
    rank_html = f'<div class="t-rank">{_e(rank)}</div>' if rank is not None else ""
    prio_html = f'<div class="t-prio"><small>Priority</small><b>{_e(priority)}</b></div>' if priority else ""
    st.markdown(
        f'<div class="ticket{" hold" if hold_days is not None else ""}" style="--seg:{color}">'
        f'<div class="t-top">{rank_html}<div class="t-id">Client {_e(client_id)}</div>{badges}{prio_html}</div>'
        f'<div class="t-action">{_e(action)}</div>'
        f'<div class="t-reason{" clamp" if clamp else ""}">{_e(reason)}</div></div>',
        unsafe_allow_html=True,
    )


def profile_panel(
    client_id: object, segment: str, tier: str, status: str, action: str, reason: str, priority: str
) -> None:
    badges = badge(segment) + " " + badge(f"Simulated tier: {tier}", "plain") + " " + badge(f"Status: {status}", "plain")
    prio = f" &nbsp;·&nbsp; Priority {_e(priority)}" if priority else " &nbsp;·&nbsp; Suppressed, no score shown"
    st.markdown(
        f'<div class="profile"><div class="profile-eyebrow">Client profile</div>'
        f'<div class="profile-id">Client {_e(client_id)}</div>{badges}'
        f'<div class="nba"><div class="nba-label">Next best action{prio}</div>'
        f'<div class="nba-action">{_e(action)}</div><div class="nba-reason">{_e(reason)}</div></div></div>',
        unsafe_allow_html=True,
    )


def facts(items: list[str]) -> None:
    rows = "".join(f'<div class="fact"><div class="fact-dot"></div><div>{_e(t)}</div></div>' for t in items)
    st.markdown(f'<div class="facts">{rows}</div>', unsafe_allow_html=True)


def mini_grid(items: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="mini"><div class="mini-label">{_e(l)}</div><div class="mini-value">{_e(v)}</div></div>'
        for l, v in items
    )
    st.markdown(f'<div class="mini-grid">{cells}</div>', unsafe_allow_html=True)


def segment_cards(items: list[dict]) -> None:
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


def steps(items: list[tuple[str, str]]) -> None:
    rows = "".join(
        f'<div class="step"><div class="step-n">{n}</div><div><b>{_e(t)}</b><p>{_e(d)}</p></div></div>'
        for n, (t, d) in enumerate(items, start=1)
    )
    st.markdown(rows, unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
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


def priority_gauge(value: float, color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number=dict(font=dict(family="Playfair Display, serif", size=44, color=AUBERGINE)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=LINE),
                bar=dict(color=color, thickness=0.32),
                bgcolor=SAND,
                borderwidth=0,
            ),
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=36, r=36, t=30, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=INK),
    )
    return fig
