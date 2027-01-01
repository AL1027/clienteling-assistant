"""Luxury Clienteling Assistant: entry point.

Sets up the page, the header (brand and advisor picker) and the top navigation.
Each page lives in app/views/. Data helpers are in app/data.py, visuals in app/ui.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cl_data as data  # noqa: E402
import cl_ui as ui  # noqa: E402

DEMO_NOTE = (
    "Demo built on a public retail dataset (UCI Online Retail II) with simulated client attributes. "
    "Not real luxury data."
)
BRAND_NOTE = "No action in this tool is a discount or promotion."

st.set_page_config(
    page_title="Luxury Clienteling Assistant",
    layout="wide",
    initial_sidebar_state="collapsed",
)
ui.inject_css()

advisors = sorted(data.load_actions()["sim_advisor"].unique().tolist())

left, right = st.columns([3, 1.2], vertical_alignment="center")
with left:
    ui.brand("Luxury Clienteling Assistant", "Advisor desk")
with right:
    st.selectbox("Advisor", advisors, key="advisor")

st.markdown(
    ui.pill(DEMO_NOTE) + ui.pill(f"<strong>Brand protection:</strong> {BRAND_NOTE}", accent=True),
    unsafe_allow_html=True,
)

pages = [
    st.Page("views/today.py", title="This week", icon=":material/event_available:", default=True),
    st.Page("views/client.py", title="Client", icon=":material/person:"),
    st.Page("views/portfolio.py", title="Portfolio", icon=":material/insights:"),
    st.Page("views/about.py", title="How it works", icon=":material/info:"),
]
st.navigation(pages, position="top").run()
