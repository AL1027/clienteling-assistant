"""Data loading and small helpers shared by every page. No visual code lives here."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEGMENT_ORDER = [
    "Top clients",
    "Lapsing clients",
    "Loyal regulars",
    "New and promising",
    "Dormant",
]

SUPPRESS_ACTION = "No contact (suppress)"

# The board groups actions into three advisor playbooks.
PLAYBOOKS = ["Call personally", "Invite and thank", "Nurture"]
PLAYBOOK_HINT = {
    "Call personally": "A voice, not a message. Reconnect with someone who has gone quiet.",
    "Invite and thank": "Warm, in-person gestures for clients who are close to the house.",
    "Nurture": "Gentle introductions and check-ins that keep the door open.",
}


@st.cache_data
def load_actions() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "client_actions.csv")
    df["Customer ID"] = df["Customer ID"].astype(str)
    return df


@st.cache_data
def load_transactions() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "transactions_clean.parquet")
    df["Customer ID"] = df["Customer ID"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


@st.cache_data
def load_category_shares() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "client_category_shares.csv")
    df["Customer ID"] = df["Customer ID"].astype(str)
    return df


def display_priority(row: pd.Series) -> str:
    """Suppressed clients get no visible score, because a score suggests someone should act."""
    if row["recommended_action"] == SUPPRESS_ACTION:
        return ""
    return f"{float(row['priority_score']):.1f}"


def playbook_of(action: str) -> str:
    """Map a recommended action to one of the three playbooks."""
    a = str(action).lower()
    if "personal" in a:
        return "Call personally"
    if "private preview" in a or "thank-you" in a:
        return "Invite and thank"
    return "Nurture"


def selected_advisor() -> str:
    """The advisor chosen in the header (set by the entry script)."""
    return st.session_state.get("advisor", "Advisor 01")


def advisor_frame() -> pd.DataFrame:
    df = load_actions()
    return df.loc[df["sim_advisor"] == selected_advisor()].copy()
