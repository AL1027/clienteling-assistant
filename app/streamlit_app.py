"""Phase 5: Luxury Clienteling Assistant — Streamlit App.

Loads exclusively from precomputed files in data/processed/ using st.cache_data.
Designed with a restrained neutral luxury palette, zero emojis, and clear
human-in-the-loop advisor workflows.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CHARCOAL = "#1F2421"
MUTED_GOLD = "#A68A56"
SLATE = "#6B7280"
STONE = "#D1D5DB"
OFF_WHITE = "#FAF9F6"
SURFACE = "#FFFFFF"

SEGMENT_ORDER = [
    "Top clients",
    "Lapsing clients",
    "Loyal regulars",
    "New and promising",
    "Dormant",
]

st.set_page_config(
    page_title="Luxury Clienteling Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Restrained luxury styling (neutral off-white, charcoal, muted gold).
st.markdown(
    f"""
    <style>
        /* Metric labels: make them readable slate, not faint grey */
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricLabel"] p {{
        color: {SLATE} !important;
        opacity: 1 !important;
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {{
        color: {CHARCOAL} !important;
    }}

    /* Tabs: readable inactive tabs, charcoal active tab */
    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] div {{
        color: {SLATE} !important;
        opacity: 1 !important;
    }}

    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {CHARCOAL} !important;
        font-weight: 600;
    }}

    /* Selectbox / multiselect: light surfaces, charcoal text */
    div[data-baseweb="select"] > div {{
        background-color: {SURFACE} !important;
        color: {CHARCOAL} !important;
        border-color: {STONE} !important;
    }}

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input {{
        color: {CHARCOAL} !important;
    }}

    /* Multiselect pills: muted gold or charcoal instead of Streamlit red */
    span[data-baseweb="tag"] {{
        background-color: {CHARCOAL} !important;
        color: {OFF_WHITE} !important;
    }}

    span[data-baseweb="tag"] span {{
        color: {OFF_WHITE} !important;
    }}

    /* Dataframe / table container light border */
    [data-testid="stDataFrame"] {{
        border: 1px solid {STONE};
        border-radius: 6px;
    }}
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600&family=Inter:wght@400;500&display=swap');

    /* Main canvas */
    .stApp, [data-testid="stAppViewContainer"] {{
        background-color: {OFF_WHITE};
        color: {CHARCOAL};
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    /* Remove the dark default top bar */
    header[data-testid="stHeader"] {{
        background-color: {OFF_WHITE};
    }}

    /* Serif headings */
    h1, h2, h3 {{
        font-family: 'Cormorant Garamond', Georgia, serif !important;
        color: {CHARCOAL} !important;
        letter-spacing: 0.02em;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: #F2EFEA;
        border-right: 1px solid {STONE};
    }}

    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {{
        color: {CHARCOAL} !important;
    }}

    /* Metric cards: force readable text */
    div[data-testid="stMetric"] {{
        background-color: {SURFACE};
        border: 1px solid {STONE};
        border-radius: 6px;
        padding: 0.75rem 1rem;
    }}

    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] * {{
        color: {SLATE} !important;
    }}

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {{
        color: {CHARCOAL} !important;
    }}

    /* Tabs */
    button[data-baseweb="tab"] p {{
        color: {SLATE} !important;
    }}

    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {CHARCOAL} !important;
        font-weight: 600;
    }}

    /* Multiselect pills */
    span[data-baseweb="tag"] {{
        background-color: {CHARCOAL} !important;
        color: {OFF_WHITE} !important;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: {CHARCOAL};
        color: {OFF_WHITE};
        border: 1px solid {CHARCOAL};
        border-radius: 4px;
    }}

    .stButton > button:hover {{
        background-color: {MUTED_GOLD};
        border-color: {MUTED_GOLD};
        color: {OFF_WHITE};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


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


def _format_display_priority(row: pd.Series) -> str:
    """Hide priority score in the UI for suppressed rows while keeping raw data intact."""
    if row["recommended_action"] == "No contact (suppress)":
        return ""
    return f"{float(row['priority_score']):.1f}"


def main() -> None:
    actions_df = load_actions()
    tx_df = load_transactions()
    shares_df = load_category_shares()

    # Honest proxy-data banner.
    st.markdown(
        '<div class="brand-banner">'
        "Demo built on a public retail dataset (UCI Online Retail II) with simulated client attributes. "
        "Not real luxury data."
        "</div>",
        unsafe_allow_html=True,
    )

    st.title("Luxury Clienteling Assistant")
    st.caption("Advisor-facing weekly outreach prioritisation powered by RFM segmentation and explainable rules.")

    with st.expander("Data notes"):
        st.markdown(
            "- **Simulated fields:** `sim_advisor` (40 fictional advisors), `sim_last_contact_date`, "
            "`sim_client_tier` (derived from spend percentiles), and `sim_preferred_category` "
            "(keyword-mapped from product descriptions) are generated with fixed seed `42`.\n"
            "- **Hold dates are random:** Contact dates exist strictly to demonstrate the 14-day contact-fatigue Hold logic.\n"
            "- **Reseller outliers:** The top spenders show repeat wholesale/reseller patterns and are kept in the data honestly.\n"
            "- **Gross revenue:** Cancelled (`'C'`) invoices and negative quantities are excluded from positive purchase totals, "
            "so spend reflects gross purchases rather than net revenue after returns.\n"
            "- **Segment interpretation:** Clusters form a convenient partition along a continuum (silhouette around `0.34`), "
            "chosen for five distinct advisor playbooks."
        )

    # Sidebar controls.
    st.sidebar.header("Advisor Filters")
    advisors = sorted(actions_df["sim_advisor"].unique().tolist())
    selected_advisor = st.sidebar.selectbox("Advisor", advisors, index=0)

    available_segments = [s for s in SEGMENT_ORDER if s in actions_df["segment"].unique()]
    selected_segments = st.sidebar.multiselect(
        "Segments",
        options=available_segments,
        default=available_segments,
    )

    min_priority = st.sidebar.slider("Minimum priority score", min_value=0, max_value=100, value=0, step=1)
    show_hold = st.sidebar.toggle("Show Hold clients", value=True)

    st.sidebar.markdown("---")
    st.sidebar.caption("No action in this tool is a discount or promotion.")

    # Slice for chosen advisor.
    advisor_df = actions_df.loc[actions_df["sim_advisor"] == selected_advisor].copy()
    filtered_advisor = advisor_df.loc[
        advisor_df["segment"].isin(selected_segments) & (advisor_df["priority_score"] >= min_priority)
    ].copy()

    # Main brand-protection reminder.
    st.markdown(
        '<div class="protection-note">'
        "Brand protection: <strong>No action in this tool is a discount or promotion.</strong>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_calls, tab_detail, tab_segments = st.tabs(
        ["This week's call list", "Client detail", "Segments"]
    )

    # ------------------------------------------------------------------
    # TAB 1: THIS WEEK'S CALL LIST
    # ------------------------------------------------------------------
    with tab_calls:
        call_list = (
            filtered_advisor.loc[filtered_advisor["on_call_list"]]
            .sort_values("call_list_rank", ascending=True)
            .copy()
        )
        hold_clients = (
            filtered_advisor.loc[filtered_advisor["hold_flag"]]
            .sort_values("priority_score", ascending=False)
            .copy()
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Advisor Book Size", f"{len(advisor_df):,}")
        m2.metric("This Week's Call List", f"{len(call_list):,}")
        m3.metric("On 14-Day Hold", f"{len(hold_clients):,}")

        st.subheader(f"Call list — {selected_advisor}")
        if call_list.empty:
            st.info("No call-list clients match the current filters.")
        else:
            call_display = pd.DataFrame(
                {
                    "Rank": call_list["call_list_rank"].astype("Int64"),
                    "Client ID": call_list["Customer ID"],
                    "Segment": call_list["segment"],
                    "Priority": call_list.apply(_format_display_priority, axis=1),
                    "Badge": call_list["is_reconnect"].map(lambda x: "Reconnect" if x else ""),
                    "Action": call_list["recommended_action"],
                    "Reason": call_list["reason"],
                }
            )
            st.dataframe(call_display, use_container_width=True, hide_index=True)

            csv_bytes = call_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download call list as CSV",
                data=csv_bytes,
                file_name=f"call_list_{selected_advisor.lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )

        if show_hold:
            st.subheader("On hold (contacted within 14 days)")
            st.caption("These clients are paused for contact fatigue and do not use weekly call-list slots.")
            if hold_clients.empty:
                st.write("No clients on Hold match the current filters.")
            else:
                hold_display = pd.DataFrame(
                    {
                        "Client ID": hold_clients["Customer ID"],
                        "Segment": hold_clients["segment"],
                        "Priority": hold_clients.apply(_format_display_priority, axis=1),
                        "Status": "Hold",
                        "Days Since Contact": hold_clients["days_since_contact"].astype(int),
                        "Action": hold_clients["recommended_action"],
                        "Reason": hold_clients["reason"],
                    }
                )
                st.dataframe(hold_display, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: CLIENT DETAIL
    # ------------------------------------------------------------------
    with tab_detail:
        st.subheader("Client profile and purchase history")
        advisor_client_ids = advisor_df.sort_values(
            ["on_call_list", "priority_score"], ascending=[False, False]
        )["Customer ID"].tolist()
        all_ids = advisor_client_ids if advisor_client_ids else actions_df["Customer ID"].tolist()
        selected_id = st.selectbox("Select Client ID", options=all_ids, index=0)

        client_row = actions_df.loc[actions_df["Customer ID"] == selected_id].iloc[0]

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Recency", f"{int(client_row['recency'])} d")
        c2.metric("Frequency", f"{int(client_row['frequency'])}")
        c3.metric("Monetary", f"£{float(client_row['monetary']):,.0f}")
        c4.metric("Avg Order Value", f"£{float(client_row['avg_order_value']):,.0f}")
        c5.metric("Tenure", f"{int(client_row['tenure'])} d")
        display_prio = _format_display_priority(client_row)
        c6.metric("Priority", display_prio if display_prio else "Suppressed")

        st.markdown(f"**Segment:** {client_row['segment']}  |  **Simulated tier:** {client_row['sim_client_tier']}  |  **Status:** {client_row['fatigue_status']}")
        st.markdown(f"**Recommended action:** {client_row['recommended_action']}")
        st.markdown(f"**Why:** {client_row['reason']}")

        left_col, right_col = st.columns(2)

        with left_col:
            client_tx = tx_df.loc[tx_df["Customer ID"] == selected_id].copy()
            if not client_tx.empty:
                monthly = (
                    client_tx.set_index("InvoiceDate")["Revenue"]
                    .resample("ME")
                    .sum()
                    .reset_index()
                )
                fig_time = go.Figure()
                fig_time.add_trace(
                    go.Scatter(
                        x=monthly["InvoiceDate"],
                        y=monthly["Revenue"],
                        mode="lines+markers",
                        line=dict(color=CHARCOAL, width=2),
                        marker=dict(color=MUTED_GOLD, size=6),
                        name="Monthly spend",
                    )
                )
                fig_time.update_layout(
                    title="Purchase timeline (monthly spend)",
                    xaxis_title="",
                    yaxis_title="Spend (GBP)",
                    plot_bgcolor=SURFACE,
                    paper_bgcolor=OFF_WHITE,
                    font=dict(color=CHARCOAL),
                    height=340,
                    margin=dict(l=40, r=20, t=45, b=40),
                )
                st.plotly_chart(fig_time, use_container_width=True)
            else:
                st.info("No cleaned transactions found for this client.")

        with right_col:
            cat_row = shares_df.loc[shares_df["Customer ID"] == selected_id]
            if not cat_row.empty:
                share_cols = [c for c in shares_df.columns if c.startswith("share_")]
                cat_names = [c.replace("share_", "", 1) for c in share_cols]
                cat_vals = [float(cat_row.iloc[0][c]) * 100.0 for c in share_cols]
                cat_df = (
                    pd.DataFrame({"Category": cat_names, "Share (%)": cat_vals})
                    .sort_values("Share (%)", ascending=True)
                )
                fig_cat = go.Figure(
                    go.Bar(
                        x=cat_df["Share (%)"],
                        y=cat_df["Category"],
                        orientation="h",
                        marker_color=MUTED_GOLD,
                    )
                )
                fig_cat.update_layout(
                    title="Category spend shares (%)",
                    xaxis_title="Share of spend (%)",
                    yaxis_title="",
                    plot_bgcolor=SURFACE,
                    paper_bgcolor=OFF_WHITE,
                    font=dict(color=CHARCOAL),
                    height=340,
                    margin=dict(l=40, r=20, t=45, b=40),
                )
                st.plotly_chart(fig_cat, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: SEGMENTS
    # ------------------------------------------------------------------
    with tab_segments:
        st.subheader("Portfolio segment overview")
        total_clients = len(actions_df)
        total_rev = float(actions_df["monetary"].sum())

        seg_summary = (
            actions_df.groupby("segment", as_index=False)
            .agg(
                Size=("Customer ID", "count"),
                Revenue=("monetary", "sum"),
                Median_R=("recency", "median"),
                Median_F=("frequency", "median"),
                Median_M=("monetary", "median"),
            )
        )
        seg_summary["% of Clients"] = (seg_summary["Size"] / total_clients * 100).round(2)
        seg_summary["% of Revenue"] = (seg_summary["Revenue"] / total_rev * 100).round(2)

        order_map = {s: i for i, s in enumerate(SEGMENT_ORDER)}
        seg_summary["_ord"] = seg_summary["segment"].map(lambda s: order_map.get(s, 99))
        seg_summary = seg_summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

        display_seg = pd.DataFrame(
            {
                "Segment": seg_summary["segment"],
                "Size": seg_summary["Size"],
                "% of Clients": seg_summary["% of Clients"],
                "% of Revenue": seg_summary["% of Revenue"],
                "Median R (d)": seg_summary["Median_R"].round(1),
                "Median F": seg_summary["Median_F"].round(1),
                "Median M (£)": seg_summary["Median_M"].round(2),
            }
        )
        st.dataframe(display_seg, use_container_width=True, hide_index=True)

        fig_seg = go.Figure()
        fig_seg.add_trace(
            go.Bar(
                name="% of Clients",
                x=seg_summary["segment"],
                y=seg_summary["% of Clients"],
                marker_color="#9CA3AF",
            )
        )
        fig_seg.add_trace(
            go.Bar(
                name="% of Revenue",
                x=seg_summary["segment"],
                y=seg_summary["% of Revenue"],
                marker_color=MUTED_GOLD,
            )
        )
        fig_seg.update_layout(
            barmode="group",
            title="Share of clients vs. share of revenue",
            yaxis_title="Share (%)",
            plot_bgcolor=SURFACE,
            paper_bgcolor=OFF_WHITE,
            font=dict(color=CHARCOAL),
            height=380,
            margin=dict(l=40, r=20, t=45, b=40),
        )
        st.plotly_chart(fig_seg, use_container_width=True)

        st.subheader(f"Weekly call-list slots by segment — {selected_advisor}")
        advisor_call_list = advisor_df.loc[advisor_df["on_call_list"]]
        slot_counts = (
            advisor_call_list["segment"]
            .value_counts()
            .reindex(SEGMENT_ORDER, fill_value=0)
            .reset_index()
        )
        slot_counts.columns = ["Segment", "Slots Used"]
        st.dataframe(slot_counts, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
