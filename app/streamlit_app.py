"""Luxury Clienteling Assistant: Streamlit app.

Loads exclusively from precomputed files in data/processed/ using st.cache_data.
Look and feel lives in app/ui.py; this file is about the data and the advisor workflow.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui  # noqa: E402  (needs the sys.path line above)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEGMENT_ORDER = [
    "Top clients",
    "Lapsing clients",
    "Loyal regulars",
    "New and promising",
    "Dormant",
]
HOLD_CARD_LIMIT = 20

DEMO_NOTE = (
    "Demo built on a public retail dataset (UCI Online Retail II) with simulated client attributes. "
    "Not real luxury data."
)
BRAND_NOTE = "No action in this tool is a discount or promotion."

st.set_page_config(
    page_title="Luxury Clienteling Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()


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

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    ui.hero(
        "Luxury Clienteling Assistant",
        "Who to contact this week, and why. Built for the advisor who knows the client, "
        "powered by RFM segmentation and explainable rules.",
        eyebrow="Client relations",
    )
    st.markdown(
        ui.pill(DEMO_NOTE) + ui.pill(f"<strong>Brand protection:</strong> {BRAND_NOTE}", accent=True),
        unsafe_allow_html=True,
    )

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

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    st.sidebar.markdown(
        '<div class="side-brand">Advisor desk</div>'
        '<div class="side-sub">Filter this week\'s outreach</div>',
        unsafe_allow_html=True,
    )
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
    st.sidebar.caption(BRAND_NOTE)

    advisor_df = actions_df.loc[actions_df["sim_advisor"] == selected_advisor].copy()
    filtered_advisor = advisor_df.loc[
        advisor_df["segment"].isin(selected_segments) & (advisor_df["priority_score"] >= min_priority)
    ].copy()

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

        ui.kpi_row(
            [
                ("Advisor book", f"{len(advisor_df):,}", selected_advisor, ui.PLUM),
                ("This week's call list", f"{len(call_list):,}", "clients to contact", ui.TERRACOTTA),
                ("Reconnect calls", f"{int(call_list['is_reconnect'].sum()):,}", "valued clients gone quiet", ui.GOLD),
                ("On 14-day hold", f"{len(hold_clients):,}", "paused, no call slot used", ui.SAGE),
            ]
        )

        st.subheader(f"Call list: {selected_advisor}")
        if call_list.empty:
            st.info("No call-list clients match the current filters.")
        else:
            for _, r in call_list.iterrows():
                ui.client_card(
                    client_id=r["Customer ID"],
                    segment=r["segment"],
                    action=r["recommended_action"],
                    reason=r["reason"],
                    rank=int(r["call_list_rank"]),
                    priority=_format_display_priority(r),
                    reconnect=bool(r["is_reconnect"]),
                )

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
            with st.expander("Table view and export"):
                st.dataframe(call_display, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download call list as CSV",
                    data=call_display.to_csv(index=False).encode("utf-8"),
                    file_name=f"call_list_{selected_advisor.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )

        if show_hold:
            st.subheader("On hold (contacted within 14 days)")
            st.caption("These clients are paused for contact fatigue and do not use weekly call-list slots.")
            if hold_clients.empty:
                st.write("No clients on Hold match the current filters.")
            else:
                for _, r in hold_clients.head(HOLD_CARD_LIMIT).iterrows():
                    ui.client_card(
                        client_id=r["Customer ID"],
                        segment=r["segment"],
                        action=r["recommended_action"],
                        reason=r["reason"],
                        priority=_format_display_priority(r),
                        reconnect=bool(r["is_reconnect"]),
                        hold_days=int(r["days_since_contact"]),
                    )
                if len(hold_clients) > HOLD_CARD_LIMIT:
                    st.caption(
                        f"Showing the top {HOLD_CARD_LIMIT} of {len(hold_clients)} held clients by priority. "
                        "The full list is in the table below."
                    )
                    hold_display = pd.DataFrame(
                        {
                            "Client ID": hold_clients["Customer ID"],
                            "Segment": hold_clients["segment"],
                            "Priority": hold_clients.apply(_format_display_priority, axis=1),
                            "Days Since Contact": hold_clients["days_since_contact"].astype(int),
                            "Action": hold_clients["recommended_action"],
                        }
                    )
                    with st.expander("All held clients"):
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
        seg_color = ui.SEGMENT_COLORS.get(client_row["segment"], ui.STONE)
        display_prio = _format_display_priority(client_row)

        ui.client_card(
            client_id=selected_id,
            segment=client_row["segment"],
            action=client_row["recommended_action"],
            reason=client_row["reason"],
            priority=display_prio,
            reconnect=bool(client_row["is_reconnect"]),
            hold_days=int(client_row["days_since_contact"]) if bool(client_row["hold_flag"]) else None,
        )
        st.markdown(
            ui.pill(f"Simulated tier: {client_row['sim_client_tier']}")
            + ui.pill(f"Status: {client_row['fatigue_status']}")
            + ("" if display_prio else ui.pill("Suppressed: no outreach planned, so no priority score is shown")),
            unsafe_allow_html=True,
        )

        ui.kpi_row(
            [
                ("Recency", f"{int(client_row['recency'])} d", "since last purchase", seg_color),
                ("Frequency", f"{int(client_row['frequency'])}", "orders", seg_color),
                ("Monetary", f"£{float(client_row['monetary']):,.0f}", "gross spend", seg_color),
                ("Avg order", f"£{float(client_row['avg_order_value']):,.0f}", "per order", seg_color),
                ("Tenure", f"{int(client_row['tenure'])} d", "first to last order", seg_color),
                ("Priority", display_prio if display_prio else "Suppressed", "0 to 100", seg_color),
            ]
        )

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
                fig_time = go.Figure(
                    go.Scatter(
                        x=monthly["InvoiceDate"],
                        y=monthly["Revenue"],
                        mode="lines+markers",
                        line=dict(color=ui.PLUM, width=2.5, shape="spline"),
                        marker=dict(color=ui.GOLD, size=7),
                        fill="tozeroy",
                        fillcolor="rgba(91,42,86,0.10)",
                        name="Monthly spend",
                    )
                )
                fig_time.update_layout(title="Purchase timeline (monthly spend)", yaxis_title="Spend (GBP)")
                st.plotly_chart(ui.style_fig(fig_time), use_container_width=True)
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
                top_cat = cat_df["Share (%)"].max()
                bar_colors = [ui.PLUM if v == top_cat else "#D9C7A3" for v in cat_df["Share (%)"]]
                fig_cat = go.Figure(
                    go.Bar(
                        x=cat_df["Share (%)"],
                        y=cat_df["Category"],
                        orientation="h",
                        marker_color=bar_colors,
                    )
                )
                fig_cat.update_layout(title="Category spend shares (%)", xaxis_title="Share of spend (%)")
                st.plotly_chart(ui.style_fig(fig_cat), use_container_width=True)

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

        ui.segment_cards(
            [
                {
                    "name": r["segment"],
                    "clients": f"{int(r['Size']):,}",
                    "share_clients": f"{r['% of Clients']:.1f}%",
                    "share_revenue": f"{r['% of Revenue']:.1f}%",
                }
                for _, r in seg_summary.iterrows()
            ]
        )

        top_rows = seg_summary.loc[seg_summary["segment"] == "Top clients"]
        if not top_rows.empty:
            t = top_rows.iloc[0]
            ui.callout(
                f"<b>Luxury in one line:</b> {t['% of Clients']:.1f}% of clients bring {t['% of Revenue']:.1f}% of revenue. "
                "That is why this tool helps an advisor choose whom to call, instead of pushing a feed to everyone. "
                "(Figures come from a retail proxy dataset with many wholesale buyers, so treat them as a method demo.)"
            )

        fig_seg = go.Figure()
        fig_seg.add_trace(
            go.Bar(name="% of clients", x=seg_summary["segment"], y=seg_summary["% of Clients"], marker_color="#D9CDBD")
        )
        fig_seg.add_trace(
            go.Bar(
                name="% of revenue",
                x=seg_summary["segment"],
                y=seg_summary["% of Revenue"],
                marker_color=[ui.SEGMENT_COLORS.get(s, ui.STONE) for s in seg_summary["segment"]],
            )
        )
        fig_seg.update_layout(barmode="group", title="Share of clients vs. share of revenue", yaxis_title="Share (%)")
        st.plotly_chart(ui.style_fig(fig_seg, height=380), use_container_width=True)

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
        with st.expander("Full segment table"):
            st.dataframe(display_seg, use_container_width=True, hide_index=True)

        st.subheader(f"Weekly call-list slots by segment: {selected_advisor}")
        advisor_call_list = advisor_df.loc[advisor_df["on_call_list"]]
        slot_counts = (
            advisor_call_list["segment"]
            .value_counts()
            .reindex(SEGMENT_ORDER, fill_value=0)
            .reset_index()
        )
        slot_counts.columns = ["Segment", "Slots Used"]
        fig_slots = go.Figure(
            go.Bar(
                x=slot_counts["Slots Used"],
                y=slot_counts["Segment"],
                orientation="h",
                marker_color=[ui.SEGMENT_COLORS.get(s, ui.STONE) for s in slot_counts["Segment"]],
                text=slot_counts["Slots Used"],
                textposition="outside",
            )
        )
        fig_slots.update_layout(title="Slots used this week", xaxis_title="Clients on the call list")
        fig_slots.update_yaxes(autorange="reversed")
        st.plotly_chart(ui.style_fig(fig_slots, height=300), use_container_width=True)


if __name__ == "__main__":
    main()
