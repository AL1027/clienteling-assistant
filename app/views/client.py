"""Client: a one-page profile with the recommended action, key numbers and history."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cl_data as data
import cl_ui as ui

advisor_df = data.advisor_frame()
actions = data.load_actions()

ui.page_head(
    "Client profile",
    "Everything an advisor needs before picking up the phone: who the client is, what to do, and why.",
)

ids = advisor_df.sort_values(["on_call_list", "priority_score"], ascending=[False, False])["Customer ID"].tolist()
if st.session_state.get("client_picker") not in ids:
    st.session_state.pop("client_picker", None)  # e.g. the advisor changed since the last visit
selected = st.selectbox("Find a client in this portfolio", ids, key="client_picker")

row = actions.loc[actions["Customer ID"] == selected].iloc[0]
seg_color = ui.SEGMENT_COLORS.get(row["segment"], ui.STONE)
priority = data.display_priority(row)

left, right = st.columns([5, 7], gap="large")

with left:
    ui.profile_panel(
        client_id=selected,
        segment=row["segment"],
        tier=row["sim_client_tier"],
        status=row["fatigue_status"],
        action=row["recommended_action"],
        reason=row["reason"],
        priority=priority,
    )

# ---------------------------------------------------------------- talking points (all computed)
shares = data.load_category_shares()
share_row = shares.loc[shares["Customer ID"] == selected]
points: list[str] = []
cat_df = None
if not share_row.empty:
    share_cols = [c for c in shares.columns if c.startswith("share_")]
    cat_df = pd.DataFrame(
        {"Category": [c.replace("share_", "", 1) for c in share_cols],
         "Share": [float(share_row.iloc[0][c]) * 100 for c in share_cols]}
    )
    mapped = cat_df.loc[cat_df["Category"] != "Other"]
    if not mapped.empty and mapped["Share"].max() > 0:
        top = mapped.sort_values("Share", ascending=False).iloc[0]
        points.append(f"Spends most on {top['Category']}: {top['Share']:.0f}% of their spend.")

last = pd.to_datetime(row["last_purchase"]).strftime("%d %b %Y")
points.append(
    f"{int(row['frequency'])} orders over {int(row['tenure'])} days. The most recent was {int(row['recency'])} days ago ({last})."
)
if int(row["frequency"]) >= 4 and pd.notna(row.get("typical_gap")):
    points.append(f"Usually orders about every {float(row['typical_gap']):.0f} days, so a long silence is meaningful.")
points.append(f"Belongs to the {row['segment']} segment, one of five advisor playbooks.")



with right:
    g_col, m_col = st.columns([4, 5], vertical_alignment="center")
    with g_col:
        if priority:
            st.plotly_chart(ui.priority_gauge(float(priority), seg_color), width="stretch")
            st.caption("Priority score, 0 to 100")
        else:
            ui.empty_state("Suppressed: no outreach planned, so no priority score is shown.")
    with m_col:
        ui.mini_grid(
            [
                ("Recency", f"{int(row['recency'])} d"),
                ("Orders", f"{int(row['frequency'])}"),
                ("Spend", f"£{float(row['monetary']):,.0f}"),
                ("Avg order", f"£{float(row['avg_order_value']):,.0f}"),
                ("Tenure", f"{int(row['tenure'])} d"),
                ("Last contact", f"{int(row['days_since_contact'])} d"),
            ]
        )
        st.caption("Contact dates are simulated and only demonstrate the hold logic.")

    st.markdown("### Talking points")
    ui.facts(points)

# ---------------------------------------------------------------- charts
tx = data.load_transactions()
client_tx = tx.loc[tx["Customer ID"] == selected]
c1, c2 = st.columns([7, 5], gap="large")
with c1:
    if client_tx.empty:
        st.info("No cleaned transactions found for this client.")
    else:
        monthly = client_tx.set_index("InvoiceDate")["Revenue"].resample("ME").sum().reset_index()
        fig = go.Figure(
            go.Scatter(
                x=monthly["InvoiceDate"], y=monthly["Revenue"], mode="lines+markers",
                line=dict(color=seg_color, width=2.5, shape="spline"), marker=dict(color=ui.GOLD, size=7),
                fill="tozeroy", fillcolor="rgba(91,42,86,0.10)", name="Monthly spend",
            )
        )
        fig.update_layout(title="Purchase timeline (monthly spend)", yaxis_title="Spend (GBP)")
        st.plotly_chart(ui.style_fig(fig), width="stretch")
with c2:
    if cat_df is not None and cat_df["Share"].sum() > 0:
        donut = go.Figure(
            go.Pie(
                labels=cat_df["Category"], values=cat_df["Share"], hole=0.62, sort=True,
                marker=dict(colors=[ui.PLUM, ui.TERRACOTTA, ui.GOLD, ui.SAGE, "#D9C7A3", ui.STONE, "#7A3A4F"]),
                textinfo="none",
            )
        )
        donut.update_layout(title="Where they spend")
        donut = ui.style_fig(donut)
        donut.update_layout(legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.0), margin=dict(l=0, r=0, t=78, b=10))
        st.plotly_chart(donut, width="stretch")
