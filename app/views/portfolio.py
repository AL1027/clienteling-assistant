"""Portfolio: how the client base splits into segments, and how revenue concentrates."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cl_data as data
import cl_ui as ui

actions = data.load_actions()
advisor = data.selected_advisor()
advisor_df = data.advisor_frame()

ui.page_head(
    "Portfolio",
    "Five segments, five playbooks. A small share of clients carries most of the revenue, "
    "which is why this tool helps an advisor choose whom to call.",
)

total_clients = len(actions)
total_rev = float(actions["monetary"].sum())
seg = (
    actions.groupby("segment", as_index=False)
    .agg(Size=("Customer ID", "count"), Revenue=("monetary", "sum"),
         Median_R=("recency", "median"), Median_F=("frequency", "median"), Median_M=("monetary", "median"))
)
seg["pct_clients"] = seg["Size"] / total_clients * 100
seg["pct_revenue"] = seg["Revenue"] / total_rev * 100
seg["_o"] = seg["segment"].map({s: i for i, s in enumerate(data.SEGMENT_ORDER)}).fillna(99)
seg = seg.sort_values("_o").drop(columns="_o").reset_index(drop=True)

ui.segment_cards(
    [
        {"name": r["segment"], "clients": f"{int(r['Size']):,}",
         "share_clients": f"{r['pct_clients']:.1f}%", "share_revenue": f"{r['pct_revenue']:.1f}%"}
        for _, r in seg.iterrows()
    ]
)

top = seg.loc[seg["segment"] == "Top clients"]
if not top.empty:
    t = top.iloc[0]
    ui.callout(
        f"<b>Luxury in one line:</b> {t['pct_clients']:.1f}% of clients bring {t['pct_revenue']:.1f}% of revenue. "
        "These figures come from a retail proxy dataset with many wholesale buyers, so treat them as a method demo."
    )

left, right = st.columns(2, gap="large")
with left:
    tree = go.Figure(
        go.Treemap(
            labels=seg["segment"], parents=[""] * len(seg), values=seg["Revenue"],
            marker=dict(colors=[ui.SEGMENT_COLORS.get(s, ui.STONE) for s in seg["segment"]]),
            textinfo="label+percent root", textfont=dict(family="DM Sans, sans-serif", size=15),
            hovertemplate="%{label}<br>£%{value:,.0f}<extra></extra>",
        )
    )
    tree.update_layout(title="Where the revenue sits")
    tree = ui.style_fig(tree, height=400)
    tree.update_layout(margin=dict(l=0, r=0, t=78, b=0))
    st.plotly_chart(tree, width="stretch")

with right:
    scatter = go.Figure()
    for name in data.SEGMENT_ORDER:
        sub = actions.loc[actions["segment"] == name]
        if sub.empty:
            continue
        scatter.add_trace(
            go.Scattergl(
                x=sub["recency"], y=sub["monetary"], mode="markers", name=name,
                marker=dict(color=ui.SEGMENT_COLORS.get(name, ui.STONE), size=6, opacity=0.55),
                text=sub["Customer ID"], hovertemplate="Client %{text}<br>%{x} days, £%{y:,.0f}<extra></extra>",
            )
        )
    scatter.update_layout(title="Every client: recency against spend", xaxis_title="Days since last purchase", yaxis_title="Spend (GBP, log scale)")
    scatter.update_yaxes(type="log")
    scatter = ui.style_fig(scatter, height=400)
    scatter.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0))
    st.plotly_chart(scatter, width="stretch")

st.markdown(f"### Call-list slots this week: {advisor}")
slots = (
    advisor_df.loc[advisor_df["on_call_list"], "segment"].value_counts().reindex(data.SEGMENT_ORDER, fill_value=0)
)
fig = go.Figure(
    go.Bar(
        x=slots.values, y=slots.index, orientation="h",
        marker_color=[ui.SEGMENT_COLORS.get(s, ui.STONE) for s in slots.index],
        text=slots.values, textposition="outside",
    )
)
fig.update_layout(xaxis_title="Clients on the call list")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(ui.style_fig(fig, height=280).update_layout(margin=dict(l=10, r=10, t=10, b=10)), width="stretch")

with st.expander("Full segment table"):
    st.dataframe(
        pd.DataFrame(
            {
                "Segment": seg["segment"], "Size": seg["Size"],
                "% of clients": seg["pct_clients"].round(2), "% of revenue": seg["pct_revenue"].round(2),
                "Median R (d)": seg["Median_R"].round(1), "Median F": seg["Median_F"].round(1),
                "Median M (£)": seg["Median_M"].round(2),
            }
        ),
        width="stretch", hide_index=True,
    )
