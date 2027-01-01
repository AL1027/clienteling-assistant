"""This week: the advisor's outreach, as a board of three playbooks or a ranked list."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import cl_data as data
import cl_ui as ui

advisor = data.selected_advisor()
advisor_df = data.advisor_frame()

ui.page_head(
    "This week's outreach",
    f"Who {advisor} should contact this week, and why. Every suggestion is explainable, "
    "and none of them is a discount.",
)

# ---------------------------------------------------------------- controls
c_view, c_filters, _ = st.columns([1.4, 1, 3], vertical_alignment="center")
with c_view:
    view = st.segmented_control("View", ["Board", "List"], default="Board", key="today_view", label_visibility="collapsed")
    view = view or "Board"
with c_filters:
    with st.popover("Filters", width="stretch"):
        segment_options = [s for s in data.SEGMENT_ORDER if s in data.load_actions()["segment"].unique()]
        selected_segments = st.multiselect("Segments", segment_options, default=segment_options, key="f_segments")
        min_priority = st.slider("Minimum priority score", 0, 100, 0, key="f_priority")
        show_hold = st.toggle("Show paused clients", value=True, key="f_hold")

filtered = advisor_df.loc[
    advisor_df["segment"].isin(selected_segments) & (advisor_df["priority_score"] >= min_priority)
].copy()
call_list = filtered.loc[filtered["on_call_list"]].sort_values("call_list_rank").copy()
hold_clients = filtered.loc[filtered["hold_flag"]].sort_values("priority_score", ascending=False).copy()

ui.stat_strip(
    [
        ("Advisor book", f"{len(advisor_df):,}", "clients in this portfolio", ui.PLUM),
        ("Call list", f"{len(call_list):,}", "clients to contact this week", ui.TERRACOTTA),
        ("Reconnect calls", f"{int(call_list['is_reconnect'].sum()):,}", "valued clients gone quiet", ui.GOLD),
        ("Paused", f"{len(hold_clients):,}", "contacted in the last 14 days", ui.SAGE),
    ]
)


def open_button(client_id: str, key: str) -> None:
    if st.button("Open client", key=key):
        st.session_state["client_picker"] = client_id
        st.switch_page("views/client.py")


def render_ticket(r: pd.Series, key_prefix: str, clamp: bool = True) -> None:
    ui.ticket(
        client_id=r["Customer ID"],
        segment=r["segment"],
        action=r["recommended_action"],
        reason=r["reason"],
        rank=int(r["call_list_rank"]),
        priority=data.display_priority(r),
        reconnect=bool(r["is_reconnect"]),
        clamp=clamp,
    )
    open_button(r["Customer ID"], f"{key_prefix}_{r['Customer ID']}")


# ---------------------------------------------------------------- call list
if call_list.empty:
    ui.empty_state("No call-list clients match the current filters.")
elif view == "Board":
    call_list["playbook"] = call_list["recommended_action"].map(data.playbook_of)
    active = [n for n in data.PLAYBOOKS if (call_list["playbook"] == n).any()]
    cols = st.columns(len(active))
    for col, name in zip(cols, active):
        group = call_list.loc[call_list["playbook"] == name]
        with col:
            ui.column_header(name, len(group), data.PLAYBOOK_HINT[name], ui.PLAYBOOK_COLORS[name])
            for _, r in group.iterrows():
                render_ticket(r, "board")
    idle = [n for n in data.PLAYBOOKS if n not in active]
    if idle:
        st.caption("No clients in: " + ", ".join(idle) + ".")
else:
    for _, r in call_list.iterrows():
        render_ticket(r, "list", clamp=False)

if not call_list.empty:
    export = pd.DataFrame(
        {
            "Rank": call_list["call_list_rank"].astype("Int64"),
            "Client ID": call_list["Customer ID"],
            "Segment": call_list["segment"],
            "Priority": call_list.apply(data.display_priority, axis=1),
            "Badge": call_list["is_reconnect"].map(lambda x: "Reconnect" if x else ""),
            "Action": call_list["recommended_action"],
            "Reason": call_list["reason"],
        }
    )
    st.download_button(
        "Download call list as CSV",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name=f"call_list_{advisor.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        type="primary",
    )

# ---------------------------------------------------------------- paused clients
if show_hold:
    st.markdown("&nbsp;")
    with st.expander(f"Paused for contact fatigue ({len(hold_clients)})"):
        st.caption("Contacted within the last 14 days. They stay visible, but they do not use a call slot.")
        if hold_clients.empty:
            st.write("No paused clients match the current filters.")
        else:
            shown = hold_clients.head(9)
            for start in range(0, len(shown), 3):
                row_cols = st.columns(3)
                for col, (_, r) in zip(row_cols, shown.iloc[start : start + 3].iterrows()):
                    with col:
                        ui.ticket(
                            client_id=r["Customer ID"],
                            segment=r["segment"],
                            action=r["recommended_action"],
                            reason=r["reason"],
                            priority=data.display_priority(r),
                            reconnect=bool(r["is_reconnect"]),
                            hold_days=int(r["days_since_contact"]),
                        )
            if len(hold_clients) > len(shown):
                st.caption(f"Showing the top {len(shown)} of {len(hold_clients)} by priority. Full list below.")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Client ID": hold_clients["Customer ID"],
                            "Segment": hold_clients["segment"],
                            "Priority": hold_clients.apply(data.display_priority, axis=1),
                            "Days since contact": hold_clients["days_since_contact"].astype(int),
                            "Action": hold_clients["recommended_action"],
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
