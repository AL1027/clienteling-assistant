"""How it works: plain-language method and honest limits."""

from __future__ import annotations

import sys

import streamlit as st

import cl_data as data
import cl_ui as ui

ui.page_head(
    "How it works",
    "A short, honest guide to what this tool does, how it decides, and what it cannot tell you.",
)

st.markdown("### From purchases to a call list")
ui.steps(
    [
        ("Clean the purchases", "Duplicates, missing client IDs, cancellations and non-product lines are removed and counted."),
        ("Describe each client", "Recency (days since last order), frequency (orders) and monetary value (spend) for every client."),
        ("Group into five segments", "KMeans on the log-scaled values, then labelled by rules on the segment averages."),
        ("Choose an action", "Each segment has a playbook. Rules adjust it, for example a personal call when a regular client goes quiet."),
        ("Respect the advisor", "Clients contacted in the last 14 days are paused, and each advisor gets a weekly call cap."),
    ]
)

weights_line = ""
try:
    sys.path.insert(0, str(data.PROJECT_ROOT))
    from src.actions import PRIORITY_WEIGHTS  # noqa: E402

    parts = [f"{int(w * 100)}% {k.replace('_pct', '').replace('_', ' ')}" for k, w in PRIORITY_WEIGHTS.items()]
    weights_line = "Priority score (0 to 100) blends: " + ", ".join(parts) + "."
except Exception:  # the explainer still works without the live weights
    weights_line = "Priority score (0 to 100) blends client value, loyalty, recency risk and segment."

st.markdown("### Priority, in one line")
ui.callout(weights_line)

st.markdown("### Data notes and limits")
st.markdown(
    "- **Simulated fields:** `sim_advisor` (40 fictional advisors), `sim_last_contact_date`, "
    "`sim_client_tier` (derived from spend percentiles) and `sim_preferred_category` (keyword-mapped from product descriptions) "
    "are generated with fixed seed `42`.\n"
    "- **Hold dates are random:** contact dates exist strictly to demonstrate the 14-day contact-fatigue logic.\n"
    "- **Reseller outliers:** the top spenders show repeat wholesale patterns and are kept in the data honestly.\n"
    "- **Gross revenue:** cancelled invoices and negative quantities are excluded, so spend is gross of returns.\n"
    "- **Segments are a convenient partition:** the clusters sit on a continuum (silhouette around `0.34`), "
    "chosen for five distinct advisor playbooks.\n"
    "- **Not luxury data:** this is a public retail dataset used to show the method. With real client data "
    "(CRM history, boutique visits, preferences, consent) the rules and thresholds would be re-tuned."
)
