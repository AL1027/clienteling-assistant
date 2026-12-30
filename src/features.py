"""Phase 2: RFM Feature Engineering.

Computes per-client behavioural features from cleaned transactions:
  - recency: days from the client's last purchase to the snapshot date (>= 1)
  - frequency: number of distinct invoices (>= 1)
  - monetary: total gross purchase revenue (GBP)
  - avg_order_value: monetary / frequency
  - tenure: days between first and last purchase (>= 0)

Also merges the clearly labelled `sim_*` enrichment fields from Phase 1.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"

CHARCOAL = "#1F2421"
MUTED_GOLD = "#A68A56"
SLATE = "#6B7280"
LIGHT_GRID = "#E5E7EB"
CREAM_BG = "#FAF9F6"


def compute_rfm(transactions_df: pd.DataFrame, sim_clients_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Aggregate cleaned transactions into one RFM row per client.

    Snapshot date is set to the day after the last transaction so every client's
    recency is at least 1 day (avoids zero-day edge cases for reporting and logs).
    """
    df = transactions_df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    snapshot_date = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    rfm = df.groupby("Customer ID", as_index=False).agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
    )

    # Normalize timestamps before subtracting so partial-day hours don't create 0-day recency.
    rfm["recency"] = (snapshot_date - rfm["last_purchase"].dt.normalize()).dt.days.astype(int)
    rfm["tenure"] = (rfm["last_purchase"].dt.normalize() - rfm["first_purchase"].dt.normalize()).dt.days.astype(int)
    rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"]

    # Round currency columns cleanly for downstream readability.
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm["avg_order_value"] = rfm["avg_order_value"].round(2)

    if sim_clients_df is not None:
        sim = sim_clients_df.copy()
        sim["Customer ID"] = sim["Customer ID"].astype(str)
        rfm["Customer ID"] = rfm["Customer ID"].astype(str)
        rfm = rfm.merge(sim, on="Customer ID", how="left")

    # Sanity assertions — fail fast if any core invariant is broken.
    assert rfm["Customer ID"].is_unique, "Expected exactly one row per Customer ID."
    assert (rfm["recency"] >= 1).all(), "Found client(s) with recency < 1 day."
    assert (rfm["frequency"] >= 1).all(), "Found client(s) with frequency < 1."
    assert (rfm["monetary"] > 0).all(), "Found client(s) with monetary <= 0."
    assert (rfm["tenure"] >= 0).all(), "Found client(s) with negative tenure."
    assert not rfm[["recency", "frequency", "monetary", "avg_order_value", "tenure"]].isna().any().any(), (
        "Unexpected NaN values in core RFM features."
    )

    return rfm, snapshot_date


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(CREAM_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_rfm_distributions(rfm_df: pd.DataFrame, assets_dir: Path = ASSETS_DIR) -> None:
    """Plot raw (top row) vs. log1p-transformed (bottom row) R, F, M distributions."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = CREAM_BG

    specs = [
        ("recency", "Recency (days since last purchase)", "log1p(Recency)"),
        ("frequency", "Frequency (distinct invoices)", "log1p(Frequency)"),
        ("monetary", "Monetary (total spend, GBP)", "log1p(Monetary)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for col_idx, (col, raw_label, log_label) in enumerate(specs):
        values = rfm_df[col]
        log_values = np.log1p(values)

        ax_raw = axes[0, col_idx]
        ax_raw.hist(values, bins=40, color=CHARCOAL, alpha=0.85, edgecolor="white")
        _style_axis(ax_raw)
        ax_raw.set_title(f"Raw {col.capitalize()} (skew={values.skew():.2f})", fontsize=10.5, fontweight="bold", color=CHARCOAL)
        ax_raw.set_xlabel(raw_label, fontsize=9, color=SLATE)
        if col_idx == 0:
            ax_raw.set_ylabel("Clients", fontsize=9, color=SLATE)

        ax_log = axes[1, col_idx]
        ax_log.hist(log_values, bins=40, color=MUTED_GOLD, alpha=0.88, edgecolor="white")
        _style_axis(ax_log)
        ax_log.set_title(f"log1p {col.capitalize()} (skew={log_values.skew():.2f})", fontsize=10.5, fontweight="bold", color=CHARCOAL)
        ax_log.set_xlabel(log_label, fontsize=9, color=SLATE)
        if col_idx == 0:
            ax_log.set_ylabel("Clients", fontsize=9, color=SLATE)

    fig.suptitle("RFM Distributions: Raw (Skewed) vs. log1p Transformed", fontsize=13.5, fontweight="bold", color=CHARCOAL, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(assets_dir / "05_rfm_distributions.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Run Phase 2 end-to-end using Phase 1 processed files."""
    tx_path = PROCESSED_DIR / "transactions_clean.parquet"
    sim_path = PROCESSED_DIR / "simulated_clients.csv"

    transactions_df = pd.read_parquet(tx_path)
    sim_clients_df = pd.read_csv(sim_path) if sim_path.exists() else None

    rfm_df, snapshot_date = compute_rfm(transactions_df, sim_clients_df)
    out_path = PROCESSED_DIR / "clients_rfm.csv"
    rfm_df.to_csv(out_path, index=False)

    plot_rfm_distributions(rfm_df, assets_dir=ASSETS_DIR)

    cols = ["recency", "frequency", "monetary", "avg_order_value", "tenure"]
    summary = rfm_df[cols].describe(percentiles=[0.25, 0.5, 0.75, 0.95]).T
    summary["skew"] = rfm_df[cols].skew()

    print(f"Snapshot date: {snapshot_date.date()}")
    print(f"Total clients: {len(rfm_df):,}")
    print(f"Min recency:   {int(rfm_df['recency'].min())} day(s)  [PASS >= 1]")
    print(f"Min frequency: {int(rfm_df['frequency'].min())} invoice(s) [PASS >= 1]")
    print(f"One-time buyers (frequency == 1): {int((rfm_df['frequency'] == 1).sum()):,} ({(rfm_df['frequency'] == 1).mean() * 100:.1f}%)")
    print("\n=== RFM SUMMARY QUANTILES & SKEW ===")
    print(summary[["min", "25%", "50%", "75%", "95%", "max", "mean", "skew"]].round(2).to_string())

    print("\n=== LOG1P SKEW COMPARISON ===")
    for col in ["recency", "frequency", "monetary"]:
        print(f"  {col:<10} raw skew = {rfm_df[col].skew():>6.2f}  |  log1p skew = {np.log1p(rfm_df[col]).skew():>6.2f}")

    print(f"\nSaved RFM table to: {out_path}")
    print(f"Saved chart to:     {ASSETS_DIR / '05_rfm_distributions.png'}")


if __name__ == "__main__":
    main()
