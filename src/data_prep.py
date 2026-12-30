"""Phase 1: Data loading, cleaning, simulated luxury enrichment, and EDA.

Uses the UCI Online Retail II dataset (UK online gift retailer, Dec 2009 - Dec 2011)
as a proxy dataset for RFM/CLV mechanics. It is NOT real luxury transaction data.

Cancellation rule (agreed in planning):
    Invoices starting with "C" and rows with negative quantities are excluded from
    positive purchase totals. Their exact row count, monetary value, and share of
    transactions are logged separately in the cleaning audit table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed seed so every simulated attribute is 100% reproducible.
RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"

# Non-product StockCodes found in UCI Online Retail II (fees, adjustments, postage).
NON_PRODUCT_CODES = {
    "POST",
    "D",
    "M",
    "DOT",
    "CRUK",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "PADS",
    "C2",
    "S",
    "B",
}

# Keywords in product descriptions that signal non-merchandise adjustments.
NON_PRODUCT_DESC_KEYWORDS = (
    "POSTAGE",
    "MANUAL",
    "BANK CHARGES",
    "ADJUST",
    "DISCOUNT",
    "DOTCOM",
    "CARRIAGE",
    "COMMISSION",
    "SAMPLES",
    "DAMAGED",
    "LOST",
    "CRUSHED",
    "WRONG",
    "CHECK",
)

# Five fictional luxury client advisors for the simulated enrichment layer.
SIM_ADVISORS = [
    "Claire Moreau",
    "Elena Rossi",
    "Julian Vance",
    "Amara Okafor",
    "Kenji Takahashi",
]

# Expanded keyword map to derive luxury-style product categories from descriptions.
# "Classic Objects" is kept separate from the true unmapped "Other" bucket.
CATEGORY_KEYWORDS = {
    "Home Fragrance & Candles": (
        "CANDLE", "INCENSE", "LANTERN", "T-LIGHT", "TEALIGHT", "BURNER", "HOLDER", "NIGHTLIGHT", "SCENT", "DIFFUSER",
    ),
    "Tableware & Dining": (
        "MUG", "CUP", "PLATE", "BOWL", "TEAPOT", "CAKE", "GLASS", "NAPKIN", "CUTLERY", "JAR",
        "BOTTLE", "SAUCER", "TRAY", "COASTER", "SPOON", "FORK", "KNIFE", "DISH", "JUG", "CREAM", "COOKIE", "BISCUIT",
    ),
    "Bags & Small Goods": (
        "BAG", "TOTE", "PURSE", "POUCH", "WALLET", "LUGGAGE", "SHOPPER", "SATCHEL", "KEYRING", "UMBRELLA",
        "SCARF", "NECKLACE", "BRACELET", "RING", "EARRING", "CHARM", "MIRROR", "COMPACT", "COSMETIC",
    ),
    "Seasonal & Ornaments": (
        "CHRISTMAS", "XMAS", "ORNAMENT", "WREATH", "TREE", "STAR", "HEART", "HANGING", "DECORATION",
        "EASTER", "HALLOWEEN", "ADVENT", "BAUBLE", "GARLAND", "FAIRY", "ANGEL", "REINDEER",
    ),
    "Gifts & Stationery": (
        "CARD", "WRAP", "RIBBON", "NOTEBOOK", "PEN", "PENCIL", "GIFT", "BOX", "SIGN", "FRAME",
        "BOOK", "DIARY", "PAPER", "TAG", "STICKER", "TAPE", "JOURNAL", "ALBUM", "CALENDAR", "MAGNET", "POSTCARD",
    ),
    "Classic Objects": (
        "CLOCK", "VASE", "LAMP", "TIN", "BELL", "STAND", "CUSHION", "THROW", "BLANKET", "RUG",
        "BASKET", "HOOK", "KNOB", "DRAWER", "DOORSTOP", "BIRD", "HOUSE", "FLOWER", "ROSE", "VINTAGE", "RETRO", "METAL", "WOODEN",
    ),
}

# Restrained luxury palette for matplotlib charts.
CHARCOAL = "#1F2421"
MUTED_GOLD = "#A68A56"
SLATE = "#6B7280"
LIGHT_GRID = "#E5E7EB"
CREAM_BG = "#FAF9F6"


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load both yearly sheets of Online Retail II and combine them."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Download 'online_retail_II.xlsx' from "
            "https://archive.ics.uci.edu/dataset/502/online+retail+ii "
            "and place it in data/raw/."
        )

    sheets = pd.read_excel(path, sheet_name=["Year 2009-2010", "Year 2010-2011"], engine="openpyxl")
    df = pd.concat(sheets.values(), ignore_index=True)

    # Standardize column names (strip accidental whitespace).
    df.columns = [str(col).strip() for col in df.columns]
    # Compute gross line value before filtering so audit steps can report revenue share.
    df["Revenue"] = df["Quantity"] * df["Price"]
    return df


def _audit_entry(
    step: str,
    before_df: pd.DataFrame,
    removed_mask: pd.Series,
    total_raw_rows: int,
    note: str,
) -> dict:
    """Build one row of the cleaning audit table with counts and monetary impact."""
    removed_df = before_df.loc[removed_mask]
    rows_removed = int(removed_mask.sum())
    revenue_affected = float(removed_df["Revenue"].sum())
    pct_of_raw = (rows_removed / total_raw_rows) * 100 if total_raw_rows else 0.0
    return {
        "Step": step,
        "Rows Removed": rows_removed,
        "% of Raw Rows": round(pct_of_raw, 2),
        "Revenue Value (GBP)": round(revenue_affected, 2),
        "Rows Remaining": int(len(before_df) - rows_removed),
        "Note": note,
    }


def clean_transactions(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean raw transactions and return (clean_df, audit_df).

    Every rule removes invalid or non-purchase rows while keeping a full record
    of how many rows and how much revenue were affected at each step.
    """
    df = raw_df.copy()
    total_raw_rows = len(df)
    total_raw_rev = float(df["Revenue"].sum())
    audit_rows = [
        {
            "Step": "0. Raw combined dataset (both sheets)",
            "Rows Removed": 0,
            "% of Raw Rows": 0.0,
            "Revenue Value (GBP)": round(total_raw_rev, 2),
            "Rows Remaining": total_raw_rows,
            "Note": "Year 2009-2010 + Year 2010-2011",
        }
    ]

    # Normalize key text fields once for consistent matching.
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # 1. Exact duplicate rows (export artifacts inflate frequency & spend).
    dup_mask = df.duplicated(keep="first")
    audit_rows.append(
        _audit_entry("1. Exact duplicate rows", df, dup_mask, total_raw_rows, "Keep first occurrence")
    )
    df = df.loc[~dup_mask].copy()

    # 2. Missing Customer ID (cannot attribute anonymous orders to a client for RFM).
    missing_cust_mask = df["Customer ID"].isna()
    missing_cust_rev = float(df.loc[missing_cust_mask, "Revenue"].sum())
    pct_rev_missing = (missing_cust_rev / total_raw_rev) * 100 if total_raw_rev else 0.0
    audit_rows.append(
        _audit_entry(
            "2. Missing Customer ID",
            df,
            missing_cust_mask,
            total_raw_rows,
            f"{pct_rev_missing:.2f}% of raw net revenue",
        )
    )
    df = df.loc[~missing_cust_mask].copy()
    df["Customer ID"] = df["Customer ID"].astype("int64").astype(str)

    # 3. Cancellations & negative quantities (excluded from positive purchase totals).
    cancel_mask = df["Invoice"].str.startswith("C", na=False) | (df["Quantity"] < 0)
    audit_rows.append(
        _audit_entry(
            "3. Cancellations ('C' invoices / qty < 0)",
            df,
            cancel_mask,
            total_raw_rows,
            "Excluded & logged per rule",
        )
    )
    df = df.loc[~cancel_mask].copy()

    # 4. Non-product StockCodes and adjustment descriptions.
    desc_upper = df["Description"].str.upper()
    non_prod_mask = df["StockCode"].isin(NON_PRODUCT_CODES) | desc_upper.apply(
        lambda text: any(kw in text for kw in NON_PRODUCT_DESC_KEYWORDS)
    )
    # Also drop test/adjustment codes starting with "TEST".
    non_prod_mask = non_prod_mask | df["StockCode"].str.startswith("TEST", na=False)
    audit_rows.append(
        _audit_entry(
            "4. Non-product rows (postage/fees/adjustments)",
            df,
            non_prod_mask,
            total_raw_rows,
            "Postage, manual, bank charges, etc.",
        )
    )
    df = df.loc[~non_prod_mask].copy()

    # 5. Non-positive Price, zero Quantity, or missing InvoiceDate.
    bad_value_mask = (df["Price"] <= 0) | (df["Quantity"] <= 0) | df["InvoiceDate"].isna()
    audit_rows.append(
        _audit_entry(
            "5. Non-positive price/qty or invalid date",
            df,
            bad_value_mask,
            total_raw_rows,
            "Free/error lines removed",
        )
    )
    df = df.loc[~bad_value_mask].copy()

    # Final Revenue column after cleaning.
    df["Revenue"] = df["Quantity"] * df["Price"]
    audit_rows.append(
        {
            "Step": "FINAL. Clean purchase rows",
            "Rows Removed": total_raw_rows - len(df),
            "% of Raw Rows": round(((total_raw_rows - len(df)) / total_raw_rows) * 100, 2),
            "Revenue Value (GBP)": round(float(df["Revenue"].sum()), 2),
            "Rows Remaining": len(df),
            "Note": f"{df['Customer ID'].nunique():,} unique clients",
        }
    )

    audit_df = pd.DataFrame(audit_rows)
    return df, audit_df


def map_category(description: str) -> str:
    """Assign a luxury-style category from product description keywords.

    Unmatched descriptions fall into a true "Other" bucket so we can measure
    coverage honestly.
    """
    upper_desc = str(description).upper()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in upper_desc for kw in keywords):
            return category
    return "Other"


def build_category_spend_shares(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Build a client x category table of spend shares (rows sum to 1.0).

    Saved for Phase 4 so cross-category discovery can recommend categories
    a client has never purchased before.
    """
    df = clean_df.copy()
    if "sim_category" not in df.columns:
        df["sim_category"] = df["Description"].map(map_category)

    pivot = df.pivot_table(
        index="Customer ID",
        columns="sim_category",
        values="Revenue",
        aggfunc="sum",
        fill_value=0.0,
    )
    row_totals = pivot.sum(axis=1).replace(0, np.nan)
    shares = pivot.div(row_totals, axis=0).fillna(0.0).round(4)
    shares.columns = [f"share_{col}" for col in shares.columns]
    return shares.reset_index()


def build_simulated_enrichment(clean_df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create the clearly labelled `sim_*` client enrichment table.

    Fields:
      - sim_client_tier: deterministic from total spend percentiles (NOT random).
      - sim_advisor: random assignment from 5 fictional luxury advisors.
      - sim_last_contact_date: random plausible date within 1–120 days before snapshot.
      - sim_preferred_category: client's highest-spend mapped category.
    """
    rng = np.random.default_rng(seed)
    snapshot_date = clean_df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    df = clean_df.copy()
    df["sim_category"] = df["Description"].map(map_category)

    # Spend per client drives tier deterministically so VIPs are always top spenders.
    spend_by_client = df.groupby("Customer ID", as_index=False)["Revenue"].sum()
    spend_by_client = spend_by_client.rename(columns={"Revenue": "total_spend"})
    spend_pct = spend_by_client["total_spend"].rank(pct=True)

    spend_by_client["sim_client_tier"] = np.select(
        [spend_pct >= 0.95, spend_pct >= 0.80, spend_pct >= 0.50],
        ["VIC (Top 5%)", "High Value (Top 20%)", "Core Client"],
        default="Developing Client",
    )

    # Preferred category = category where the client spent the most.
    cat_spend = (
        df.groupby(["Customer ID", "sim_category"], as_index=False)["Revenue"]
        .sum()
        .sort_values(["Customer ID", "Revenue"], ascending=[True, False])
        .drop_duplicates(subset=["Customer ID"], keep="first")
        .rename(columns={"sim_category": "sim_preferred_category"})
    )

    clients = spend_by_client[["Customer ID", "sim_client_tier"]].merge(
        cat_spend[["Customer ID", "sim_preferred_category"]], on="Customer ID", how="left"
    )

    # Assign one of 5 fictional advisors uniformly at random.
    clients["sim_advisor"] = rng.choice(SIM_ADVISORS, size=len(clients))

    # Plausible last advisor contact date: 1 to 120 days before snapshot.
    # ~12% fall inside the 14-day contact-fatigue window.
    days_ago = rng.integers(1, 121, size=len(clients))
    clients["sim_last_contact_date"] = snapshot_date - pd.to_timedelta(days_ago, unit="D")

    return clients


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean, restrained styling consistent with a luxury presentation."""
    ax.set_facecolor(CREAM_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def generate_eda_charts(clean_df: pd.DataFrame, assets_dir: Path = ASSETS_DIR) -> dict:
    """Generate and save the 4 Phase 1 EDA charts; return key computed metrics."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = CREAM_BG
    plt.rcParams["font.family"] = "sans-serif"

    # 1. Revenue over time (monthly)
    monthly = (
        clean_df.set_index("InvoiceDate")["Revenue"]
        .resample("ME")
        .sum()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly["InvoiceDate"], monthly["Revenue"] / 1e6, color=CHARCOAL, linewidth=2.2, marker="o", markersize=4)
    ax.fill_between(monthly["InvoiceDate"], monthly["Revenue"] / 1e6, color=MUTED_GOLD, alpha=0.18)
    _style_axis(ax)
    ax.set_title("Monthly Revenue (Proxy Dataset: Online Retail II)", fontsize=13, fontweight="bold", color=CHARCOAL, pad=12)
    ax.set_ylabel("Revenue (£ Millions)", color=SLATE)
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(assets_dir / "01_revenue_over_time.png", dpi=150)
    plt.close(fig)

    # 2. Revenue by country (top 10)
    country_rev = (
        clean_df.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    uk_share_pct = float(country_rev.get("United Kingdom", 0.0) / country_rev.sum() * 100)
    top10 = country_rev.head(10).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [MUTED_GOLD if c == "United Kingdom" else CHARCOAL for c in top10.index]
    ax.barh(top10.index, top10.values / 1e6, color=colors, height=0.65)
    _style_axis(ax)
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Top 10 Countries by Revenue (UK = {uk_share_pct:.1f}%)", fontsize=13, fontweight="bold", color=CHARCOAL, pad=12)
    ax.set_xlabel("Revenue (£ Millions)", color=SLATE)
    fig.tight_layout()
    fig.savefig(assets_dir / "02_revenue_by_country.png", dpi=150)
    plt.close(fig)

    # 3. Distribution of spend per client (showing heavy right-skew)
    client_spend = clean_df.groupby("Customer ID")["Revenue"].sum().sort_values(ascending=False)
    p95 = float(client_spend.quantile(0.95))
    median_spend = float(client_spend.median())
    mean_spend = float(client_spend.mean())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # Left: clipped to 95th percentile so the bulk of clients is readable.
    axes[0].hist(client_spend[client_spend <= p95], bins=40, color=CHARCOAL, alpha=0.85, edgecolor="white")
    axes[0].axvline(median_spend, color=MUTED_GOLD, linestyle="--", linewidth=1.8, label=f"Median: £{median_spend:,.0f}")
    axes[0].axvline(mean_spend, color="#9CA3AF", linestyle=":", linewidth=1.8, label=f"Mean: £{mean_spend:,.0f}")
    _style_axis(axes[0])
    axes[0].set_title("Client Spend (Up to 95th Percentile)", fontsize=11, fontweight="bold", color=CHARCOAL)
    axes[0].set_xlabel("Total Spend (£)", color=SLATE)
    axes[0].set_ylabel("Number of Clients", color=SLATE)
    axes[0].legend(frameon=False, fontsize=9)
    # Right: log10 spend to reveal the full range including whale clients.
    axes[1].hist(np.log10(client_spend), bins=40, color=MUTED_GOLD, alpha=0.85, edgecolor="white")
    _style_axis(axes[1])
    axes[1].set_title("Client Spend on Log10 Scale (Full Range)", fontsize=11, fontweight="bold", color=CHARCOAL)
    axes[1].set_xlabel("log10(Total Spend in £)", color=SLATE)
    fig.suptitle("Why Averages Mislead: Spend per Client is Heavily Right-Skewed", fontsize=13, fontweight="bold", color=CHARCOAL, y=1.02)
    fig.tight_layout()
    fig.savefig(assets_dir / "03_spend_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Pareto chart (the core luxury insight)
    cum_rev_pct = (client_spend.cumsum() / client_spend.sum()).values * 100
    client_pct = (np.arange(1, len(client_spend) + 1) / len(client_spend)) * 100

    top_10_idx = int(np.ceil(0.10 * len(client_spend))) - 1
    top_20_idx = int(np.ceil(0.20 * len(client_spend))) - 1
    top_10_share = float(cum_rev_pct[top_10_idx])
    top_20_share = float(cum_rev_pct[top_20_idx])

    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(client_pct, cum_rev_pct, color=CHARCOAL, linewidth=2.5, label="Cumulative Revenue Share")
    ax.plot([0, 100], [0, 100], color="#9CA3AF", linestyle="--", linewidth=1.2, label="Equal Spend Baseline")

    # Highlight Top 10% and Top 20% markers cleanly.
    ax.scatter([10, 20], [top_10_share, top_20_share], color=MUTED_GOLD, s=75, zorder=5)
    ax.vlines([10, 20], 0, [top_10_share, top_20_share], color=MUTED_GOLD, linestyle=":", linewidth=1.3)
    ax.hlines([top_10_share, top_20_share], 0, [10, 20], color=MUTED_GOLD, linestyle=":", linewidth=1.3)
    ax.annotate(
        f"Top 10% of clients\n= {top_10_share:.1f}% of revenue",
        xy=(10, top_10_share),
        xytext=(19, top_10_share - 12),
        fontsize=9.5,
        fontweight="bold",
        color=CHARCOAL,
        arrowprops=dict(arrowstyle="->", color=MUTED_GOLD, lw=1.2),
    )
    ax.annotate(
        f"Top 20% of clients\n= {top_20_share:.1f}% of revenue",
        xy=(20, top_20_share),
        xytext=(34, top_20_share - 5),
        fontsize=9.5,
        fontweight="bold",
        color=CHARCOAL,
        arrowprops=dict(arrowstyle="->", color=MUTED_GOLD, lw=1.2),
    )

    _style_axis(ax)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_title("Client Revenue Concentration (Pareto Curve)", fontsize=13, fontweight="bold", color=CHARCOAL, pad=12)
    ax.set_xlabel("% of Clients (ranked from highest to lowest spend)", color=SLATE)
    ax.set_ylabel("Cumulative % of Total Revenue", color=SLATE)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(assets_dir / "04_pareto_revenue.png", dpi=150)
    plt.close(fig)

    return {
        "n_clients": int(len(client_spend)),
        "n_invoices": int(clean_df["Invoice"].nunique()),
        "total_revenue": float(clean_df["Revenue"].sum()),
        "date_min": str(clean_df["InvoiceDate"].min().date()),
        "date_max": str(clean_df["InvoiceDate"].max().date()),
        "uk_share_pct": uk_share_pct,
        "median_spend": median_spend,
        "mean_spend": mean_spend,
        "top_10_share_pct": top_10_share,
        "top_20_share_pct": top_20_share,
    }


def main() -> None:
    """Run Phase 1 end-to-end: load, clean, enrich, save outputs, and plot EDA."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw Excel sheets (this takes ~20-40 seconds)...")
    raw_df = load_raw_data()

    print("Cleaning transactions...")
    clean_df, audit_df = clean_transactions(raw_df)

    print("Building simulated luxury enrichment layer (seed=42)...")
    sim_clients = build_simulated_enrichment(clean_df, seed=RANDOM_SEED)

    # Save processed outputs (transactions include sim_category for convenience).
    clean_df["sim_category"] = clean_df["Description"].map(map_category)
    clean_df.to_parquet(PROCESSED_DIR / "transactions_clean.parquet", index=False)
    audit_df.to_csv(PROCESSED_DIR / "cleaning_audit.csv", index=False)
    sim_clients.to_csv(PROCESSED_DIR / "simulated_clients.csv", index=False)

    # Save client x category spend shares for Phase 4 cross-category discovery.
    cat_shares = build_category_spend_shares(clean_df)
    cat_shares.to_csv(PROCESSED_DIR / "client_category_shares.csv", index=False)

    # Report unmapped ("Other") coverage honestly on both clients and revenue.
    other_clients = int((sim_clients["sim_preferred_category"] == "Other").sum())
    other_clients_pct = (other_clients / len(sim_clients)) * 100
    other_rev = float(clean_df.loc[clean_df["sim_category"] == "Other", "Revenue"].sum())
    total_rev = float(clean_df["Revenue"].sum())
    other_rev_pct = (other_rev / total_rev) * 100 if total_rev else 0.0

    print("Generating EDA charts...")
    stats = generate_eda_charts(clean_df, assets_dir=ASSETS_DIR)

    print("\n=== CLEANING AUDIT TABLE ===")
    print(audit_df.to_string(index=False))

    print("\n=== KEY DATASET STATS ===")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}")
        else:
            print(f"  {k}: {v}")

    print("\n=== SIMULATED TIER COUNTS ===")
    print(sim_clients["sim_client_tier"].value_counts().to_string())

    print("\n=== SIMULATED PREFERRED CATEGORY COUNTS ===")
    print(sim_clients["sim_preferred_category"].value_counts().to_string())

    print(f"\n=== UNMAPPED ('Other') COVERAGE ===")
    print(f"  Clients whose top category is 'Other': {other_clients:,} / {len(sim_clients):,} ({other_clients_pct:.2f}%)")
    print(f"  Revenue in 'Other' line items:         £{other_rev:,.2f} / £{total_rev:,.2f} ({other_rev_pct:.2f}%)")
    print(f"  Saved client x category spend shares:  {PROCESSED_DIR / 'client_category_shares.csv'} ({cat_shares.shape[0]:,} x {cat_shares.shape[1]})")

    fatigue_count = int(
        (
            (clean_df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1))
            - sim_clients["sim_last_contact_date"]
        ).dt.days.le(14).sum()
    )
    print(f"\nClients inside 14-day contact fatigue window (simulated): {fatigue_count}")
    print(f"\nSaved processed files to: {PROCESSED_DIR}")
    print(f"Saved EDA charts to:      {ASSETS_DIR}")


if __name__ == "__main__":
    main()
