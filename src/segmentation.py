"""Phase 3: Client Segmentation (KMeans on log1p-scaled RFM + Quantile RFM check).

Design choices:
  - Features used for clustering: log1p(recency), log1p(frequency), log1p(monetary) ONLY,
    standardized with StandardScaler so all three dimensions carry equal weight.
  - tenure and avg_order_value are kept strictly as descriptive columns.
  - Cluster labels are assigned dynamically from centroid rules in original units /
    z-scores (never hard-coded to cluster integer IDs).
  - sim_client_tier is NEVER used to validate the segmentation (it is derived from spend).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"

RFM_COLS = ["recency", "frequency", "monetary"]
DEFAULT_K = 5
RANDOM_SEED = 42
N_INIT = 10
STABILITY_SEEDS = [0, 7, 21, 42, 99]

# Restrained luxury palette matching earlier charts.
CHARCOAL = "#1F2421"
MUTED_GOLD = "#A68A56"
SLATE = "#6B7280"
LIGHT_GRID = "#E5E7EB"
CREAM_BG = "#FAF9F6"
SEGMENT_COLORS = {
    "Top clients": "#1F2421",
    "Loyal regulars": "#A68A56",
    "Lapsing clients": "#8B5E3C",
    "New and promising": "#5C7A74",
    "Dormant": "#9CA3AF",
}

SEGMENT_ORDER = [
    "Top clients",
    "Lapsing clients",
    "Loyal regulars",
    "New and promising",
    "Dormant",
]


def prepare_scaled_rfm(rfm_df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Apply log1p transform and StandardScaler to R, F, M only."""
    log_rfm = np.log1p(rfm_df[RFM_COLS].to_numpy(dtype=float))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(log_rfm)
    return X_scaled, scaler


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_values: range = range(2, 9),
    random_state: int = RANDOM_SEED,
    n_init: int = N_INIT,
) -> pd.DataFrame:
    """Fit KMeans for k=2..8 and record inertia (elbow) and silhouette score."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": sil,
            }
        )
    return pd.DataFrame(rows)


def check_seed_stability(
    X_scaled: np.ndarray,
    k: int,
    seeds: list[int] = STABILITY_SEEDS,
    n_init: int = N_INIT,
) -> dict:
    """Re-run KMeans across multiple seeds and measure pairwise Adjusted Rand Index."""
    label_runs = {}
    for seed in seeds:
        model = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
        label_runs[seed] = model.fit_predict(X_scaled)

    pairwise_aris = [
        float(adjusted_rand_score(label_runs[s1], label_runs[s2]))
        for s1, s2 in combinations(seeds, 2)
    ]
    return {
        "seeds": seeds,
        "min_ari": min(pairwise_aris),
        "mean_ari": float(np.mean(pairwise_aris)),
        "max_ari": max(pairwise_aris),
    }


def assign_luxury_labels(centroids_orig: pd.DataFrame, centroids_z: pd.DataFrame) -> tuple[dict[int, str], list[str]]:
    """Map numeric cluster IDs to luxury-style segment names using centroid rules.

    No cluster integer is hard-coded. Rules operate strictly on relative z-score
    positions of the centroids (converted to original units for reporting):
      1. Top clients:        highest combined value score (z_F + z_M - z_R)
      2. At-risk high-value: among remaining, highest z_M with long recency (z_R > 0)
                             (fallback: highest z_M among clusters with z_R > median)
      3. Dormant:            among remaining, longest recency (highest z_R)
      4. New and promising:  among remaining (for k>=5), lowest frequency (lowest z_F)
      5. Loyal regulars:     remaining active mid-to-high frequency cluster(s)
    """
    rules_log = [
        "1. Top clients:      highest composite score (z_F + z_M - z_R)",
        "2. Lapsing clients:  among remaining with z_R > 0 (older recency), highest z_M",
        "3. Dormant:          among remaining, longest recency (highest z_R)",
        "4. New and promising: among remaining (when k >= 5), lowest frequency (lowest z_F)",
        "5. Loyal regulars:   remaining active repeat cluster(s)",
    ]

    remaining = list(centroids_z.index)
    mapping: dict[int, str] = {}

    # 1. Top clients: highest (z_F + z_M - z_R).
    health_score = centroids_z["frequency"] + centroids_z["monetary"] - centroids_z["recency"]
    top_id = int(health_score.loc[remaining].idxmax())
    mapping[top_id] = "Top clients"
    remaining.remove(top_id)

    # 2. Lapsing clients: high M among older-recency clusters (z_R > 0).
    older_candidates = [cid for cid in remaining if centroids_z.loc[cid, "recency"] > 0]
    if not older_candidates:
        older_candidates = remaining
    lapsing_id = int(centroids_z.loc[older_candidates, "monetary"].idxmax())
    mapping[lapsing_id] = "Lapsing clients"
    remaining.remove(lapsing_id)

    # 3. Dormant: longest recency (highest z_R) among remaining.
    if remaining:
        dormant_id = int(centroids_z.loc[remaining, "recency"].idxmax())
        mapping[dormant_id] = "Dormant"
        remaining.remove(dormant_id)

    # 4. New and promising: lowest frequency among remaining (if 2+ clusters left).
    if len(remaining) >= 2:
        new_id = int(centroids_z.loc[remaining, "frequency"].idxmin())
        mapping[new_id] = "New and promising"
        remaining.remove(new_id)

    # 5. Loyal regulars: whatever active cluster(s) remain.
    for cid in remaining:
        mapping[int(cid)] = "Loyal regulars"

    return mapping, rules_log


def compute_quantile_rfm(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 1–5 quantile RFM scores as a non-ML sanity check.

    Frequency has many ties at 1 (27.6% of clients), so we apply
    rank(method='first') before pd.qcut(..., q=5) to guarantee 5 equal-sized bins
    without duplicate-edge errors. Note: tie-breaking among frequency==1 clients
    depends on row order, which is one reason KMeans is cleaner for continuous RFM.
    """
    out = rfm_df.copy()
    # Recency: lower days = better score (5 is most recent, 1 is oldest).
    out["r_score"] = pd.qcut(out["recency"].rank(method="first"), q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    # Frequency: higher invoices = better score (rank breaks ties at F=1).
    out["f_score"] = pd.qcut(out["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    # Monetary: higher spend = better score.
    out["m_score"] = pd.qcut(out["monetary"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["rfm_score_sum"] = out["r_score"] + out["f_score"] + out["m_score"]

    # Simple interpretable bucket from quantile scores for cross-tabbing.
    def _bucket(row: pd.Series) -> str:
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Q: Champions"
        if r <= 2 and (f >= 4 or m >= 4):
            return "Q: At Risk"
        if r >= 4 and f <= 2:
            return "Q: New/Recent"
        if r <= 2 and f <= 2 and m <= 2:
            return "Q: Hibernating"
        return "Q: Core/Loyal"

    out["quantile_segment"] = out.apply(_bucket, axis=1)
    return out


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(CREAM_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_elbow_and_silhouette(metrics_df: pd.DataFrame, chosen_k: int, assets_dir: Path = ASSETS_DIR) -> None:
    """Save side-by-side elbow (inertia) and silhouette score plots."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = CREAM_BG

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    axes[0].plot(metrics_df["k"], metrics_df["inertia"], color=CHARCOAL, marker="o", linewidth=2.2)
    axes[0].axvline(chosen_k, color=MUTED_GOLD, linestyle="--", linewidth=1.6, label=f"Chosen k={chosen_k}")
    _style_axis(axes[0])
    axes[0].set_title("Elbow Method (Inertia)", fontsize=11.5, fontweight="bold", color=CHARCOAL)
    axes[0].set_xlabel("Number of Clusters (k)", color=SLATE)
    axes[0].set_ylabel("Within-Cluster Sum of Squares", color=SLATE)
    axes[0].set_xticks(metrics_df["k"])
    axes[0].legend(frameon=False)

    axes[1].plot(metrics_df["k"], metrics_df["silhouette"], color=MUTED_GOLD, marker="o", linewidth=2.2)
    axes[1].axvline(chosen_k, color=CHARCOAL, linestyle="--", linewidth=1.6, label=f"Chosen k={chosen_k}")
    _style_axis(axes[1])
    axes[1].set_title("Silhouette Score (Higher = Better Separated)", fontsize=11.5, fontweight="bold", color=CHARCOAL)
    axes[1].set_xlabel("Number of Clusters (k)", color=SLATE)
    axes[1].set_ylabel("Mean Silhouette Score", color=SLATE)
    axes[1].set_xticks(metrics_df["k"])
    axes[1].legend(frameon=False)

    fig.suptitle("Choosing k: Statistical Fit vs. Business Usefulness", fontsize=13, fontweight="bold", color=CHARCOAL, y=1.02)
    fig.tight_layout()
    fig.savefig(assets_dir / "06_kmeans_elbow_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_segment_overview(summary_df: pd.DataFrame, assets_dir: Path = ASSETS_DIR) -> None:
    """Save side-by-side share of clients vs. share of revenue by segment."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = CREAM_BG

    df = summary_df.copy()
    labels = df["segment"].tolist()
    colors = [SEGMENT_COLORS.get(seg, SLATE) for seg in labels]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - width / 2, df["client_share_pct"], width=width, color="#9CA3AF", label="% of Clients")
    ax.bar(x + width / 2, df["revenue_share_pct"], width=width, color=MUTED_GOLD, label="% of Revenue")
    _style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", color=CHARCOAL)
    ax.set_ylabel("Share (%)", color=SLATE)
    ax.set_title("Client Share vs. Revenue Share by Luxury Segment", fontsize=13, fontweight="bold", color=CHARCOAL, pad=12)
    ax.legend(frameon=False)

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i - width / 2, row["client_share_pct"] + 1.0, f"{row['client_share_pct']:.1f}%", ha="center", fontsize=8, color=SLATE)
        ax.text(i + width / 2, row["revenue_share_pct"] + 1.0, f"{row['revenue_share_pct']:.1f}%", ha="center", fontsize=8, fontweight="bold", color=CHARCOAL)

    fig.tight_layout()
    fig.savefig(assets_dir / "07_segment_overview.png", dpi=150)
    plt.close(fig)


def run_segmentation(rfm_df: pd.DataFrame, k: int = DEFAULT_K) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, list[str]]:
    """Run full Phase 3 pipeline and return outputs for reporting and persistence."""
    X_scaled, scaler = prepare_scaled_rfm(rfm_df)
    metrics_df = evaluate_k_range(X_scaled, k_values=range(2, 9), random_state=RANDOM_SEED, n_init=N_INIT)
    stability = check_seed_stability(X_scaled, k=k, seeds=STABILITY_SEEDS, n_init=N_INIT)

    model = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=N_INIT)
    cluster_ids = model.fit_predict(X_scaled)

    # Centroids in standardized z-score space and converted back to original units.
    centroids_z = pd.DataFrame(model.cluster_centers_, columns=RFM_COLS)
    centroids_orig = pd.DataFrame(np.expm1(scaler.inverse_transform(model.cluster_centers_)), columns=RFM_COLS)

    label_map, rules_log = assign_luxury_labels(centroids_orig, centroids_z)

    out = rfm_df.copy()
    out["cluster_id"] = cluster_ids
    out["segment"] = out["cluster_id"].map(label_map)
    out = compute_quantile_rfm(out)

    # Attach centroid table for transparent reporting.
    centroids_report = centroids_orig.copy()
    centroids_report["cluster_id"] = centroids_report.index
    centroids_report["segment"] = centroids_report["cluster_id"].map(label_map)
    centroids_report = centroids_report[["cluster_id", "segment", "recency", "frequency", "monetary"]].round(2)

    # Build executive summary table in original units.
    total_clients = len(out)
    total_rev = float(out["monetary"].sum())
    summary = (
        out.groupby("segment", as_index=False)
        .agg(
            size=("Customer ID", "count"),
            total_revenue=("monetary", "sum"),
            avg_recency=("recency", "mean"),
            med_recency=("recency", "median"),
            avg_frequency=("frequency", "mean"),
            med_frequency=("frequency", "median"),
            avg_monetary=("monetary", "mean"),
            med_monetary=("monetary", "median"),
            avg_order_value=("avg_order_value", "mean"),
            avg_tenure=("tenure", "mean"),
        )
    )
    summary["client_share_pct"] = (summary["size"] / total_clients * 100).round(2)
    summary["revenue_share_pct"] = (summary["total_revenue"] / total_rev * 100).round(2)

    # Sort in meaningful luxury order.
    order_rank = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    summary["_order"] = summary["segment"].map(lambda s: order_rank.get(s, 99))
    summary = summary.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    summary = summary[
        [
            "segment",
            "size",
            "client_share_pct",
            "revenue_share_pct",
            "avg_recency",
            "med_recency",
            "avg_frequency",
            "med_frequency",
            "avg_monetary",
            "med_monetary",
            "avg_order_value",
            "avg_tenure",
        ]
    ].round(2)

    return out, summary, metrics_df, stability, centroids_report, rules_log


def main() -> None:
    rfm_df = pd.read_csv(PROCESSED_DIR / "clients_rfm.csv")
    seg_df, summary_df, metrics_df, stability, centroids_report, rules_log = run_segmentation(rfm_df, k=DEFAULT_K)

    seg_df.to_csv(PROCESSED_DIR / "clients_segmented.csv", index=False)
    summary_df.to_csv(PROCESSED_DIR / "segment_summary.csv", index=False)

    plot_elbow_and_silhouette(metrics_df, chosen_k=DEFAULT_K, assets_dir=ASSETS_DIR)
    plot_segment_overview(summary_df, assets_dir=ASSETS_DIR)

    print("=== KMEANS EVALUATION (k = 2 to 8) ===")
    print(metrics_df.round(4).to_string(index=False))

    print(f"\n=== SEED STABILITY AT k = {DEFAULT_K} (seeds={stability['seeds']}) ===")
    print(
        f"  Pairwise ARI: min={stability['min_ari']:.4f}, "
        f"mean={stability['mean_ari']:.4f}, max={stability['max_ari']:.4f}"
    )

    print("\n=== CENTROID-BASED LABELLING RULES ===")
    for rule in rules_log:
        print(f"  {rule}")

    print("\n=== CENTROIDS: GEOMETRIC-MEAN (back-transformed via expm1(inverse_transform)) ===")
    print(centroids_report.to_string(index=False))

    print("\n=== SEGMENT SUMMARY TABLE (arithmetic means + medians) ===")
    print(summary_df.to_string(index=False))

    # Top clients with vs. without the largest single client.
    top_clients = seg_df.loc[seg_df["segment"] == "Top clients"].copy()
    largest_id = top_clients.loc[top_clients["monetary"].idxmax(), "Customer ID"]
    top_no_max = top_clients.loc[top_clients["Customer ID"] != largest_id]
    print(f"\n=== TOP CLIENTS WITH vs. WITHOUT LARGEST CLIENT ({largest_id}) ===")
    print(f"  WITH    (n={len(top_clients)}): avg_R={top_clients['recency'].mean():.2f}, avg_F={top_clients['frequency'].mean():.2f}, avg_M=£{top_clients['monetary'].mean():,.2f}, med_M=£{top_clients['monetary'].median():,.2f}")
    print(f"  WITHOUT (n={len(top_no_max)}): avg_R={top_no_max['recency'].mean():.2f}, avg_F={top_no_max['frequency'].mean():.2f}, avg_M=£{top_no_max['monetary'].mean():,.2f}, med_M=£{top_no_max['monetary'].median():,.2f}")

    # Show what k=4 merges compared with k=5.
    X_scaled, scaler4 = prepare_scaled_rfm(rfm_df)
    m4 = KMeans(n_clusters=4, random_state=RANDOM_SEED, n_init=N_INIT).fit(X_scaled)
    cz4 = pd.DataFrame(m4.cluster_centers_, columns=RFM_COLS)
    co4 = pd.DataFrame(np.expm1(scaler4.inverse_transform(m4.cluster_centers_)), columns=RFM_COLS)
    map4, _ = assign_luxury_labels(co4, cz4)
    k4_labels = pd.Series(m4.labels_).map(map4)
    print("\n=== WHAT k=4 MERGES vs. k=5 ===")
    print(pd.crosstab(seg_df["segment"], k4_labels.rename("k=4 segment")).to_string())

    print("\n=== SANITY CHECK: REVENUE & CLIENT SHARE TOTALS ===")
    print(f"  Client share sum:  {summary_df['client_share_pct'].sum():.2f}%")
    print(f"  Revenue share sum: {summary_df['revenue_share_pct'].sum():.2f}%")

    print("\n=== CROSS-TAB: KMEANS SEGMENT vs. QUANTILE RFM BUCKET ===")
    crosstab = pd.crosstab(seg_df["segment"], seg_df["quantile_segment"], margins=True)
    print(crosstab.to_string())

    print(f"\nSaved segmented clients to: {PROCESSED_DIR / 'clients_segmented.csv'}")
    print(f"Saved segment summary to:   {PROCESSED_DIR / 'segment_summary.csv'}")
    print(f"Saved charts to:            {ASSETS_DIR}")


if __name__ == "__main__":
    main()
