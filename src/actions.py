"""Phase 4: Rule-Based Next Best Action Engine (Explainable & Brand-Safe).

Implements luxury clienteling rules with configurable thresholds:
  - Rhythm scoring: uses overdue_ratio (recency / typical_gap) only when
    frequency >= min_orders_for_rhythm (default 4). Below 4, uses a continuous
    absolute-recency curve (no step jumps).
  - Reconnect rule: Top clients and Loyal regulars with recency > 90 days
    (or overdue_ratio > 3.0x when frequency >= 4) receive a personal reconnect
    call before any invitation is sent.
  - Co-purchase introductions: for New and promising clients, among mapped
    categories where spend share < 5%, pick the category with the highest
    P(spend >= 5% in candidate | spend >= 5% in top mapped category).
  - Fallback fix: "deepen their preferred category" uses the top MAPPED
    category by spend (never "Other"). No mapped spend -> "Welcome follow-up".
  - Dormant split: F == 1 & recency > 365d -> "No contact (suppress)";
    otherwise -> "Gentle re-engagement".
  - Contact fatigue: days_since_contact <= 14 -> Hold (visible, uses no capacity).
  - 40 simulated advisors (seed=42), N = 15 weekly call-list slots per advisor.
  - Lapsing reservation: if Lapsing clients get < 20% of an advisor's slots,
    reserve ceil(25% * N) slots for them.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_SEED = 42
N_ADVISORS = 40
CONTACT_FATIGUE_DAYS = 14
DEFAULT_WEEKLY_CAPACITY = 15

# Configurable thresholds.
MIN_ORDERS_FOR_RHYTHM = 4
RECONNECT_RECENCY_DAYS = 90
RECONNECT_OVERDUE_RATIO = 3.0
MIN_CATEGORY_SHARE = 0.05

# Lapsing slot reservation (business assumption).
LAPSING_MIN_SHARE = 0.20
LAPSING_RESERVE_SHARE = 0.25

# Priority score weights (sum to 1.00).
# Note: monetary_pct and frequency_pct are correlated, and segment_base reinforces them.
PRIORITY_WEIGHTS = {
    "monetary_pct": 0.45,
    "frequency_pct": 0.20,
    "recency_risk": 0.20,
    "segment_base": 0.15,
}

SEGMENT_BASE_SCORE = {
    "Top clients": 100.0,
    "Lapsing clients": 90.0,
    "Loyal regulars": 70.0,
    "New and promising": 65.0,
    "Dormant": 15.0,
}

MAPPED_CATEGORIES = [
    "Home Fragrance & Candles",
    "Bags & Small Goods",
    "Tableware & Dining",
    "Classic Objects",
    "Gifts & Stationery",
    "Seasonal & Ornaments",
]

FORBIDDEN_DISCOUNT_TERMS = (
    "discount",
    "promo",
    "promotion",
    "sale",
    "coupon",
    "voucher",
    "% off",
    "markdown",
)


def generate_sim_advisors(
    n_clients: int, n_advisors: int = N_ADVISORS, seed: int = RANDOM_SEED
) -> np.ndarray:
    """Regenerate ONLY sim_advisor across `n_advisors` fictional advisors."""
    rng = np.random.default_rng(seed)
    advisor_names = [f"Advisor {i:02d}" for i in range(1, n_advisors + 1)]
    return rng.choice(advisor_names, size=n_clients)


def compute_gap_and_overdue(
    df: pd.DataFrame, min_orders_for_rhythm: int = MIN_ORDERS_FOR_RHYTHM
) -> tuple[pd.Series, pd.Series]:
    """Compute typical_gap and overdue_ratio ONLY when frequency >= min_orders_for_rhythm."""
    typical_gap = pd.Series(np.nan, index=df.index, dtype=float)
    overdue_ratio = pd.Series(np.nan, index=df.index, dtype=float)

    rhythm_mask = df["frequency"] >= min_orders_for_rhythm
    if rhythm_mask.any():
        raw_gap = df.loc[rhythm_mask, "tenure"].astype(float) / (
            df.loc[rhythm_mask, "frequency"].astype(float) - 1.0
        )
        safe_gap = raw_gap.clip(lower=1.0)
        typical_gap.loc[rhythm_mask] = safe_gap
        overdue_ratio.loc[rhythm_mask] = df.loc[rhythm_mask, "recency"].astype(float) / safe_gap

    return typical_gap, overdue_ratio


def compute_recency_risk(
    recency: pd.Series,
    frequency: pd.Series,
    overdue_ratio: pd.Series,
    min_orders_for_rhythm: int = MIN_ORDERS_FOR_RHYTHM,
) -> pd.Series:
    """Compute continuous recency_risk score (0 to 100) with no step jumps.

    - frequency >= min_orders_for_rhythm: linear in overdue_ratio -> 20 (<= 1.0) to 100 (>= 3.0).
    - frequency < min_orders_for_rhythm: continuous absolute-recency curve ->
      20 (0d) rising to 100 (365d), then gentle linear decline to 40 (730d).
    """
    risk = pd.Series(0.0, index=recency.index, dtype=float)

    rhythm_mask = (frequency >= min_orders_for_rhythm) & overdue_ratio.notna()
    risk.loc[rhythm_mask] = np.clip(
        20.0 + (overdue_ratio.loc[rhythm_mask] - 1.0) * 40.0, 20.0, 100.0
    )

    abs_mask = ~rhythm_mask
    r_abs = recency.loc[abs_mask].astype(float)
    risk_abs = np.where(
        r_abs <= 365.0,
        20.0 + (r_abs / 365.0) * 80.0,
        np.maximum(40.0, 100.0 - ((r_abs - 365.0) / 365.0) * 60.0),
    )
    risk.loc[abs_mask] = risk_abs
    return risk.clip(0.0, 100.0)


def build_copurchase_matrix(
    category_shares_df: pd.DataFrame, min_share: float = MIN_CATEGORY_SHARE
) -> pd.DataFrame:
    """Compute P(spend >= min_share in candidate | spend >= min_share in base) across all clients."""
    mapped_cols = [f"share_{c}" for c in MAPPED_CATEGORIES if f"share_{c}" in category_shares_df.columns]
    cats = [c.replace("share_", "", 1) for c in mapped_cols]
    bought = (category_shares_df[mapped_cols] >= min_share).astype(int)
    bought.columns = cats

    matrix = pd.DataFrame(0.0, index=cats, columns=cats, dtype=float)
    for base in cats:
        base_mask = bought[base] == 1
        denom = int(base_mask.sum())
        if denom == 0:
            continue
        for cand in cats:
            if cand == base:
                continue
            matrix.loc[base, cand] = float(bought.loc[base_mask, cand].sum()) / denom
    return matrix


def _top_mapped_category(row: pd.Series, share_cols: list[str]) -> str | None:
    """Return the client's top MAPPED category by spend share, or None if zero mapped spend."""
    best_cat: str | None = None
    best_share = 0.0
    for col in share_cols:
        cat = col.replace("share_", "", 1)
        if cat == "Other":
            continue
        val = float(row.get(col, 0.0))
        if val > best_share:
            best_share = val
            best_cat = cat
    return best_cat


def _pick_copurchase_intro(
    row: pd.Series,
    share_cols: list[str],
    top_mapped: str | None,
    copurchase_matrix: pd.DataFrame | None,
    min_share: float = MIN_CATEGORY_SHARE,
) -> tuple[str | None, float | None]:
    """Pick the candidate (< min_share) with highest co-purchase rate given top_mapped."""
    if top_mapped is None:
        return None, None

    candidates = []
    for col in share_cols:
        cat = col.replace("share_", "", 1)
        if cat == "Other":
            continue
        if float(row.get(col, 0.0)) < min_share:
            candidates.append(cat)

    if not candidates:
        return None, None

    if copurchase_matrix is not None and top_mapped in copurchase_matrix.index:
        scores = {c: float(copurchase_matrix.loc[top_mapped, c]) for c in candidates if c in copurchase_matrix.columns}
        if scores:
            best_cat = max(scores, key=lambda c: (scores[c], -MAPPED_CATEGORIES.index(c) if c in MAPPED_CATEGORIES else 0))
            return best_cat, scores[best_cat]

    # Deterministic fallback order if no matrix provided.
    for pref in MAPPED_CATEGORIES:
        if pref in candidates:
            return pref, None
    return candidates[0], None


def _select_weekly_call_list(
    df: pd.DataFrame,
    weekly_capacity: int = DEFAULT_WEEKLY_CAPACITY,
    lapsing_min_share: float = LAPSING_MIN_SHARE,
    lapsing_reserve_share: float = LAPSING_RESERVE_SHARE,
) -> tuple[pd.Series, pd.Series, dict]:
    """Select up to `weekly_capacity` non-Hold clients per advisor with Lapsing reservation.

    Returns (on_call_list, call_list_rank, diagnostics).
    """
    on_call_list = pd.Series(False, index=df.index, dtype=bool)
    call_list_rank = pd.Series(pd.NA, index=df.index, dtype="Int64")
    reserve_slots = math.ceil(lapsing_reserve_share * weekly_capacity)

    eligible = df.loc[~df["hold_flag"]].sort_values(
        ["priority_score", "monetary"], ascending=[False, False]
    )

    total_slots_before = 0
    lapsing_before = 0
    advisors_triggered = 0
    total_advisors = 0

    for _, group in eligible.groupby("sim_advisor", sort=False):
        total_advisors += 1
        top_n = group.head(weekly_capacity)
        if len(top_n) == 0:
            continue

        total_slots_before += len(top_n)
        lapsing_in_top = int((top_n["segment"] == "Lapsing clients").sum())
        lapsing_before += lapsing_in_top
        lapsing_share = lapsing_in_top / len(top_n)

        if lapsing_share < lapsing_min_share:
            advisors_triggered += 1
            lapsing_pool = group.loc[group["segment"] == "Lapsing clients"].head(reserve_slots)
            non_lapsing_slots = max(0, weekly_capacity - len(lapsing_pool))
            other_pool = group.loc[~group.index.isin(lapsing_pool.index)].head(non_lapsing_slots)
            chosen = pd.concat([lapsing_pool, other_pool]).sort_values(
                ["priority_score", "monetary"], ascending=[False, False]
            )
        else:
            chosen = top_n

        on_call_list.loc[chosen.index] = True
        call_list_rank.loc[chosen.index] = np.arange(1, len(chosen) + 1)

    lapsing_after = int((df.loc[on_call_list, "segment"] == "Lapsing clients").sum())
    total_after = int(on_call_list.sum())

    diag = {
        "total_advisors": total_advisors,
        "advisors_triggered": advisors_triggered,
        "reserve_slots_per_advisor": reserve_slots,
        "lapsing_before_count": lapsing_before,
        "lapsing_before_share_pct": (lapsing_before / total_slots_before * 100) if total_slots_before else 0.0,
        "lapsing_after_count": lapsing_after,
        "lapsing_after_share_pct": (lapsing_after / total_after * 100) if total_after else 0.0,
        "total_slots": total_after,
    }
    return on_call_list, call_list_rank, diag


def _singular_segment_label(seg: str) -> str:
    """Return natural singular phrasing for reason text."""
    return {
        "Top clients": "Top client",
        "Loyal regulars": "Loyal regular",
        "Lapsing clients": "Lapsing client",
        "New and promising": "New and promising client",
        "Dormant": "Dormant client",
    }.get(seg, seg)


def compute_actions(
    segmented_df: pd.DataFrame,
    category_shares_df: pd.DataFrame | None = None,
    snapshot_date: pd.Timestamp | None = None,
    weekly_capacity: int = DEFAULT_WEEKLY_CAPACITY,
    fatigue_days: int = CONTACT_FATIGUE_DAYS,
    min_orders_for_rhythm: int = MIN_ORDERS_FOR_RHYTHM,
    reconnect_recency_days: int = RECONNECT_RECENCY_DAYS,
    reconnect_overdue_ratio: float = RECONNECT_OVERDUE_RATIO,
    min_category_share: float = MIN_CATEGORY_SHARE,
    lapsing_min_share: float = LAPSING_MIN_SHARE,
    lapsing_reserve_share: float = LAPSING_RESERVE_SHARE,
) -> tuple[pd.DataFrame, dict]:
    """Generate priority scores, Hold flags, call list + ranks, and plain-English reasons."""
    df = segmented_df.copy()
    df["Customer ID"] = df["Customer ID"].astype(str)
    df["last_purchase"] = pd.to_datetime(df["last_purchase"])
    df["sim_last_contact_date"] = pd.to_datetime(df["sim_last_contact_date"])

    if snapshot_date is None:
        snapshot_date = df["last_purchase"].max().normalize() + pd.Timedelta(days=1)

    share_cols: list[str] = []
    copurchase_matrix: pd.DataFrame | None = None
    if category_shares_df is not None:
        shares = category_shares_df.copy()
        shares["Customer ID"] = shares["Customer ID"].astype(str)
        share_cols = [c for c in shares.columns if c.startswith("share_")]
        copurchase_matrix = build_copurchase_matrix(shares, min_share=min_category_share)
        df = df.merge(shares, on="Customer ID", how="left")
        for col in share_cols:
            df[col] = df[col].fillna(0.0)

    # --- 1. Gap, Overdue Ratio, and Continuous Priority Score (0 to 100) ---
    df["typical_gap"], df["overdue_ratio"] = compute_gap_and_overdue(
        df, min_orders_for_rhythm=min_orders_for_rhythm
    )
    df["monetary_pct"] = df["monetary"].rank(pct=True) * 100.0
    df["frequency_pct"] = df["frequency"].rank(pct=True) * 100.0
    df["recency_risk"] = compute_recency_risk(
        df["recency"], df["frequency"], df["overdue_ratio"], min_orders_for_rhythm=min_orders_for_rhythm
    )
    df["segment_base"] = df["segment"].map(SEGMENT_BASE_SCORE).fillna(50.0)

    raw_priority = (
        PRIORITY_WEIGHTS["monetary_pct"] * df["monetary_pct"]
        + PRIORITY_WEIGHTS["frequency_pct"] * df["frequency_pct"]
        + PRIORITY_WEIGHTS["recency_risk"] * df["recency_risk"]
        + PRIORITY_WEIGHTS["segment_base"] * df["segment_base"]
    )
    df["priority_score"] = raw_priority.clip(0.0, 100.0).round(1)

    # --- 2. Contact Fatigue (14-day Hold rule: <= 14 is Hold) ---
    df["days_since_contact"] = (
        snapshot_date.normalize() - df["sim_last_contact_date"].dt.normalize()
    ).dt.days.astype(int)
    df["hold_flag"] = df["days_since_contact"] <= fatigue_days
    df["fatigue_status"] = np.where(
        df["hold_flag"], "Hold — recently contacted", "Eligible"
    )

    # --- 3. Rule-based Next Best Action & Natural Plain-English Reason ---
    actions: list[str] = []
    reasons: list[str] = []
    suggested_cats: list[str] = []
    is_fallback_list: list[bool] = []
    is_reconnect_list: list[bool] = []

    for _, row in df.iterrows():
        seg = row["segment"]
        seg_sing = _singular_segment_label(seg)
        rec = int(row["recency"])
        freq = int(row["frequency"])
        mon = float(row["monetary"])
        gap = row["typical_gap"]
        overdue = row["overdue_ratio"]
        has_rhythm = pd.notna(overdue) and freq >= min_orders_for_rhythm
        top_pct = max(1, int(round(100.0 - float(row["monetary_pct"]))))

        top_mapped = _top_mapped_category(row, share_cols) if share_cols else None

        needs_reconnect = seg in ("Top clients", "Loyal regulars") and (
            rec > reconnect_recency_days or (has_rhythm and float(overdue) > reconnect_overdue_ratio)
        )

        suggested = ""
        fallback_used = False

        if needs_reconnect:
            action = "Personal call from advisor to reconnect (no invitation until we have spoken)"
            if has_rhythm:
                gap_int = max(1, int(round(float(gap))))
                ratio_int = max(1, int(round(float(overdue))))
                reason = (
                    f"{seg_sing}: usually orders every {gap_int} days, now {rec} days silent "
                    f"(about {ratio_int}x the usual gap), £{mon:,.0f} across {freq} orders."
                )
            else:
                reason = (
                    f"{seg_sing}: no order in {rec} days, £{mon:,.0f} across {freq} orders. "
                    f"Speak personally before sending an invitation."
                )
        elif seg == "Top clients":
            action = "Private preview / event invitation"
            reason = (
                f"Top client: last purchase {rec} days ago, spend in top {top_pct}% "
                f"(£{mon:,.0f} across {freq} orders). Invite to private preview."
            )
        elif seg == "Loyal regulars":
            action = "Thank-you note and early access to new arrivals"
            reason = (
                f"Loyal regular: {freq} orders, £{mon:,.0f} total, last purchase {rec} days ago. "
                f"Send thank-you note with early access."
            )
        elif seg == "Lapsing clients":
            action = "Personal follow-up call within a week"
            reason = (
                f"Lapsing client: £{mon:,.0f} spend (top {top_pct}%), no purchase in {rec} days. "
                f"Schedule personal advisor call within a week."
            )
        elif seg == "New and promising":
            if top_mapped is None:
                action = "Welcome follow-up"
                suggested = "None (no mapped spend)"
                reason = (
                    f"New and promising client: {freq} orders, £{mon:,.0f}, last purchase {rec} days ago. "
                    f"No mapped category spend yet, so send a simple welcome follow-up."
                )
            else:
                intro_cat, co_rate = _pick_copurchase_intro(
                    row, share_cols, top_mapped, copurchase_matrix, min_share=min_category_share
                )
                if intro_cat is None:
                    fallback_used = True
                    action = "Welcome follow-up and deepen their preferred category"
                    suggested = top_mapped
                    reason = (
                        f"New and promising client: {freq} orders, £{mon:,.0f}, last purchase {rec} days ago. "
                        f"Spends at least {int(min_category_share * 100)}% in every mapped category; "
                        f"deepen {top_mapped}."
                    )
                else:
                    suggested = intro_cat
                    action = f"Welcome follow-up and introduce {intro_cat}"
                    rate_txt = f"{co_rate * 100:.0f}%" if co_rate is not None else "high"
                    reason = (
                        f"New and promising client: {freq} orders, £{mon:,.0f}, last purchase {rec} days ago. "
                        f"Among clients who spend >= {int(min_category_share * 100)}% on {top_mapped}, "
                        f"{rate_txt} also spend >= {int(min_category_share * 100)}% on {intro_cat}."
                    )
        else:  # Dormant
            if freq == 1 and rec > 365:
                action = "No contact (suppress)"
                reason = (
                    f"Dormant one-time buyer: 1 order (£{mon:,.0f}), last purchase {rec} days ago. "
                    f"Suppress outreach to protect advisor time."
                )
            else:
                action = "Gentle re-engagement"
                reason = (
                    f"Dormant client: {freq} orders (£{mon:,.0f}), last purchase {rec} days ago. "
                    f"Low-priority gentle check-in."
                )

        if bool(row["hold_flag"]):
            reason += f" [HOLD: advisor contacted {int(row['days_since_contact'])} days ago.]"

        suggested_cats.append(suggested)
        is_fallback_list.append(fallback_used)
        is_reconnect_list.append(needs_reconnect)
        actions.append(action)
        reasons.append(reason)

    df["suggested_category"] = suggested_cats
    df["is_category_fallback"] = is_fallback_list
    df["is_reconnect"] = is_reconnect_list
    df["recommended_action"] = actions
    df["reason"] = reasons

    # --- 4. Weekly Advisor Capacity Cap + Lapsing Slot Reservation ---
    df["on_call_list"], df["call_list_rank"], lapsing_diag = _select_weekly_call_list(
        df,
        weekly_capacity=weekly_capacity,
        lapsing_min_share=lapsing_min_share,
        lapsing_reserve_share=lapsing_reserve_share,
    )

    df["typical_gap"] = df["typical_gap"].round(2)
    df["overdue_ratio"] = df["overdue_ratio"].round(2)
    df["recency_risk"] = df["recency_risk"].round(2)
    df = df.sort_values(
        ["on_call_list", "priority_score", "monetary"], ascending=[False, False, False]
    ).reset_index(drop=True)

    if share_cols:
        df = df.drop(columns=share_cols)

    return df, lapsing_diag


def main() -> None:
    seg_path = PROCESSED_DIR / "clients_segmented.csv"
    shares_path = PROCESSED_DIR / "client_category_shares.csv"

    seg_df = pd.read_csv(seg_path)
    shares_df = pd.read_csv(shares_path)

    # Compare priority score: old min_orders_for_rhythm=2 vs new min_orders_for_rhythm=4.
    old_df, _ = compute_actions(seg_df, category_shares_df=shares_df, min_orders_for_rhythm=2)
    actions_df, lapsing_diag = compute_actions(
        seg_df, category_shares_df=shares_df, min_orders_for_rhythm=MIN_ORDERS_FOR_RHYTHM
    )

    merged_scores = old_df[["Customer ID", "priority_score"]].merge(
        actions_df[["Customer ID", "priority_score"]],
        on="Customer ID",
        suffixes=("_rhythm2", "_rhythm4"),
    )
    score_diff = (merged_scores["priority_score_rhythm4"] - merged_scores["priority_score_rhythm2"]).abs()
    changed_gt5 = int((score_diff > 5.0).sum())
    reconnect_changed = int((old_df.sort_values("Customer ID")["is_reconnect"].values != actions_df.sort_values("Customer ID")["is_reconnect"].values).sum())

    out_path = PROCESSED_DIR / "client_actions.csv"
    actions_df.to_csv(out_path, index=False)

    call_list = actions_df.loc[actions_df["on_call_list"]]
    hold_count = int(actions_df["hold_flag"].sum())
    reconnect_on_list = int(call_list["is_reconnect"].sum())

    print("=== RHYTHM RULE COMPARISON (min_orders_for_rhythm: 2 -> 4) ===")
    print(f"  Clients with |priority change| > 5 points: {changed_gt5:,} / {len(actions_df):,} ({changed_gt5 / len(actions_df) * 100:.2f}%)")
    print(f"  Max |priority change|:                     {score_diff.max():.2f} points")
    print(f"  Clients whose reconnect flag changed:      {reconnect_changed:,}")

    print("\n=== LAPSING RESERVATION DIAGNOSTICS ===")
    print(f"  Advisors triggered (< 20% Lapsing): {lapsing_diag['advisors_triggered']} / {lapsing_diag['total_advisors']}")
    print(f"  Lapsing share BEFORE reservation:   {lapsing_diag['lapsing_before_count']} / {lapsing_diag['total_slots']} ({lapsing_diag['lapsing_before_share_pct']:.2f}%)")
    print(f"  Lapsing share AFTER reservation:    {lapsing_diag['lapsing_after_count']} / {lapsing_diag['total_slots']} ({lapsing_diag['lapsing_after_share_pct']:.2f}%)")

    print("\n=== CALL LIST & HOLD SUMMARY ===")
    print(f"  Unique advisors:         {actions_df['sim_advisor'].nunique()}")
    print(f"  On 14-day HOLD:          {hold_count:,} ({hold_count / len(actions_df) * 100:.2f}%)")
    print(f"  Total on call list:      {len(call_list):,}")
    print(f"  Reconnects on call list: {reconnect_on_list:,}")
    print("\n  Call list by segment:")
    print(call_list["segment"].value_counts().to_string())

    print("\n=== NEW & PROMISING CO-PURCHASE INTRODUCTION DISTRIBUTION ===")
    np_df = actions_df.loc[actions_df["segment"] == "New and promising"]
    print(np_df["recommended_action"].value_counts().to_string())

    # Exact 8-row sample requested:
    # 1 Top client with invitation, 1 Loyal regular with thank-you,
    # 2 New and promising with introduction, 1 Dormant suppress,
    # 1 Dormant gentle re-engagement, 2 Lapsing on call list.
    r_top = actions_df.loc[
        (actions_df["segment"] == "Top clients")
        & (actions_df["recommended_action"] == "Private preview / event invitation")
    ].head(1)
    r_loyal = actions_df.loc[
        (actions_df["segment"] == "Loyal regulars")
        & (actions_df["recommended_action"] == "Thank-you note and early access to new arrivals")
    ].head(1)
    r_new = actions_df.loc[
        (actions_df["segment"] == "New and promising")
        & (actions_df["recommended_action"].str.startswith("Welcome follow-up and introduce "))
    ].head(2)
    r_dorm_sup = actions_df.loc[
        (actions_df["segment"] == "Dormant")
        & (actions_df["recommended_action"] == "No contact (suppress)")
    ].head(1)
    r_dorm_gen = actions_df.loc[
        (actions_df["segment"] == "Dormant")
        & (actions_df["recommended_action"] == "Gentle re-engagement")
    ].head(1)
    r_lapsing = actions_df.loc[
        (actions_df["segment"] == "Lapsing clients") & (actions_df["on_call_list"])
    ].head(2)

    sample_8 = pd.concat([r_top, r_loyal, r_new, r_dorm_sup, r_dorm_gen, r_lapsing], ignore_index=True)
    cols = ["Customer ID", "sim_advisor", "segment", "priority_score", "on_call_list", "call_list_rank", "recommended_action", "reason"]
    print("\n=== 8-ROW SAMPLE ===")
    print(sample_8[cols].to_string(index=False))

    print(f"\nSaved client actions to: {out_path}")


if __name__ == "__main__":
    main()
