"""Unit tests for Phase 4 Next Best Action engine and Phase 3 label uniqueness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.actions import (
    CONTACT_FATIGUE_DAYS,
    FORBIDDEN_DISCOUNT_TERMS,
    MIN_CATEGORY_SHARE,
    MIN_ORDERS_FOR_RHYTHM,
    compute_actions,
)
from src.segmentation import assign_luxury_labels

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_segmented_df() -> pd.DataFrame:
    snapshot = pd.Timestamp("2011-12-10")
    return pd.DataFrame(
        [
            # 13d Hold
            {
                "Customer ID": "C1",
                "last_purchase": snapshot - pd.Timedelta(days=10),
                "recency": 10,
                "frequency": 30,
                "monetary": 25000.0,
                "avg_order_value": 833.33,
                "tenure": 600,
                "segment": "Top clients",
                "sim_client_tier": "VIC (Top 5%)",
                "sim_advisor": "Advisor 01",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=13),
                "sim_preferred_category": "Tableware & Dining",
            },
            # 14d Hold
            {
                "Customer ID": "C2",
                "last_purchase": snapshot - pd.Timedelta(days=15),
                "recency": 15,
                "frequency": 25,
                "monetary": 18000.0,
                "avg_order_value": 720.0,
                "tenure": 550,
                "segment": "Top clients",
                "sim_client_tier": "VIC (Top 5%)",
                "sim_advisor": "Advisor 01",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=14),
                "sim_preferred_category": "Home Fragrance & Candles",
            },
            # 15d Eligible (NOT Hold)
            {
                "Customer ID": "C3",
                "last_purchase": snapshot - pd.Timedelta(days=45),
                "recency": 45,
                "frequency": 9,
                "monetary": 3500.0,
                "avg_order_value": 388.89,
                "tenure": 400,
                "segment": "Loyal regulars",
                "sim_client_tier": "High Value (Top 20%)",
                "sim_advisor": "Advisor 01",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=15),
                "sim_preferred_category": "Bags & Small Goods",
            },
            # F=2 -> MUST NOT use rhythm
            {
                "Customer ID": "C4",
                "last_purchase": snapshot - pd.Timedelta(days=20),
                "recency": 20,
                "frequency": 2,
                "monetary": 600.0,
                "avg_order_value": 300.0,
                "tenure": 100,
                "segment": "New and promising",
                "sim_client_tier": "Developing Client",
                "sim_advisor": "Advisor 02",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=45),
                "sim_preferred_category": "Tableware & Dining",
            },
            # New & promising with >=5% in ALL 6 mapped categories -> fallback (never Other)
            {
                "Customer ID": "C5",
                "last_purchase": snapshot - pd.Timedelta(days=18),
                "recency": 18,
                "frequency": 3,
                "monetary": 900.0,
                "avg_order_value": 300.0,
                "tenure": 120,
                "segment": "New and promising",
                "sim_client_tier": "Developing Client",
                "sim_advisor": "Advisor 02",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=45),
                "sim_preferred_category": "Other",
            },
            # New & promising with 100% Other -> simple "Welcome follow-up"
            {
                "Customer ID": "C6",
                "last_purchase": snapshot - pd.Timedelta(days=22),
                "recency": 22,
                "frequency": 2,
                "monetary": 500.0,
                "avg_order_value": 250.0,
                "tenure": 60,
                "segment": "New and promising",
                "sim_client_tier": "Developing Client",
                "sim_advisor": "Advisor 02",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=45),
                "sim_preferred_category": "Other",
            },
            # Dormant F=1, R=500 -> "No contact (suppress)"
            {
                "Customer ID": "C7",
                "last_purchase": snapshot - pd.Timedelta(days=500),
                "recency": 500,
                "frequency": 1,
                "monetary": 180.0,
                "avg_order_value": 180.0,
                "tenure": 0,
                "segment": "Dormant",
                "sim_client_tier": "Developing Client",
                "sim_advisor": "Advisor 02",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=90),
                "sim_preferred_category": "Other",
            },
            # Dormant F=2 -> "Gentle re-engagement"
            {
                "Customer ID": "C8",
                "last_purchase": snapshot - pd.Timedelta(days=400),
                "recency": 400,
                "frequency": 2,
                "monetary": 320.0,
                "avg_order_value": 160.0,
                "tenure": 60,
                "segment": "Dormant",
                "sim_client_tier": "Developing Client",
                "sim_advisor": "Advisor 02",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=90),
                "sim_preferred_category": "Other",
            },
            # Top client overdue (recency > 90) -> reconnect call
            {
                "Customer ID": "C9",
                "last_purchase": snapshot - pd.Timedelta(days=120),
                "recency": 120,
                "frequency": 21,
                "monetary": 15000.0,
                "avg_order_value": 714.29,
                "tenure": 400,
                "segment": "Top clients",
                "sim_client_tier": "VIC (Top 5%)",
                "sim_advisor": "Advisor 03",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=60),
                "sim_preferred_category": "Tableware & Dining",
            },
        ]
    )


def _sample_category_shares() -> pd.DataFrame:
    rows = []
    for cid in ["C1", "C2", "C3", "C7", "C8", "C9"]:
        rows.append(
            {
                "Customer ID": cid,
                "share_Home Fragrance & Candles": 0.0,
                "share_Tableware & Dining": 1.0,
                "share_Bags & Small Goods": 0.0,
                "share_Seasonal & Ornaments": 0.0,
                "share_Gifts & Stationery": 0.0,
                "share_Classic Objects": 0.0,
                "share_Other": 0.0,
            }
        )
    rows.append(
        {
            "Customer ID": "C4",
            "share_Home Fragrance & Candles": 0.03,
            "share_Tableware & Dining": 0.97,
            "share_Bags & Small Goods": 0.0,
            "share_Seasonal & Ornaments": 0.0,
            "share_Gifts & Stationery": 0.0,
            "share_Classic Objects": 0.0,
            "share_Other": 0.0,
        }
    )
    rows.append(
        {
            "Customer ID": "C5",
            "share_Home Fragrance & Candles": 0.08,
            "share_Tableware & Dining": 0.12,
            "share_Bags & Small Goods": 0.08,
            "share_Seasonal & Ornaments": 0.07,
            "share_Gifts & Stationery": 0.07,
            "share_Classic Objects": 0.08,
            "share_Other": 0.50,
        }
    )
    rows.append(
        {
            "Customer ID": "C6",
            "share_Home Fragrance & Candles": 0.0,
            "share_Tableware & Dining": 0.0,
            "share_Bags & Small Goods": 0.0,
            "share_Seasonal & Ornaments": 0.0,
            "share_Gifts & Stationery": 0.0,
            "share_Classic Objects": 0.0,
            "share_Other": 1.0,
        }
    )
    return pd.DataFrame(rows)


def _load_processed_actions() -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "processed" / "client_actions.csv"
    if not path.exists():
        pytest.skip("client_actions.csv not generated yet.")
    return pd.read_csv(path)


def test_no_discount_or_promo_actions() -> None:
    actions, _ = compute_actions(
        _sample_segmented_df(),
        category_shares_df=_sample_category_shares(),
        snapshot_date=pd.Timestamp("2011-12-10"),
    )
    for text in actions["recommended_action"].str.lower():
        for forbidden in FORBIDDEN_DISCOUNT_TERMS:
            assert forbidden not in text, f"Forbidden term '{forbidden}' found in: {text}"


def test_no_or_in_any_action_string() -> None:
    df = _load_processed_actions()
    for text in df["recommended_action"]:
        assert " or " not in text.lower(), f"Ambiguous ' or ' found in: {text}"


def test_hold_flag_13_14_15_day_boundaries() -> None:
    actions, _ = compute_actions(
        _sample_segmented_df(),
        category_shares_df=_sample_category_shares(),
        snapshot_date=pd.Timestamp("2011-12-10"),
        fatigue_days=CONTACT_FATIGUE_DAYS,
    )
    idx = actions.set_index("Customer ID")
    assert bool(idx.loc["C1", "hold_flag"]) is True
    assert bool(idx.loc["C2", "hold_flag"]) is True
    assert bool(idx.loc["C3", "hold_flag"]) is False


def test_hold_clients_never_on_call_list() -> None:
    df = _load_processed_actions()
    on_list = df.loc[df["on_call_list"]]
    assert (~on_list["hold_flag"]).all()


def test_weekly_capacity_40_advisors_max_15_each_max_600() -> None:
    df = _load_processed_actions()
    assert df["sim_advisor"].nunique() == 40
    on_list = df.loc[df["on_call_list"]]
    assert len(on_list) <= 600
    assert (on_list.groupby("sim_advisor").size() <= 15).all()


def test_every_client_one_action_and_priority_0_to_100() -> None:
    df = _load_processed_actions()
    assert df["Customer ID"].is_unique
    assert df["recommended_action"].notna().all()
    assert (df["recommended_action"].str.len() > 0).all()
    assert (df["reason"].str.len() > 0).all()
    assert ((df["priority_score"] >= 0.0) & (df["priority_score"] <= 100.0)).all()


def test_reconnect_and_dormant_split() -> None:
    actions, _ = compute_actions(
        _sample_segmented_df(),
        category_shares_df=_sample_category_shares(),
        snapshot_date=pd.Timestamp("2011-12-10"),
    )
    idx = actions.set_index("Customer ID")
    assert "reconnect" in idx.loc["C9", "recommended_action"].lower()
    assert idx.loc["C7", "recommended_action"] == "No contact (suppress)"
    assert idx.loc["C8", "recommended_action"] == "Gentle re-engagement"


def test_fallback_never_contains_other() -> None:
    actions, _ = compute_actions(
        _sample_segmented_df(),
        category_shares_df=_sample_category_shares(),
        snapshot_date=pd.Timestamp("2011-12-10"),
    )
    idx = actions.set_index("Customer ID")
    assert idx.loc["C5", "recommended_action"] == "Welcome follow-up and deepen their preferred category"
    assert "other" not in idx.loc["C5", "reason"].lower()
    assert "Tableware & Dining" in idx.loc["C5", "reason"]
    assert idx.loc["C6", "recommended_action"] == "Welcome follow-up"


def test_rhythm_not_used_when_frequency_below_4() -> None:
    actions, _ = compute_actions(
        _sample_segmented_df(),
        category_shares_df=_sample_category_shares(),
        snapshot_date=pd.Timestamp("2011-12-10"),
        min_orders_for_rhythm=MIN_ORDERS_FOR_RHYTHM,
    )
    assert actions.loc[actions["frequency"] < 4, "overdue_ratio"].isna().all()
    assert actions.loc[actions["frequency"] < 4, "typical_gap"].isna().all()
    assert actions.loc[actions["frequency"] >= 4, "overdue_ratio"].notna().all()


def test_lapsing_reservation_gives_at_least_25_pct() -> None:
    snapshot = pd.Timestamp("2011-12-10")
    rows = []
    for i in range(12):
        rows.append(
            {
                "Customer ID": f"T{i}",
                "last_purchase": snapshot - pd.Timedelta(days=10),
                "recency": 10,
                "frequency": 30,
                "monetary": 50000.0 - i * 100,
                "avg_order_value": 1500.0,
                "tenure": 600,
                "segment": "Top clients",
                "sim_client_tier": "VIC (Top 5%)",
                "sim_advisor": "Advisor 01",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=60),
                "sim_preferred_category": "Tableware & Dining",
            }
        )
    for i in range(5):
        rows.append(
            {
                "Customer ID": f"L{i}",
                "last_purchase": snapshot - pd.Timedelta(days=200),
                "recency": 200,
                "frequency": 4,
                "monetary": 1200.0 - i * 50,
                "avg_order_value": 300.0,
                "tenure": 250,
                "segment": "Lapsing clients",
                "sim_client_tier": "Core Client",
                "sim_advisor": "Advisor 01",
                "sim_last_contact_date": snapshot - pd.Timedelta(days=60),
                "sim_preferred_category": "Tableware & Dining",
            }
        )
    actions, diag = compute_actions(pd.DataFrame(rows), snapshot_date=snapshot, weekly_capacity=8)
    on_list = actions.loc[actions["on_call_list"]]
    lapsing_count = int((on_list["segment"] == "Lapsing clients").sum())
    assert diag["advisors_triggered"] == 1
    assert lapsing_count / len(on_list) >= 0.25


def test_each_segment_label_assigned_once() -> None:
    cz = pd.DataFrame(
        [
            [0.1, 0.2, 0.3],
            [1.4, -1.0, -1.1],
            [-1.1, 1.8, 1.7],
            [-0.8, -0.4, -0.3],
            [0.8, -0.2, 0.1],
        ],
        columns=["recency", "frequency", "monetary"],
    )
    co = np.expm1(cz + 3.0)
    mapping, _ = assign_luxury_labels(co, cz)
    labels = list(mapping.values())
    assert len(labels) == 5
    assert len(set(labels)) == 5


def test_copurchase_intro_never_already_bought_5pct() -> None:
    df = _load_processed_actions()
    shares_path = PROJECT_ROOT / "data" / "processed" / "client_category_shares.csv"
    shares = pd.read_csv(shares_path)
    shares["Customer ID"] = shares["Customer ID"].astype(str)
    df["Customer ID"] = df["Customer ID"].astype(str)

    intros = df.loc[
        (df["segment"] == "New and promising")
        & (df["recommended_action"].str.startswith("Welcome follow-up and introduce "))
    ].merge(shares, on="Customer ID", how="left")
    assert len(intros) > 0
    for _, row in intros.iterrows():
        cat = row["suggested_category"]
        col = f"share_{cat}"
        assert float(row[col]) < MIN_CATEGORY_SHARE
