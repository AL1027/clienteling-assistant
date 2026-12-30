"""Phase 6: FastAPI Service for the Luxury Clienteling Assistant.

Exposes precomputed clienteling recommendations over HTTP+JSON so a CRM or
store-advisor tablet can query individual client actions or segment summaries:
  - GET /health
  - GET /clients/{client_id}
  - GET /segments
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

app = FastAPI(
    title="Luxury Clienteling Assistant API",
    description="Explainable RFM segmentation and Next Best Action API (proxy retail dataset + simulated client attributes).",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def _load_actions() -> pd.DataFrame:
    path = PROCESSED_DIR / "client_actions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing processed file: {path}")
    df = pd.read_csv(path)
    df["Customer ID"] = df["Customer ID"].astype(str)
    return df.set_index("Customer ID", drop=False)


@lru_cache(maxsize=1)
def _load_segments() -> list[dict[str, Any]]:
    path = PROCESSED_DIR / "segment_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing processed file: {path}")
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and number of loaded client records."""
    actions_df = _load_actions()
    return {
        "status": "ok",
        "clients_loaded": int(len(actions_df)),
        "note": "Demo built on UCI Online Retail II proxy dataset with simulated sim_* attributes.",
    }


@app.get("/clients/{client_id}")
def get_client(client_id: str) -> dict[str, Any]:
    """Return segment, priority, recommended action, Hold flag, and reason for one client."""
    actions_df = _load_actions()
    key = str(client_id).strip()
    if key not in actions_df.index:
        raise HTTPException(status_code=404, detail=f"Client '{key}' not found.")

    row = actions_df.loc[key]
    rank_val = None if pd.isna(row["call_list_rank"]) else int(row["call_list_rank"])
    is_suppressed = row["recommended_action"] == "No contact (suppress)"

    return {
        "client_id": str(row["Customer ID"]),
        "segment": str(row["segment"]),
        "priority_score": None if is_suppressed else float(row["priority_score"]),
        "recommended_action": str(row["recommended_action"]),
        "reason": str(row["reason"]),
        "hold_flag": bool(row["hold_flag"]),
        "on_call_list": bool(row["on_call_list"]),
        "call_list_rank": rank_val,
        "sim_advisor": str(row["sim_advisor"]),
        "recency_days": int(row["recency"]),
        "frequency_orders": int(row["frequency"]),
        "monetary_gbp": float(row["monetary"]),
    }


@app.get("/segments")
def get_segments() -> dict[str, Any]:
    """Return the precomputed luxury segment summary table."""
    segments = _load_segments()
    return {
        "count": len(segments),
        "segments": segments,
    }
