"""API endpoint integration tests using uvicorn + Python stdlib urllib."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASE_URL = "http://127.0.0.1:8765"


@pytest.fixture(scope="module")
def api_server():
    """Start uvicorn on a test port and tear it down cleanly after tests."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8765"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        proc.terminate()
        raise RuntimeError("FastAPI test server failed to start within 15s.")

    try:
        yield BASE_URL
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def _get_json(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_health_endpoint(api_server: str) -> None:
    status, data = _get_json(f"{api_server}/health")
    assert status == 200
    assert data["status"] == "ok"
    assert data["clients_loaded"] == 5852


def test_segments_endpoint(api_server: str) -> None:
    status, data = _get_json(f"{api_server}/segments")
    assert status == 200
    assert data["count"] == 5
    names = {s["segment"] for s in data["segments"]}
    assert names == {
        "Top clients",
        "Lapsing clients",
        "Loyal regulars",
        "New and promising",
        "Dormant",
    }


def test_get_client_found_and_not_found(api_server: str) -> None:
    actions_df = pd.read_csv(PROCESSED_DIR / "client_actions.csv")
    sample_id = str(actions_df.iloc[0]["Customer ID"])

    status, body = _get_json(f"{api_server}/clients/{sample_id}")
    assert status == 200
    assert body["client_id"] == sample_id
    assert body["segment"] in {
        "Top clients",
        "Lapsing clients",
        "Loyal regulars",
        "New and promising",
        "Dormant",
    }
    assert isinstance(body["recommended_action"], str) and len(body["recommended_action"]) > 0
    assert isinstance(body["reason"], str) and len(body["reason"]) > 0

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{api_server}/clients/DOES_NOT_EXIST_999999", timeout=5)
    assert exc_info.value.code == 404


def test_suppressed_client_returns_null_priority(api_server: str) -> None:
    actions_df = pd.read_csv(PROCESSED_DIR / "client_actions.csv")
    suppressed = actions_df.loc[actions_df["recommended_action"] == "No contact (suppress)"]
    if suppressed.empty:
        return
    cid = str(suppressed.iloc[0]["Customer ID"])
    status, body = _get_json(f"{api_server}/clients/{cid}")
    assert status == 200
    assert body["priority_score"] is None
