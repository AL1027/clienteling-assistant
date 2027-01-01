"""Smoke test for Phase 5 Streamlit app using streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"


def test_streamlit_app_smoke() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception, f"App raised exception: {at.exception}"

    # Confirm the required proxy-data banner text is present.
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Demo built on a public retail dataset (UCI Online Retail II) with simulated client attributes. Not real luxury data." in markdown_text
    assert "No action in this tool is a discount or promotion." in markdown_text

    # Confirm the default advisor's call list dataframe has at most 15 rows.
    assert len(at.dataframe) >= 1
    call_list_df = at.dataframe[0].value
    assert len(call_list_df) <= 15


def test_call_list_renders_as_cards_with_at_most_15() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"

    # Call-list cards carry a rank bubble; the client-detail card does not.
    ranked_cards = sum(m.value.count('<div class="rank">') for m in at.markdown)
    assert 1 <= ranked_cards <= 15
