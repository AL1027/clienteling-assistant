"""Smoke tests for the Streamlit app (multi-page, top navigation) using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"

DEMO_NOTE = (
    "Demo built on a public retail dataset (UCI Online Retail II) with simulated client attributes. "
    "Not real luxury data."
)
BRAND_NOTE = "No action in this tool is a discount or promotion."


def _markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_home_page_loads_with_required_notes() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"

    text = _markdown(at)
    assert DEMO_NOTE in text
    assert BRAND_NOTE in text


def test_call_list_shows_at_most_15_ranked_tickets() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"

    # Call-list tickets carry a rank bubble; paused (hold) tickets do not.
    ranked = sum(m.value.count('<div class="t-rank">') for m in at.markdown)
    assert 1 <= ranked <= 15


def test_client_page_loads() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.switch_page("views/client.py").run()
    assert not at.exception, f"Client page raised exception: {at.exception}"
    assert any("Client profile" in m.value for m in at.markdown)


def test_portfolio_and_about_pages_load() -> None:
    for page in ("views/portfolio.py", "views/about.py"):
        at = AppTest.from_file(str(APP_PATH), default_timeout=60)
        at.run()
        at.switch_page(page).run()
        assert not at.exception, f"{page} raised exception: {at.exception}"
