"""The legal pages exist, render, and carry the notices the data providers require."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from econlab import legal

ROOT = Path(__file__).resolve().parent.parent


def test_legal_pages_are_in_the_menu():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for path in legal.PAGES.values():
        assert (ROOT / path).exists()
        assert f'"{path}"' in app


def test_required_provider_notices():
    text = " ".join(legal.REQUIRED_NOTICES)
    for needle in ("FRED® API", "Bureau of Economic Analysis (BEA) Data API",
                   "Census Bureau Data API", "BLS.gov cannot vouch"):
        assert needle in text


@pytest.mark.parametrize("name", list(legal.PAGES))
def test_legal_page_renders(name):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.switch_page(legal.PAGES[name])
    at.run()
    assert not at.exception
    body = " ".join(m.value for m in at.markdown)
    if name in ("privacy", "terms"):
        assert legal.OPERATOR in body
    assert "Last updated" in " ".join(c.value for c in at.caption)


def test_no_google_fonts():
    ui = (ROOT / "econlab" / "ui.py").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in ui
    assert (ROOT / "static" / "fonts" / "inter-latin.woff2").exists()
