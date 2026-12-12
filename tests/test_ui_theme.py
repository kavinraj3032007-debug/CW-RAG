"""Frontend theme tests verifying the Sage Green & Warm Cream light palette."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import config
from ui_theme import SAGE_CREAM_CSS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_streamlit_config_uses_light_sage_cream_palette():
    toml_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(
        encoding="utf-8"
    )
    assert 'base = "light"' in toml_text
    assert 'primaryColor = "#8B9A6E"' in toml_text
    assert 'backgroundColor = "#F7F2EB"' in toml_text
    assert 'secondaryBackgroundColor = "#EAE2D6"' in toml_text
    assert 'codeBackgroundColor = "#EEEEEE"' in toml_text


def test_ui_theme_css_contains_exact_palette():
    for color in ("#8B9A6E", "#F7F2EB", "#EAE2D6", "#EEEEEE"):
        assert color in SAGE_CREAM_CSS


def test_app_renders_with_sage_cream_theme_across_reruns(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(config, "CHAT_DB_PATH", tmp_path / "theme_test.db")

    at = AppTest.from_file(PROJECT_ROOT / "app.py")
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert any("#8B9A6E" in m.value and "#F7F2EB" in m.value for m in at.markdown)

    # Trigger a rerun by creating a new chat and ensure theme remains injected
    new_btn = next(b for b in at.sidebar.button if b.key == "sidebar_new_chat")
    new_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    assert any("#8B9A6E" in m.value and "#EAE2D6" in m.value for m in at.markdown)
