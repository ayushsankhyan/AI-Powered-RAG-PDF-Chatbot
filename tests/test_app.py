"""Smoke test of the Streamlit UI in offline mode with Streamlit's AppTest harness."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_ui_answers_offline_after_loading_samples(monkeypatch):
    for var in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("fake").run()
    assert not at.exception
    next(b for b in at.button if "sample" in b.label).click().run()
    assert at.tabs[1].metric[0].value == "3"
    at.chat_input[0].set_value("What is the payload capacity of the R7?").run()
    assert not at.exception
    assert any("600 kg" in m.value for m in at.markdown)
