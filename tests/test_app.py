from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from src.predict import MODEL_PATH


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Run `python -m src.train` before app tests.")
def test_app_runs_and_valid_form_submission_shows_model_score():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    assert not app.exception
    submit_buttons = [button for button in app.button if "Generate model score" in button.label]
    assert submit_buttons, "Expected the prediction form submit button."
    submit_buttons[0].click().run()
    assert not app.exception
    assert any(m.label == "Model score" and m.value.endswith("%") for m in app.metric)
