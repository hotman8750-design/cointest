from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).parents[1]


def test_coin_app_renders_example_result() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    app.run()

    assert not app.exception
    assert len(app.selectbox) >= 1
    assert len(app.metric) >= 1
