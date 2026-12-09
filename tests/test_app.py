from pathlib import Path
import time

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).parents[1]


def test_coin_app_renders_example_result() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    app.run()

    assert not app.exception
    assert len(app.selectbox) >= 1
    assert len(app.metric) >= 1


def test_difference_game_renders_and_starts() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.segmented_control(key="app_feature").set_value("틀린 그림 찾기").run()

    assert not app.exception
    assert app.title[0].value == "틀린 그림 찾기"
    assert app.button(key="start_difference_game").label == "게임 시작"

    app.button(key="start_difference_game").click().run()

    assert not app.exception
    assert app.session_state["difference_game_state"]["deadline"] is not None


def test_difference_game_timeout_shows_one_warning() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.segmented_control(key="app_feature").set_value("틀린 그림 찾기").run()
    app.button(key="start_difference_game").click().run()
    app.session_state["difference_game_state"]["deadline"] = time.time() - 1
    app.run()

    assert not app.exception
    assert len(app.warning) == 1
    assert app.warning[0].value == "시간이 끝났습니다. 정답을 표시합니다."
