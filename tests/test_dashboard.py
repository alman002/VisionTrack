"""Exercise the actual Streamlit script, including inference and session reuse."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from visiontrack.synthetic import FRAMES

ENTRYPOINT = Path(__file__).resolve().parents[1] / "app.py"


def click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_inspect_compare_scrub_reset() -> None:
    app = AppTest.from_file(ENTRYPOINT, default_timeout=90).run()
    assert not app.exception
    assert "result" not in app.session_state
    click(app, "Run demo")
    assert not app.error
    result = app.session_state["result"]
    assert result.events and result.video
    assert len(result.annotated) == FRAMES
    assert {"CSV", "JSON", "MP4"}.issubset({button.label for button in app.download_button})

    app.segmented_control(key="view_mode").set_value("Compare").run()
    assert not app.exception
    app.slider(key="frame_index").set_value(10).run()
    assert not app.exception
    assert any("Frame 10 " in item.value for item in app.caption)
    assert app.session_state["result"] is result

    click(app, "Reset")
    assert "result" not in app.session_state
    assert "source" not in app.session_state


def test_settings_and_invalid_upload() -> None:
    app = AppTest.from_file(ENTRYPOINT, default_timeout=90).run()
    click(app, "Settings")
    app.slider[0].set_value(37)
    app.segmented_control[0].set_value("Challenging")
    click(app, "Apply settings")
    assert app.session_state["config"].challenging
    assert app.session_state["config"].line == 0.37

    click(app, "Upload")
    app.file_uploader[0].set_value(("broken.mp4", b"broken", "video/mp4")).run()
    click(app, "Analyze clip")
    assert "Unable to analyze" in app.error[0].value
    assert "source" not in app.session_state
