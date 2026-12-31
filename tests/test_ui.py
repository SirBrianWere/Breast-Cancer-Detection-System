"""UI tests for the Streamlit app."""
import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import ui
from src.validation import FEATURE_NAMES

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def open_page(name=None):
    app = AppTest.from_file(APP, default_timeout=60).run()
    if name:
        app.switch_page(f"views/{name}.py").run()
    assert not app.exception
    return app


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


@pytest.mark.parametrize("page", [None, "prediction", "model_info"])
def test_every_page_shows_the_disclaimer(page):
    assert any("not a medical device" in w.value for w in open_page(page).warning)


@pytest.mark.parametrize("sample, label", [("Typical malignant", "Malignant"),
                                           ("Typical benign", "Benign")])
def test_sample_record_prediction(sample, label):
    app = open_page("prediction")
    click(app, f"{sample} sample")
    click(app, "Run prediction")
    boxes = list(app.error) + list(app.success)
    assert any(f"Predicted class: {label}" in box.value for box in boxes)


def test_hard_case_is_reported_honestly():
    app = open_page("prediction")
    click(app, "Hard case sample")
    click(app, "Run prediction")
    assert any("does not match" in i.value for i in app.info)
    assert any("Uncertain" in w.value for w in app.warning)


def test_empty_form_shows_errors():
    app = open_page("prediction")
    click(app, "Run prediction")
    assert "a value is required" in app.error[0].value


def test_negative_value_is_rejected():
    app = open_page("prediction")
    click(app, "Typical benign sample")
    app.number_input(key="f_mean radius").set_value(-1.0).run()
    click(app, "Run prediction")
    assert "cannot be negative" in app.error[0].value


def test_old_result_is_hidden_after_an_edit():
    app = open_page("prediction")
    click(app, "Typical benign sample")
    click(app, "Run prediction")
    app.number_input(key="f_mean radius").set_value(20.0).run()
    assert not any("Predicted class" in s.value for s in app.success)
    assert any("values changed" in i.value for i in app.info)


def test_form_survives_page_change():
    app = open_page("prediction")
    click(app, "Typical benign sample")
    before = app.number_input(key="f_mean radius").value
    app.switch_page("views/model_info.py").run()
    app.switch_page("views/prediction.py").run()
    assert app.number_input(key="f_mean radius").value == before


def csv(header, row):
    return io.StringIO(",".join(header) + "\n" + ",".join(row) + "\n")


def test_csv_upload_rules():
    values, errors = ui.read_record(csv(FEATURE_NAMES, ["1"] * 30))
    assert not errors and len(values) == 30
    _, errors = ui.read_record(csv(FEATURE_NAMES, ["abc"] + ["1"] * 29))
    assert errors == ["mean radius: must be a number."]
    _, errors = ui.read_record(csv(FEATURE_NAMES[1:], ["1"] * 29))
    assert errors == ["mean radius: a value is required."]
