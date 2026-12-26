import joblib
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from src import predict as backend
from src.validation import FEATURE_NAMES, ValidationError, validate_input

X, y = load_breast_cancer(as_frame=True, return_X_y=True)


def sample(row=0):
    return X.iloc[row].to_dict()


@pytest.fixture
def dummy_model(tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    joblib.dump(RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y), path)
    monkeypatch.setenv("BC_MODEL_PATH", str(path))


def test_names_match_dataset():
    assert FEATURE_NAMES == list(X.columns)


def test_order_is_fixed_even_if_input_is_shuffled():
    shuffled = dict(reversed(list(sample().items())))
    assert list(validate_input(shuffled).columns) == FEATURE_NAMES


@pytest.mark.parametrize("bad", [None, "12", True, float("nan"), float("inf"), -1])
def test_rejects_bad_values(bad):
    features = sample()
    features["mean radius"] = bad
    with pytest.raises(ValidationError):
        validate_input(features)


def test_rejects_missing_and_extra_features():
    features = sample()
    del features["mean area"]
    features["age"] = 40
    with pytest.raises(ValidationError) as info:
        validate_input(features)
    assert len(info.value.errors) == 2


def test_zero_is_allowed():
    features = sample()
    features["mean concavity"] = 0
    validate_input(features)


def test_predict_output(dummy_model):
    result = backend.predict(sample(0))  # row 0 is malignant
    assert result["label"] == "Malignant"
    assert result["probability_malignant"] + result["probability_benign"] == pytest.approx(1)


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("BC_MODEL_PATH", str(tmp_path / "nope.joblib"))
    with pytest.raises(backend.ModelError):
        backend.predict(sample())


@pytest.mark.skipif(not backend.DEFAULT_MODEL_PATH.is_file(), reason="real model not ready")
def test_real_model_labels(monkeypatch):
    monkeypatch.delenv("BC_MODEL_PATH", raising=False)
    assert backend.predict(sample(0))["label"] == "Malignant"
    assert backend.predict(sample(19))["label"] == "Benign"
