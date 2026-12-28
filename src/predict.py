"""Load the saved Random Forest once and make predictions."""
import os
from functools import lru_cache
from pathlib import Path

import joblib

from src.validation import FEATURE_NAMES, validate_input

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "breast_cancer_rf.joblib"

# scikit-learn's encoding for this dataset
MALIGNANT, BENIGN = 0, 1


class ModelError(RuntimeError):
    """Raised when the model file is missing or does not match the contract."""


@lru_cache(maxsize=None)
def load_model(path):
    """Load and check the model. Cached, so each path is read only once."""
    if not Path(path).is_file():
        raise ModelError(f"Model file not found: {path}")
    model = joblib.load(path)
    if list(getattr(model, "feature_names_in_", [])) != FEATURE_NAMES:
        raise ModelError("Model feature names or order do not match the contract.")
    if list(model.classes_) != [MALIGNANT, BENIGN]:
        raise ModelError("Model classes must be 0 (malignant) and 1 (benign).")
    return model


def predict(features):
    """Predict from a dict of the 30 features.

    Returns {"label", "probability_malignant", "probability_benign"}.
    Raises ValidationError (bad input) or ModelError (bad model file).
    """
    frame = validate_input(features)
    path = os.environ.get("BC_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    model = load_model(path)

    probabilities = dict(zip(model.classes_, model.predict_proba(frame)[0]))
    predicted = model.predict(frame)[0]
    return {
        "label": "Malignant" if predicted == MALIGNANT else "Benign",
        "probability_malignant": float(probabilities[MALIGNANT]),
        "probability_benign": float(probabilities[BENIGN]),
    }
