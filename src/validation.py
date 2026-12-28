"""Check user input before it reaches the model."""
import math
from numbers import Real

import pandas as pd

_MEASURES = [
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave points", "symmetry", "fractal dimension",
]

# Exact column order used by the model: all means, then errors, then worst.
FEATURE_NAMES = (
    [f"mean {m}" for m in _MEASURES]
    + [f"{m} error" for m in _MEASURES]
    + [f"worst {m}" for m in _MEASURES]
)


class ValidationError(ValueError):
    """Raised for bad input. `errors` is a list of messages for the UI."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def validate_input(features):
    """Return a one-row DataFrame in model column order, or raise ValidationError."""
    if not isinstance(features, dict):
        raise ValidationError(["Input must be a dictionary of feature names and values."])

    errors = [f"Unknown feature: {name}" for name in features if name not in FEATURE_NAMES]
    row = {}

    for name in FEATURE_NAMES:
        if name not in features or features[name] is None:
            errors.append(f"{name}: a value is required.")
            continue
        value = features[name]
        # bool counts as a number in Python, so reject it explicitly
        if isinstance(value, bool) or not isinstance(value, Real):
            errors.append(f"{name}: must be a number.")
            continue
        value = float(value)
        if not math.isfinite(value):
            errors.append(f"{name}: must be a finite number (not NaN or infinity).")
        elif value < 0:
            errors.append(f"{name}: cannot be negative.")
        else:
            row[name] = value

    if errors:
        raise ValidationError(errors)
    return pd.DataFrame([row], columns=FEATURE_NAMES)
