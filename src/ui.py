import os
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.data_loader import load_data
from src.predict import DEFAULT_MODEL_PATH, load_model
from src.train_model import prepare_data
from src.validation import FEATURE_NAMES, ValidationError, validate_input

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"

DISCLAIMER = (
    "Educational prototype for a University of Nairobi AI Programming project. "
    "It is not a medical device and must not be used for diagnosis, screening "
    "or any personal health decision."
)

GROUPS = {
    "Mean": FEATURE_NAMES[:10],
    "Standard Error": FEATURE_NAMES[10:20],
    "Worst": FEATURE_NAMES[20:],
}

# Real records from the 20% test set, so the model never trained on them.
SAMPLES = {
    "Typical malignant": 343,
    "Typical benign": 428,
    "Hard case": 385,  # labelled malignant, but the model gets it wrong
}

# Below this score for the predicted class, the UI flags the result as uncertain.
# This is a display choice made for this app, not a clinical threshold.
UNCERTAIN_BELOW = 0.70


def key(name):
    return f"f_{name}"


def keep_form_values():
    """Streamlit forgets widget values on page change; re-assigning keeps them."""
    for name in FEATURE_NAMES:
        if key(name) in st.session_state:
            st.session_state[key(name)] = st.session_state[key(name)]


def current_values():
    return {name: st.session_state.get(key(name)) for name in FEATURE_NAMES}


@st.cache_data
def dataset():
    X, y, _, _ = load_data()
    return X, y


@st.cache_data
def training_data():
    X_train, _, y_train, _, _, _ = prepare_data()
    return X_train, y_train


def model():
    return load_model(os.environ.get("BC_MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def fill_form(values):
    for name in FEATURE_NAMES:
        st.session_state[key(name)] = float(values[name])


def load_sample(row):
    X, y = dataset()
    fill_form(X.loc[row])
    st.session_state["sample"] = {
        "row": row,
        "label": "Malignant" if y.loc[row] == 0 else "Benign",
        "values": current_values(),
    }


def clear_form():
    for name in FEATURE_NAMES:
        st.session_state[key(name)] = None
    st.session_state.pop("sample", None)
    st.session_state.pop("result", None)


def read_record(file):
    """Read a one-row CSV. Returns (values, errors); Agaw's validator does the checks."""
    try:
        frame = pd.read_csv(file)
    except Exception:
        return None, ["The file could not be read as a CSV."]
    if len(frame) != 1:
        return None, [f"The CSV must contain exactly one record; it has {len(frame)}."]
    values = {}
    for name, value in frame.iloc[0].items():
        try:
            values[str(name).strip()] = float(value)
        except (TypeError, ValueError):
            values[str(name).strip()] = value  # let the validator report it
    try:
        validate_input(values)
    except ValidationError as error:
        return None, error.errors
    return values, []


def outside_training_range(values):
    """Features whose value the model never saw during training."""
    X_train, _ = training_data()
    low, high = X_train.min(), X_train.max()
    return [
        f"{n}: {v:g} (training range {low[n]:g} to {high[n]:g})"
        for n, v in values.items()
        if not low[n] <= v <= high[n]
    ]


def comparison_table(values, top=8):
    """Compare the entered values with typical ones for the most important features."""
    X_train, y_train = training_data()
    importance = pd.Series(model().feature_importances_, index=FEATURE_NAMES)
    names = importance.nlargest(top).index
    medians = X_train.groupby(y_train).median()
    return pd.DataFrame(
        {
            "Your value": [values[n] for n in names],
            "Typical benign (median)": medians.loc[1, names].to_numpy(),
            "Typical malignant (median)": medians.loc[0, names].to_numpy(),
        },
        index=pd.Index(names, name="Feature"),
    )


def report_text(values, result):
    lines = [
        "Breast Cancer Detection System - prediction record",
        DISCLAIMER,
        "",
        f"Predicted class: {result['label']}",
        f"Model score, malignant: {result['probability_malignant']:.1%}",
        f"Model score, benign: {result['probability_benign']:.1%}",
        "",
        "Input values:",
    ]
    lines += [f"  {name}: {values[name]:g}" for name in FEATURE_NAMES]
    return "\n".join(lines) + "\n"


@st.cache_data
def test_metrics(model_path, modified):
    """Score the saved model on Kerry's held-out split (malignant = positive class)."""
    _, X_test, _, y_test, _, _ = prepare_data()
    forest = load_model(model_path)
    predicted = forest.predict(X_test)
    scores = dict(zip(forest.classes_, forest.predict_proba(X_test).T))
    return {
        "Accuracy": accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, pos_label=0),
        "Recall (sensitivity)": recall_score(y_test, predicted, pos_label=0),
        "Specificity": recall_score(y_test, predicted, pos_label=1),
        "F1-score": f1_score(y_test, predicted, pos_label=0),
        "ROC-AUC": roc_auc_score(y_test == 0, scores[0]),
    }, confusion_matrix(y_test, predicted, labels=[0, 1])
