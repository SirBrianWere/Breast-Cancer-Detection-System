import os

import altair as alt
import pandas as pd
import streamlit as st

from src import ui
from src.predict import DEFAULT_MODEL_PATH, ModelError
from src.validation import FEATURE_NAMES

st.title("Model Information")

path = os.environ.get("BC_MODEL_PATH", str(DEFAULT_MODEL_PATH))
try:
    forest = ui.model()
    metrics, matrix = ui.test_metrics(path, os.path.getmtime(path))
except ModelError as error:
    st.error(f"The model could not be used. {error}")
    st.stop()

st.write(
    f"**RandomForestClassifier** with {forest.n_estimators} trees and "
    f"{forest.class_weight} class weights. Split: stratified 80/20, random seed 42."
)

st.subheader(f"Performance on {int(matrix.sum())} held-out records")
for column, (name, value) in zip(st.columns(len(metrics)), metrics.items()):
    column.metric(name, f"{value:.3f}" if name == "ROC-AUC" else f"{value:.1%}")
st.caption("Malignant is treated as the positive class.")

missed, false_alarms = int(matrix[0, 1]), int(matrix[1, 0])
st.info(
    f"**{missed} malignant** records were predicted benign (false negatives, the more "
    f"serious error). **{false_alarms} benign** records were predicted malignant "
    "(false positives)."
)

left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix")
    st.dataframe(
        pd.DataFrame(
            matrix,
            index=["Actual malignant", "Actual benign"],
            columns=["Predicted malignant", "Predicted benign"],
        ),
        width="stretch",
    )
    figure = ui.FIGURES / "confusion_matrix.png"
    if figure.is_file():
        st.image(str(figure), width="stretch")
with right:
    st.subheader("ROC curve")
    figure = ui.FIGURES / "roc_curve.png"
    if figure.is_file():
        st.image(str(figure), width="stretch")
    else:
        st.caption("Run `python -m src.evaluate_model` to create this figure.")

st.subheader("Features the model relies on most")
importance = pd.Series(forest.feature_importances_, index=FEATURE_NAMES, name="Importance").nlargest(10)
st.altair_chart(
    alt.Chart(importance.rename_axis("Feature").reset_index())
    .mark_bar(color="#0F6E6E")
    .encode(
        x=alt.X("Importance:Q"),
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
    ),
    width="stretch",
)
st.caption("Importance across the whole forest. Correlated features share credit, and it does not show cause.")

with st.expander("Exploratory charts from the dataset"):
    for file in ["feature_distributions_by_class.png",
                 "correlation_heatmap_mean_features.png",
                 "top_feature_target_correlation.png"]:
        if (ui.FIGURES / file).is_file():
            st.image(str(ui.FIGURES / file), width="stretch")
