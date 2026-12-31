import streamlit as st

from src import ui

st.title("Breast Cancer Detection System")
st.write(
    "This app classifies a breast mass sample as **malignant** or **benign** from "
    "30 measurements of its cell nuclei, using a single **Random Forest** classifier."
)

X, y = ui.dataset()
a, b, c, d = st.columns(4)
a.metric("Records", len(X))
b.metric("Features", X.shape[1])
c.metric("Malignant", int((y == 0).sum()))
d.metric("Benign", int((y == 1).sum()))

left, right = st.columns(2)
with left:
    st.subheader("The dataset")
    st.write(
        "Breast Cancer Wisconsin (Diagnostic). The measurements were computed from "
        "digitised images of fine-needle aspirates. Ten characteristics of each "
        "nucleus are summarised three ways: **mean**, **standard error** and "
        "**worst** (largest)."
    )
    st.subheader("The model")
    st.write(
        "A Random Forest of 300 decision trees, trained on 80% of the records and "
        "tested on the remaining 20%. The trees are one algorithm working together, "
        "not several different models."
    )
with right:
    st.subheader("How to use it")
    st.markdown(
        "1. Open **Prediction**.\n"
        "2. Load a sample record, upload a CSV or type all 30 values.\n"
        "3. Select **Run prediction**.\n"
        "4. Read the class, the model scores and any notes."
    )
    st.subheader("Limitations")
    st.markdown(
        "- Only 569 records, from one institution.\n"
        "- Works on measurements, not on images or scans.\n"
        "- The model can be wrong, including missing a malignant sample.\n"
        "- Not tested or approved for clinical use."
    )

figure = ui.FIGURES / "class_distribution.png"
if figure.is_file():
    st.image(str(figure), caption="Class distribution in the dataset", width=600)
