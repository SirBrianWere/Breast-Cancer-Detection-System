import streamlit as st

from src import ui
from src.predict import ModelError, predict
from src.validation import FEATURE_NAMES, ValidationError

st.title("Prediction")
X, _ = ui.dataset()

st.subheader("1. Enter the measurements")
st.caption(
    "Sample records are public dataset examples from the test set. "
    "They are not real patients of this app."
)
columns = st.columns(len(ui.SAMPLES) + 1)
for column, (title, row) in zip(columns, ui.SAMPLES.items()):
    column.button(f"{title} sample", on_click=ui.load_sample, args=(row,), width="stretch")
columns[-1].button("Clear form", on_click=ui.clear_form, width="stretch")

with st.expander("Upload a record as CSV"):
    st.download_button(
        "Download a CSV template",
        X.loc[[ui.SAMPLES["Typical benign"]]].to_csv(index=False),
        "record_template.csv",
        "text/csv",
    )
    upload = st.file_uploader("One header row and one record", type="csv")
    if upload is not None and st.button("Fill the form from this file"):
        values, errors = ui.read_record(upload)
        if errors:
            st.error("**The file was not loaded:**\n\n" + "\n".join(f"- {e}" for e in errors))
        else:
            ui.fill_form(values)
            st.session_state.pop("sample", None)
            st.success("Form filled from the file.")

for tab, (group, names) in zip(st.tabs(list(ui.GROUPS)), ui.GROUPS.items()):
    with tab:
        left, right = st.columns(2)
        for index, name in enumerate(names):
            (left if index < 5 else right).number_input(
                name.capitalize(),
                value=None,
                format="%g",
                key=ui.key(name),
                placeholder="Enter a value",
                help=f"Dataset range: {X[name].min():g} to {X[name].max():g}",
            )

values = ui.current_values()
filled = sum(v is not None for v in values.values())
st.progress(filled / len(FEATURE_NAMES), text=f"{filled} of {len(FEATURE_NAMES)} values entered")

st.subheader("2. Get the result")
if st.button("Run prediction", type="primary"):
    st.session_state.pop("result", None)
    try:
        st.session_state["result"] = (values, predict(values))
    except ValidationError as error:
        shown = error.errors[:8]
        more = len(error.errors) - len(shown)
        text = "**Please fix the following:**\n\n" + "\n".join(f"- {e}" for e in shown)
        st.error(text + (f"\n- ...and {more} more" if more else ""))
    except ModelError as error:
        st.error(f"The model could not be used. {error}")

stored = st.session_state.get("result")
# Only show a result that belongs to the values currently in the form.
if stored and stored[0] == values:
    result = stored[1]
    malignant = result["probability_malignant"]
    benign = result["probability_benign"]
    box = st.error if result["label"] == "Malignant" else st.success
    box(f"### Predicted class: {result['label']}")

    left, right = st.columns(2)
    left.metric("Model score: malignant", f"{malignant:.1%}")
    left.progress(malignant)
    right.metric("Model score: benign", f"{benign:.1%}")
    right.progress(benign)
    st.caption(
        "The score reflects how strongly the forest's trees favour each class. "
        "It is not the probability that a person has cancer."
    )

    if max(malignant, benign) < ui.UNCERTAIN_BELOW:
        st.warning("Uncertain result: the two scores are close, so treat this prediction with extra caution.")

    sample = st.session_state.get("sample")
    if sample and sample["values"] == values:
        verdict = "agrees with" if sample["label"] == result["label"] else "**does not match**"
        st.info(
            f"Dataset record {sample['row']} is labelled **{sample['label']}**. "
            f"The model's prediction {verdict} that label."
        )

    unusual = ui.outside_training_range(values)
    if unusual:
        st.warning(
            "Some values are outside what the model was trained on, so the result "
            "may be unreliable:\n\n" + "\n".join(f"- {u}" for u in unusual)
        )

    with st.expander("Compare with typical values"):
        st.dataframe(ui.comparison_table(values).style.format("{:.4g}"), width="stretch")
        st.caption(
            "These are the features the model relies on most overall. "
            "The table does not explain this particular prediction."
        )

    st.download_button(
        "Download this result",
        ui.report_text(values, result),
        "prediction_record.txt",
        "text/plain",
    )
elif stored:
    st.info("The values changed. Select **Run prediction** again.")
