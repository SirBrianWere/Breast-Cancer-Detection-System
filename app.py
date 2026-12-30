"""Streamlit entry point. 
Run from the project root:  streamlit run app.py
"""

import streamlit as st

from src import ui

st.set_page_config(page_title="Breast Cancer Detection System", page_icon="🔬", layout="wide")
ui.keep_form_values()

page = st.navigation(
    [
        st.Page("views/home.py", title="Home / About", icon="🏠", default=True),
        st.Page("views/prediction.py", title="Prediction", icon="🧪"),
        st.Page("views/model_info.py", title="Model Information", icon="📊"),
    ]
)

st.warning(ui.DISCLAIMER, icon="⚠️")
page.run()
