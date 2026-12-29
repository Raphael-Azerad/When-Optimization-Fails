"""When Optimization Fails -- interactive companion.  Run:  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="When Optimization Fails", layout="wide", initial_sidebar_state="expanded")

pages = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/mechanism_explorer.py", title="Mechanism Explorer"),
    st.Page("pages/optimization_experiment.py", title="Optimization Experiment"),
    st.Page("pages/robustness_explorer.py", title="Robustness Explorer"),
    st.Page("pages/research_results.py", title="Research Results"),
]
st.navigation(pages).run()
