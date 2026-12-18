"""
Interactive app comparing committees with a single authority.

The app has one tab per model, each with its own sidebar of parameters:
- `committee_app.py`: majority-vote committee vs. a solo expert
- `degroot_app.py`: DeGroot opinion dynamics in a deciding group
- `network_app.py`: adversaries placed in three example networks

Usage:
    > pip install -r requirements.txt
    > streamlit run src/app.py
"""

import streamlit as st

st.set_page_config(page_title="Committee vs. Authority", layout="wide")

# Show the pages as tabs across the top. Only the selected page runs, so each
# page keeps its own sidebar and the pages' widgets never clash.
pages = [
    st.Page("committee_app.py", title="Committee vs. Authority", default=True),
    st.Page("degroot_app.py", title="DeGroot Opinion Dynamics"),
    st.Page("network_app.py", title="Adversaries in Networks"),
]
st.navigation(pages, position="top").run()
