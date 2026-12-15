"""
Interactive simulator comparing a solo expert with a majority-vote committee.

Usage:
    > pip install -r requirements.txt
    > streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st

import committee as cmte

st.set_page_config(page_title="Committee vs. Authority", layout="wide")
st.title("Committee vs. Single Authority")
st.caption(
    "A solo expert with accuracy p_expert against a committee of n members, "
    "each with accuracy p_member, deciding by majority vote. Members' errors "
    "share a pairwise correlation rho (shared training, bias, cascades)."
)

# #############################################################################
# Controls
# #############################################################################

with st.sidebar:
    st.header("Parameters")
    expert_p = st.slider("Expert accuracy p_expert", 0.51, 0.99, 0.90, 0.01)
    member_p = st.slider("Member accuracy p_member", 0.51, 0.99, 0.70, 0.01)
    rho = st.slider("Error correlation rho", 0.0, 1.0, 0.0, 0.01)
    n = st.slider("Committee size n", 1, 51, 5, 1)
    st.header("Simulation")
    num_trials = st.select_slider(
        "Trials", options=[1_000, 5_000, 20_000, 50_000, 100_000], value=20_000
    )
    seed = st.number_input("Seed", min_value=0, value=0, step=1)


@st.cache_data
def _compare(
    expert_p: float, member_p: float, rho: float, n: int, trials: int, seed: int
) -> dict:
    return cmte.compare(
        expert_p, member_p, rho, n, num_trials=trials, seed=seed
    )


@st.cache_data
def _curve_over_n(member_p: float, rho: float, max_n: int) -> pd.DataFrame:
    sizes = np.arange(1, max_n + 1, 2)
    acc = [cmte.majority_accuracy(int(k), member_p, rho) for k in sizes]
    return pd.DataFrame({"n": sizes, "committee": acc})


@st.cache_data
def _curve_over_rho(member_p: float, n: int) -> pd.DataFrame:
    rhos = np.linspace(0.0, 1.0, 101)
    acc = [cmte.majority_accuracy(n, member_p, float(r)) for r in rhos]
    return pd.DataFrame({"rho": rhos, "committee": acc})


# #############################################################################
# Head-to-head
# #############################################################################

res = _compare(expert_p, member_p, rho, n, num_trials, int(seed))
gap = res["committee_exact"] - res["expert_exact"]

col1, col2, col3 = st.columns(3)
col1.metric(
    "Solo expert",
    f"{res['expert_exact']:.1%}",
    help=f"Simulated: {res['expert_sim']:.1%}",
)
col2.metric(
    f"Committee (n={n})",
    f"{res['committee_exact']:.1%}",
    delta=f"{gap:+.1%} vs expert",
    help=f"Simulated: {res['committee_sim']:.1%}",
)
if abs(gap) < 1e-4:
    verdict = "Tie"
elif gap > 0:
    verdict = "Committee wins"
else:
    verdict = "Expert wins"
col3.metric("Verdict", verdict)

st.caption(
    f"Exact values; simulated over {num_trials:,} trials: expert "
    f"{res['expert_sim']:.2%}, committee {res['committee_sim']:.2%} "
    f"(std. error <= {res['stderr']:.2%})."
)

rho_star = cmte.break_even_rho(n, member_p, expert_p)
if rho_star is not None:
    st.info(
        f"Break-even correlation rho* = {rho_star:.3f}: this committee beats "
        f"the expert only while rho < {rho_star:.3f}."
    )
elif cmte.majority_accuracy(n, member_p, 0.0) <= expert_p:
    st.warning(
        "Even fully independent members (rho = 0) cannot beat the expert at "
        "this committee size."
    )
else:
    st.success("The committee beats the expert at every correlation.")

# #############################################################################
# Sweeps
# #############################################################################

left, right = st.columns(2)

with left:
    st.subheader("Accuracy vs. committee size")
    by_n = _curve_over_n(member_p, rho, max(51, n))
    by_n["solo expert"] = expert_p
    st.line_chart(by_n, x="n", y=["committee", "solo expert"])
    st.caption(f"Odd n only, at rho = {rho:.2f}.")

with right:
    st.subheader("Accuracy vs. error correlation")
    by_rho = _curve_over_rho(member_p, n)
    by_rho["solo expert"] = expert_p
    st.line_chart(by_rho, x="rho", y=["committee", "solo expert"])
    st.caption(f"Committee of n = {n}.")
