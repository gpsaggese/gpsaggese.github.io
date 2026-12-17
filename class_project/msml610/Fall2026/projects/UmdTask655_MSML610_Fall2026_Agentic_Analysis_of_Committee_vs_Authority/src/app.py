"""
Interactive simulator comparing a solo expert with a majority-vote committee.

Usage:
    > pip install -r requirements.txt
    > streamlit run src/app.py
"""

from typing import Tuple

import altair as alt
import committee as cmte
import numpy as np
import pandas as pd
import streamlit as st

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
    st.header("Coordination cost")
    time_per_member = st.select_slider(
        "Time per member c",
        options=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
        value=0.01,
        help="Decision time T(n) = 1 + c * n, relative to the fixed time "
        "every decision takes.",
    )
    st.header("Simulation")
    num_trials = st.select_slider(
        "Trials", options=[1_000, 5_000, 20_000, 50_000, 100_000], value=20_000
    )
    seed = st.number_input("Seed", min_value=0, value=0, step=1)


@st.cache_data
def _compare(
    expert_p: float, member_p: float, rho: float, n: int, trials: int, seed: int
) -> dict:
    return cmte.compare(expert_p, member_p, rho, n, num_trials=trials, seed=seed)


@st.cache_data
def _curve_over_n_log(
    member_p: float, rho: float, max_n: int, *, num_points: int = 60
) -> pd.DataFrame:
    # Space the sizes evenly on a log axis from 1 to `max_n`, then round each to
    # the nearest odd number (even sizes zigzag because ties are coin flips).
    raw = np.geomspace(1, max_n, num_points)
    sizes = 2 * np.round((raw - 1) / 2).astype(int) + 1
    largest_odd = max_n if max_n % 2 else max_n - 1
    sizes = np.unique(np.minimum(sizes, largest_odd))
    acc = [cmte.majority_accuracy(int(k), member_p, rho) for k in sizes]
    return pd.DataFrame({"n": sizes, "committee": acc})


@st.cache_data
def _curve_over_n_linear(
    member_p: float, rho: float, max_n: int
) -> pd.DataFrame:
    sizes = np.arange(1, max_n + 1, 2)
    acc = [cmte.majority_accuracy(int(k), member_p, rho) for k in sizes]
    return pd.DataFrame({"n": sizes, "committee": acc})


@st.cache_data
def _curve_over_rho(member_p: float, n: int) -> pd.DataFrame:
    rhos = np.linspace(0.0, 1.0, 101)
    acc = [cmte.majority_accuracy(n, member_p, float(r)) for r in rhos]
    return pd.DataFrame({"rho": rhos, "committee": acc})


@st.cache_data
def _optimal_size(
    member_p: float, rho: float, time_per_member: float
) -> Tuple[int, float]:
    return cmte.optimal_committee_size(
        member_p, rho, time_per_member=time_per_member
    )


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
    by_n = _curve_over_n_log(member_p, rho, 10_000)
    by_n["solo expert"] = expert_p
    # `st.line_chart` has no log scale, so draw the chart with Altair.
    by_n_long = by_n.melt("n", var_name="decision-maker", value_name="accuracy")
    chart = (
        alt.Chart(by_n_long)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X(
                "n:Q", scale=alt.Scale(type="log"), title="committee size n"
            ),
            y=alt.Y("accuracy:Q", scale=alt.Scale(zero=False), title="accuracy"),
            color=alt.Color("decision-maker:N", title=None),
            # Dash the expert's line so the series differ by more than color.
            strokeDash=alt.StrokeDash("decision-maker:N", legend=None),
            tooltip=[
                "decision-maker:N",
                "n:Q",
                alt.Tooltip("accuracy:Q", format=".1%"),
            ],
        )
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(f"Odd sizes n = 1 to 9,999 (log scale), at rho = {rho:.2f}.")
    by_n = _curve_over_n_linear(member_p, rho, max(51, n))
    by_n["solo expert"] = expert_p
    st.line_chart(by_n, x="n", y=["committee", "solo expert"])
    st.caption(f"Odd n only, at rho = {rho:.2f}.")

with right:
    st.subheader("Accuracy vs. error correlation")
    by_rho = _curve_over_rho(member_p, n)
    by_rho["solo expert"] = expert_p
    st.line_chart(by_rho, x="rho", y=["committee", "solo expert"])
    st.caption(f"Committee of n = {n}.")

# #############################################################################
# Coordination cost
# #############################################################################

st.subheader("Quality per unit time")
st.caption(
    f"Decision time grows linearly with group size: T(n) = 1 + {time_per_member}"
    " * n. Quality per unit time is accuracy / T(n); the solo expert takes "
    "T(1)."
)


def _decision_time(k: int) -> float:
    return cmte.decision_time(k, time_per_member=time_per_member)


expert_qpt = expert_p / _decision_time(1)
committee_qpt = res["committee_exact"] / _decision_time(n)
best_n, best_qpt = _optimal_size(member_p, rho, time_per_member)

qcol1, qcol2, qcol3 = st.columns(3)
qcol1.metric("Solo expert", f"{expert_qpt:.3f}")
qcol2.metric(
    f"Committee (n={n})",
    f"{committee_qpt:.3f}",
    delta=f"{committee_qpt - expert_qpt:+.3f} vs expert",
)
qcol3.metric(
    "Best committee size",
    f"n = {best_n}",
    delta=f"{best_qpt - expert_qpt:+.3f} vs expert",
    help=f"Quality per unit time at n = {best_n}: {best_qpt:.3f}",
)

# Reuse the accuracy sweep and divide by each size's decision time.
by_n_qpt = pd.DataFrame(
    {
        "n": by_n["n"],
        "committee": by_n["committee"] / by_n["n"].map(_decision_time),
        "solo expert": expert_qpt,
    }
)
by_n_qpt_long = by_n_qpt.melt(
    "n", var_name="decision-maker", value_name="quality per unit time"
)
x_log = alt.X("n:Q", scale=alt.Scale(type="log"), title="committee size n")
qpt_lines = (
    alt.Chart(by_n_qpt_long)
    .mark_line(strokeWidth=2)
    .encode(
        x=x_log,
        y=alt.Y("quality per unit time:Q", title="accuracy / T(n)"),
        color=alt.Color("decision-maker:N", title=None),
        strokeDash=alt.StrokeDash("decision-maker:N", legend=None),
        tooltip=[
            "decision-maker:N",
            "n:Q",
            alt.Tooltip("quality per unit time:Q", format=".3f"),
        ],
    )
)
# Mark the best committee size.
best = pd.DataFrame(
    {
        "n": [best_n],
        "quality per unit time": [best_qpt],
        "label": [f"best n = {best_n}"],
    }
)
best_point = (
    alt.Chart(best)
    .mark_point(size=90, filled=True, color="black")
    .encode(
        x=x_log,
        y="quality per unit time:Q",
        tooltip=["n:Q", alt.Tooltip("quality per unit time:Q", format=".3f")],
    )
)
best_label = best_point.mark_text(align="left", dx=8, dy=-8).encode(
    text="label:N"
)
st.altair_chart(qpt_lines + best_point + best_label, use_container_width=True)
st.caption(
    f"Odd sizes n = 1 to 9,999 (log scale), at rho = {rho:.2f}. The best size "
    "is searched over every odd n."
)
