"""
Interactive demo of DeGroot opinion dynamics in a deciding group.

Usage:
    > pip install -r requirements.txt
    > streamlit run src/degroot_app.py
"""

from typing import Dict, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import degroot as dgrt

st.set_page_config(page_title="DeGroot Opinion Dynamics", layout="wide")
st.title("DeGroot Opinion Dynamics")
st.caption(
    "Each agent starts from a noisy signal about a yes/no question (true state "
    "theta = +1, so a positive opinion is correct). Every round, each agent "
    "moves a fraction lambda of the way toward the average opinion of the "
    "agents it listens to. Opinions converge to a consensus in which agent i "
    "has influence pi_i. The group decides by majority vote on its current "
    "opinions."
)

# #############################################################################
# Controls
# #############################################################################

with st.sidebar:
    st.header("Group")
    n = st.slider("Group size n", 2, 30, 7, 1)
    member_p = st.slider("Member accuracy p_member", 0.51, 0.99, 0.70, 0.01)
    leader_p = st.slider(
        "Leader accuracy p_leader",
        0.51,
        0.99,
        0.70,
        0.01,
        help="Agent 0: the hub in hub-and-spoke, the root in hierarchical.",
    )
    rho = st.slider("Error correlation rho", 0.0, 0.95, 0.0, 0.01)
    st.header("Discussion")
    topology = st.selectbox("Topology", dgrt.TOPOLOGIES)
    social_weight = st.slider(
        "Social influence lambda",
        0.05,
        0.95,
        0.30,
        0.05,
        help="Weight an agent puts on others' opinions each round.",
    )
    trust = st.radio(
        "Trust among neighbors",
        dgrt.TRUST_RULES,
        horizontal=True,
        help="competence: trust each neighbor in proportion to its precision "
        "1 / sigma^2.",
    )
    num_rounds = st.slider("Discussion rounds T", 1, 50, 20, 1)
    st.header("Comparison")
    expert_p = st.slider("Solo expert accuracy", 0.51, 0.99, 0.90, 0.01)
    st.header("Simulation")
    num_trials = st.select_slider(
        "Trials", options=[1_000, 5_000, 20_000, 50_000], value=20_000
    )
    seed = st.number_input("Seed", min_value=0, value=0, step=1)

group_args = (n, member_p, leader_p, topology, social_weight, rho, trust)


def _group(
    n: int,
    member_p: float,
    leader_p: float,
    topology: str,
    social_weight: float,
    rho: float,
    trust: str,
) -> dgrt.DiscussionGroup:
    group = dgrt.make_group(
        n,
        member_p,
        leader_p=leader_p,
        topology=topology,
        social_weight=social_weight,
        rho=rho,
        trust=trust,
    )
    return group


@st.cache_data
def _summary(*args) -> Dict[str, object]:
    group = _group(*args)
    summary = {
        "influence": group.influence(),
        "n_eff": group.effective_voices(),
        "consensus": group.consensus_accuracy(),
        "optimal": group.optimal_pooling_accuracy(),
    }
    return summary


@st.cache_data
def _accuracy_by_round(
    args: Tuple, num_rounds: int, num_trials: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = _group(*args).accuracy_by_round(num_rounds, num_trials, rng)
    return acc


@st.cache_data
def _paths(
    args: Tuple, num_rounds: int, num_trials: int, seed: int
) -> np.ndarray:
    # Use a separate stream so these draws do not depend on the trial count.
    rng = np.random.default_rng([seed, 1])
    group = _group(*args)
    path = group.discuss(group.draw_signals(num_trials, rng), num_rounds)
    return path


summary = _summary(*group_args)
acc = _accuracy_by_round(group_args, num_rounds, num_trials, int(seed))

# #############################################################################
# Headline numbers
# #############################################################################

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Vote before discussion",
    f"{acc[0]:.1%}",
    help="Round 0: simultaneous majority vote on the raw signals.",
)
col2.metric(
    f"Vote after {num_rounds} rounds",
    f"{acc[-1]:.1%}",
    delta=f"{acc[-1] - acc[0]:+.1%} vs before",
)
col3.metric(
    "Consensus (rounds -> infinity)",
    f"{summary['consensus']:.1%}",
    help="Exact accuracy of the consensus the opinions converge to.",
)
col4.metric(
    "Effective voices",
    f"{summary['n_eff']:.1f} of {n}",
    help="1 / sum(pi_i^2): how many equally influential agents the consensus "
    "is worth.",
)
st.caption(
    f"Benchmarks: optimal pooling of the signals {summary['optimal']:.1%}, "
    f"solo expert {expert_p:.1%}. Simulated over {num_trials:,} discussions."
)

# #############################################################################
# One discussion and influence
# #############################################################################

left, right = st.columns(2)

with left:
    st.subheader("One discussion")
    one = _paths(group_args, num_rounds, 1, int(seed))[:, 0, :]
    traj = pd.DataFrame(one, columns=[f"agent {i}" for i in range(n)])
    traj["round"] = np.arange(num_rounds + 1)
    traj = traj.melt("round", var_name="agent", value_name="opinion")
    traj["role"] = np.where(traj["agent"] == "agent 0", "leader", "member")
    lines = (
        alt.Chart(traj)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("round:Q", title="round"),
            y=alt.Y("opinion:Q", title="opinion x_i(t)"),
            detail="agent:N",
            color=alt.Color("role:N", title=None),
            opacity=alt.condition(
                alt.datum.role == "leader", alt.value(1.0), alt.value(0.6)
            ),
            tooltip=[
                "agent:N",
                "round:Q",
                alt.Tooltip("opinion:Q", format=".2f"),
            ],
        )
    )
    boundary = (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(strokeDash=[4, 4], color="gray")
        .encode(y="y:Q")
    )
    st.altair_chart(lines + boundary, use_container_width=True)
    st.caption(
        "One random draw. Above the dashed line an agent votes correctly; the "
        "opinions converge to a common value."
    )

with right:
    st.subheader("Influence on the consensus")
    infl = pd.DataFrame(
        {
            "agent": [f"agent {i}" for i in range(n)],
            "influence": summary["influence"],
            "role": ["leader"] + ["member"] * (n - 1),
        }
    )
    bars = (
        alt.Chart(infl)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("agent:N", sort=None, title=None),
            y=alt.Y("influence:Q", title="influence pi_i"),
            color=alt.Color("role:N", title=None),
            tooltip=["agent:N", alt.Tooltip("influence:Q", format=".3f")],
        )
    )
    equal_share = (
        alt.Chart(pd.DataFrame({"y": [1.0 / n]}))
        .mark_rule(strokeDash=[4, 4], color="gray")
        .encode(y="y:Q")
    )
    st.altair_chart(bars + equal_share, use_container_width=True)
    note = (
        f"Dashed line: equal share 1/n = {1.0 / n:.3f}. Influence depends on "
        "the topology and trust rule, not on lambda, which only sets the speed."
    )
    if topology == "hub-and-spoke":
        # In a star, members hear only the leader, so `pi_0 = 1 - pi_0`.
        note += (
            " In hub-and-spoke the leader always holds half the influence, "
            "whatever the trust rule."
        )
    st.caption(note)

# #############################################################################
# Learning curve and opinion distribution
# #############################################################################

left, right = st.columns(2)

with left:
    st.subheader("Accuracy vs. discussion rounds")
    curve = pd.DataFrame(
        {
            "round": np.arange(num_rounds + 1),
            "majority vote": acc,
            "consensus limit": summary["consensus"],
            "optimal pooling": summary["optimal"],
            "solo expert": expert_p,
        }
    ).melt("round", var_name="series", value_name="accuracy")
    learning = (
        alt.Chart(curve)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("round:Q", title="round"),
            y=alt.Y("accuracy:Q", scale=alt.Scale(zero=False), title="accuracy"),
            color=alt.Color("series:N", title=None),
            # Dash the constant benchmarks so they differ by more than color.
            strokeDash=alt.condition(
                alt.datum.series == "majority vote",
                alt.value([1, 0]),
                alt.value([5, 4]),
            ),
            tooltip=[
                "series:N",
                "round:Q",
                alt.Tooltip("accuracy:Q", format=".1%"),
            ],
        )
    )
    st.altair_chart(learning, use_container_width=True)
    st.caption(
        "Round 0 is simultaneous voting. Dashed lines are exact benchmarks."
    )

with right:
    st.subheader("Opinion distribution")
    paths = _paths(group_args, num_rounds, 2_000, int(seed))
    before, after = paths[0].ravel(), paths[-1].ravel()
    edges = np.linspace(
        np.quantile(before, 0.005), np.quantile(before, 0.995), 41
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    dist = pd.DataFrame(
        {
            "opinion": np.concatenate([centers, centers]),
            "density": np.concatenate(
                [
                    np.histogram(before, edges, density=True)[0],
                    np.histogram(after, edges, density=True)[0],
                ]
            ),
            "when": ["round 0"] * len(centers)
            + [f"round {num_rounds}"] * len(centers),
        }
    )
    hist = (
        alt.Chart(dist)
        .mark_area(opacity=0.45, interpolate="step")
        .encode(
            x=alt.X("opinion:Q", title="opinion"),
            y=alt.Y("density:Q", title="density", stack=None),
            color=alt.Color("when:N", title=None, sort=None),
            tooltip=[
                "when:N",
                alt.Tooltip("opinion:Q", format=".2f"),
                alt.Tooltip("density:Q", format=".2f"),
            ],
        )
    )
    st.altair_chart(hist + boundary, use_container_width=True)
    st.caption(
        "All agents' opinions over 2,000 discussions. Discussion shrinks the "
        "spread; the share right of the dashed line is the share of correct "
        "individual votes."
    )
