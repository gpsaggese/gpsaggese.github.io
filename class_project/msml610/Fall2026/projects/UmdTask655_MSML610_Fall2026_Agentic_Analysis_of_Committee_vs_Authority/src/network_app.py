"""
Interactive demo of adversaries hidden in a discussing group.

This is a page of the app in `app.py`. Usage:
    > pip install -r requirements.txt
    > streamlit run src/app.py
"""

import functools
from typing import Dict, Set, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import degroot as dgrt
import network_layout as ntwlay

# Networks shown, left to right.
_TOPOLOGIES = ("fully connected", "hierarchical", "hub-and-spoke")
# Size of the worst-case attack: adversaries as a share of the honest agents,
# in the middle of 20-25%.
_ADVERSARY_SHARE = 0.225
# Name of the click selection in each network chart.
_PICK = "pick"

st.title("Adversaries in Networks")
st.caption(
    "Each network is a group of N agents discussing a yes/no question as in "
    "the DeGroot tab, with equal trust and independent signals. Click an agent "
    "to turn it into an adversary: it always holds the wrong opinion, never "
    "listens to anyone, and votes wrong, while the honest agents keep trusting "
    "it. After T rounds every agent votes and the group follows the majority. "
    "Color is each agent's chance of voting correctly: blue likely right, gray "
    "a coin flip, red likely wrong. Adversaries are squares."
)

# #############################################################################
# Controls
# #############################################################################

with st.sidebar:
    st.header("Networks")
    n = st.slider("Group size N", 10, 15, 12, 1)
    member_p = st.slider("Agent accuracy p", 0.51, 0.99, 0.70, 0.01)
    social_weight = st.slider(
        "Social influence lambda",
        0.05,
        0.95,
        0.30,
        0.05,
        help="Weight an agent puts on others' opinions each round.",
    )
    num_rounds = st.slider("Discussion rounds T", 0, 30, 5, 1)
    st.header("Simulation")
    num_trials = st.select_slider(
        "Trials", options=[1_000, 5_000, 20_000], value=5_000
    )
    seed = st.number_input("Seed", min_value=0, value=0, step=1)

params = (n, member_p, social_weight, num_rounds, num_trials, int(seed))


# #############################################################################
# Simulation
# #############################################################################


def _group(
    topology: str, n: int, member_p: float, social_weight: float
) -> dgrt.DiscussionGroup:
    group = dgrt.make_group(
        n,
        member_p,
        leader_p=member_p,
        topology=topology,
        social_weight=social_weight,
        rho=0.0,
    )
    return group


@st.cache_data
def _signals(n: int, member_p: float, num_trials: int, seed: int) -> np.ndarray:
    # The signals do not depend on the topology: draw them once and score every
    # network and placement on them.
    group = _group("fully connected", n, member_p, 0.5)
    signals = group.draw_signals(num_trials, np.random.default_rng(seed))
    return signals


@st.cache_data
def _accuracy(
    topology: str,
    n: int,
    member_p: float,
    social_weight: float,
    num_rounds: int,
    num_trials: int,
    seed: int,
    adversaries: Tuple[int, ...],
) -> Tuple[float, np.ndarray]:
    group = _group(topology, n, member_p, social_weight)
    signals = _signals(n, member_p, num_trials, seed)
    acc_and_votes = dgrt.accuracy_with_adversaries(
        group, adversaries, signals, num_rounds
    )
    return acc_and_votes


@st.cache_data
def _worst(
    topology: str,
    n: int,
    member_p: float,
    social_weight: float,
    num_rounds: int,
    num_trials: int,
    seed: int,
    num_adversaries: int,
) -> Tuple[int, ...]:
    group = _group(topology, n, member_p, social_weight)
    signals = _signals(n, member_p, num_trials, seed)
    placement, _ = dgrt.worst_adversaries(
        group, num_adversaries, signals, num_rounds
    )
    return placement


def _num_worst_adversaries(n: int) -> int:
    """
    Pick how many adversaries the worst case uses.

    :param n: group size
    :return: `k` whose ratio to the honest agents `k / (n - k)` is closest to
        `_ADVERSARY_SHARE`
    """
    k = min(range(1, n), key=lambda k: abs(k / (n - k) - _ADVERSARY_SHARE))
    return k


# #############################################################################
# State
# #############################################################################

# The adversaries of each network, and a version per network that renames its
# chart after every click, so that the next click on the same agent is a new
# selection.
if "net_adversaries" not in st.session_state:
    st.session_state.net_adversaries = {t: set() for t in _TOPOLOGIES}
    st.session_state.net_chart_version = {t: 0 for t in _TOPOLOGIES}
adversaries_by_topology: Dict[str, Set[int]] = (
    st.session_state.net_adversaries
)
# Forget adversaries that left the group when it shrank.
for topology in _TOPOLOGIES:
    adversaries_by_topology[topology] = {
        i for i in adversaries_by_topology[topology] if i < n
    }


def _toggle_clicked(topology: str, key: str) -> None:
    """
    Toggle the agents clicked in a network chart between honest and adversary.

    :param topology: network the chart shows
    :param key: widget key of the chart, holding its selection
    """
    event = st.session_state.get(key) or {}
    adversaries = st.session_state.net_adversaries[topology]
    for point in event.get("selection", {}).get(_PICK, []):
        if "node" in point:
            adversaries ^= {int(point["node"])}
    st.session_state.net_chart_version[topology] += 1


num_worst = _num_worst_adversaries(n)
left, right, _ = st.columns([2, 2, 5])
if left.button("Reset to all honest", width="stretch"):
    for topology in _TOPOLOGIES:
        adversaries_by_topology[topology] = set()
if right.button(
    "Show worst-case adversaries",
    width="stretch",
    help=f"Place {num_worst} adversaries ({num_worst / (n - num_worst):.0%} "
    f"of the {n - num_worst} honest agents) where they minimize the chance of "
    "a correct decision, searched over every placement.",
):
    with st.spinner("Searching every placement..."):
        for topology in _TOPOLOGIES:
            placement = _worst(topology, *params, num_worst)
            adversaries_by_topology[topology] = set(placement)

# #############################################################################
# Networks
# #############################################################################


def _network_chart(
    topology: str, n: int, adversaries: Set[int], vote_acc: np.ndarray
) -> alt.LayerChart:
    """
    Draw a network with its agents colored by their chance of voting right.

    :param topology: one of `dgrt.TOPOLOGIES`
    :param n: group size
    :param adversaries: indices of the adversarial agents
    :param vote_acc: each agent's probability of voting correctly
    :return: chart with a click selection named `_PICK` on the agents
    """
    positions = ntwlay.node_positions(n, topology)
    nodes = pd.DataFrame(
        {
            "node": np.arange(n),
            "x": positions[:, 0],
            "y": positions[:, 1],
            "role": [
                "adversary" if i in adversaries else "honest" for i in range(n)
            ],
            "vote_acc": vote_acc,
        }
    )
    edges = ntwlay.link_segments(n, topology, positions)
    # Keep the axes hidden and the same in every chart, with room for labels.
    scale = alt.Scale(domain=[-1.25, 1.25])
    x = alt.X("x:Q", axis=None, scale=scale)
    y = alt.Y("y:Q", axis=None, scale=scale)
    edge_layer = (
        alt.Chart(edges)
        .mark_rule(color="#c2c2c2", strokeWidth=1)
        .encode(x=x, y=y, x2="x2:Q", y2="y2:Q")
    )
    pick = alt.selection_point(
        name=_PICK, fields=["node"], on="click", clear=False
    )
    # Color the chance of a correct vote on a diverging scale around a coin
    # flip, and mark adversaries by shape so that color is not the only cue.
    node_layer = (
        alt.Chart(nodes)
        .mark_point(
            filled=True, size=500, opacity=1, stroke="#666666", strokeWidth=1
        )
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "vote_acc:Q",
                scale=alt.Scale(
                    domain=[0.0, 0.5, 1.0],
                    range=["#ec4647", "#efefef", "#257de0"],
                ),
                legend=None,
            ),
            shape=alt.Shape(
                "role:N",
                scale=alt.Scale(
                    domain=["honest", "adversary"], range=["circle", "square"]
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("node:N", title="agent"),
                alt.Tooltip("role:N", title="role"),
                alt.Tooltip(
                    "vote_acc:Q", title="P(vote correct)", format=".0%"
                ),
            ],
        )
        .add_params(pick)
    )
    # Offset the labels so that they do not cover the clickable agents.
    label_layer = (
        alt.Chart(nodes)
        .mark_text(dx=14, dy=-14, fontSize=11)
        .encode(x=x, y=y, text="node:N")
    )
    chart = (edge_layer + node_layer + label_layer).properties(height=340)
    return chart


vote_accs: Dict[str, np.ndarray] = {}
for column, topology in zip(st.columns(len(_TOPOLOGIES)), _TOPOLOGIES):
    adversaries = adversaries_by_topology[topology]
    base_acc, _ = _accuracy(topology, *params, ())
    acc, vote_acc = _accuracy(topology, *params, tuple(sorted(adversaries)))
    vote_accs[topology] = vote_acc
    with column:
        st.subheader(topology.capitalize())
        st.metric(
            "P(correct decision)",
            f"{acc:.1%}",
            delta=f"{acc - base_acc:+.1%} vs no adversaries"
            if adversaries
            else None,
        )
        key = f"net_{topology}_{st.session_state.net_chart_version[topology]}"
        st.altair_chart(
            _network_chart(topology, n, adversaries, vote_acc),
            width="stretch",
            key=key,
            on_select=functools.partial(_toggle_clicked, topology, key),
            selection_mode=_PICK,
        )
        if adversaries:
            names = ", ".join(str(i) for i in sorted(adversaries))
            st.caption(f"Adversaries: agents {names}.")
        else:
            st.caption("No adversaries: click an agent to add one.")

st.caption(
    "Agent 0 is the leader: the root of the hierarchy and the hub of "
    "hub-and-spoke. In a fully connected network every placement is equally "
    "harmful, so which agents the worst case picks there is down to sampling "
    "noise."
)

# #############################################################################
# Table view
# #############################################################################

with st.expander("Table view"):
    table = pd.DataFrame(
        {
            topology: [
                "adversary"
                if i in adversaries_by_topology[topology]
                else f"{vote_accs[topology][i]:.0%}"
                for i in range(n)
            ]
            for topology in _TOPOLOGIES
        },
        index=pd.Index(range(n), name="agent"),
    )
    st.dataframe(table, width="stretch")
    st.caption("Each honest agent's chance of voting correctly after T rounds.")
