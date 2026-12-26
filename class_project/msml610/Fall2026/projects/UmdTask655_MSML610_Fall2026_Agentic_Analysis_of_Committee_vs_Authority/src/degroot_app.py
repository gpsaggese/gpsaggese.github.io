"""
Interactive demo of DeGroot opinion dynamics in a deciding group.

This is a page of the app in `app.py`. Usage:
    > pip install -r requirements.txt
    > streamlit run src/app.py
"""

from typing import Dict, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import degroot as dgrt
import network_layout as ntwlay

# Largest group the controls and the sweep over group sizes cover.
_MAX_GROUP_SIZE = 30
# Color of each topology in the charts that compare them (Okabe-Ito, as in the
# paper's figures).
_TOPOLOGY_COLORS = {
    "fully connected": "#0072B2",
    "hierarchical": "#E69F00",
    "hub-and-spoke": "#009E73",
}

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
    n = st.slider("Group size n", 2, _MAX_GROUP_SIZE, 7, 1)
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
    time_per_link = st.select_slider(
        "Time per link per round c",
        options=[0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01],
        value=0.0002,
        help="Decision time = 1 + c * links * T: in each of the T rounds every "
        "link carries one exchange. The solo expert has no links and takes "
        "time 1.",
    )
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
    n: int,
    member_p: float,
    leader_p: float,
    social_weight: float,
    rho: float,
    trust: str,
    num_rounds: int,
    num_trials: int,
    seed: int,
) -> pd.DataFrame:
    """
    Estimate every topology's majority-vote accuracy after each round.

    :return: one row per round and topology, round 0 first
    """
    rng = np.random.default_rng(seed)
    rows = []
    signals = None
    for topology in dgrt.TOPOLOGIES:
        group = _group(
            n, member_p, leader_p, topology, social_weight, rho, trust
        )
        # The signals depend on the agents and not on the topology: score the
        # three topologies on the same draws so that they differ only by the
        # discussion. Round 0 is then identical for all of them.
        if signals is None:
            signals = group.draw_signals(num_trials, rng)
        path = group.discuss(signals, num_rounds)
        num_correct = (path > 0).sum(axis=2)
        # A tie counts as half a correct decision.
        decisions = np.where(2 * num_correct == n, 0.5, 2 * num_correct > n)
        for rnd, round_acc in enumerate(decisions.mean(axis=1)):
            rows.append(
                {"round": rnd, "topology": topology, "accuracy": round_acc}
            )
    by_round = pd.DataFrame(rows)
    return by_round


@st.cache_data
def _paths(
    args: Tuple, num_rounds: int, num_trials: int, seed: int
) -> np.ndarray:
    # Use a separate stream so these draws do not depend on the trial count.
    rng = np.random.default_rng([seed, 1])
    group = _group(*args)
    path = group.discuss(group.draw_signals(num_trials, rng), num_rounds)
    return path


@st.cache_data
def _accuracy_by_size(
    member_p: float,
    leader_p: float,
    social_weight: float,
    rho: float,
    trust: str,
    num_rounds: int,
    num_trials: int,
    seed: int,
) -> pd.DataFrame:
    """
    Estimate every topology's accuracy after `num_rounds` for each group size.

    :return: one row per group size and topology, with the accuracy of the
        majority vote and the number of links
    """
    rng = np.random.default_rng([seed, 2])
    rows = []
    for size in range(2, _MAX_GROUP_SIZE + 1):
        # The signals depend on the agents and not on the topology: score the
        # three topologies on the same draws so that they differ only by the
        # discussion.
        signals = None
        for topology in dgrt.TOPOLOGIES:
            group = _group(
                size, member_p, leader_p, topology, social_weight, rho, trust
            )
            if signals is None:
                signals = group.draw_signals(num_trials, rng)
            # With no adversaries this is the vote after `num_rounds`, with a
            # tie counted as half a correct decision.
            acc, _ = dgrt.accuracy_with_adversaries(
                group, (), signals, num_rounds
            )
            rows.append(
                {
                    "n": size,
                    "topology": topology,
                    "links": dgrt.num_links(size, topology),
                    "accuracy": acc,
                }
            )
    by_size = pd.DataFrame(rows)
    return by_size


summary = _summary(*group_args)
by_round = _accuracy_by_round(
    n,
    member_p,
    leader_p,
    social_weight,
    rho,
    trust,
    num_rounds,
    num_trials,
    int(seed),
)
# The selected topology's curve, for the headline numbers.
acc = by_round.loc[by_round["topology"] == topology, "accuracy"].to_numpy()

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
# Network and influence
# #############################################################################


def _network_chart(
    n: int, topology: str, influence: np.ndarray
) -> alt.LayerChart:
    """
    Draw the group's network, each agent's area proportional to its influence.

    :param n: group size
    :param topology: one of `dgrt.TOPOLOGIES`
    :param influence: each agent's weight in the consensus
    :return: chart
    """
    positions = ntwlay.node_positions(n, topology)
    nodes = pd.DataFrame(
        {
            "node": np.arange(n),
            "agent": [f"agent {i}" for i in range(n)],
            "x": positions[:, 0],
            "y": positions[:, 1],
            "influence": influence,
            "role": ["leader"] + ["member"] * (n - 1),
        }
    )
    links = ntwlay.link_segments(n, topology, positions)
    # Hide the axes and use the same scale on both, so a circle stays round.
    scale = alt.Scale(domain=[-1.25, 1.25])
    x = alt.X("x:Q", axis=None, scale=scale)
    y = alt.Y("y:Q", axis=None, scale=scale)
    # Fade the links of dense networks so that they do not hide the agents.
    link_opacity = 0.7 if len(links) <= 50 else 0.25
    link_layer = (
        alt.Chart(links)
        .mark_rule(color="#9a9a9a", strokeWidth=1, opacity=link_opacity)
        .encode(x=x, y=y, x2="x2:Q", y2="y2:Q")
    )
    node_layer = (
        alt.Chart(nodes)
        .mark_circle(opacity=1, stroke="white", strokeWidth=1)
        .encode(
            x=x,
            y=y,
            size=alt.Size(
                "influence:Q",
                scale=alt.Scale(
                    domain=[0.0, float(influence.max())], range=[0, 700]
                ),
                legend=None,
            ),
            color=alt.Color("role:N", title=None),
            tooltip=[
                "agent:N",
                "role:N",
                alt.Tooltip("influence:Q", format=".3f"),
            ],
        )
    )
    chart = link_layer + node_layer
    # Number the agents only while the labels fit.
    if n <= 15:
        label_layer = (
            alt.Chart(nodes)
            .mark_text(dx=14, dy=-14, fontSize=11)
            .encode(x=x, y=y, text="node:N")
        )
        chart = chart + label_layer
    chart = chart.properties(width=360, height=360).configure_view(
        strokeWidth=0
    )
    return chart


left, right = st.columns(2)

with left:
    st.subheader("Network")
    st.altair_chart(
        _network_chart(n, topology, summary["influence"]),
        width="content",
    )
    st.caption(
        f"{topology.capitalize()} network of {n} agents with "
        f"{dgrt.num_links(n, topology)} links. Agent 0 is the leader: the hub "
        "in hub-and-spoke, the root in hierarchical. Each agent's area is "
        "proportional to its influence on the consensus."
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
    st.altair_chart(bars + equal_share, width="stretch")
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
# One discussion and opinion distribution
# #############################################################################

# Votes are correct above this line, since the true state is +1.
boundary = (
    alt.Chart(pd.DataFrame({"y": [0.0]}))
    .mark_rule(strokeDash=[4, 4], color="gray")
    .encode(y="y:Q")
)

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
    st.altair_chart(lines + boundary, width="stretch")
    st.caption(
        "One random draw. Above the dashed line an agent votes correctly; the "
        "opinions converge to a common value."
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
    st.altair_chart(hist + boundary, width="stretch")
    st.caption(
        "All agents' opinions over 2,000 discussions. Discussion shrinks the "
        "spread; the share right of the dashed line is the share of correct "
        "individual votes."
    )

# #############################################################################
# Accuracy and cost
# #############################################################################

left, right = st.columns(2)

with left:
    st.subheader("Accuracy vs. discussion rounds")
    # Draw the selected topology bold and the others faint, as in the chart of
    # quality per unit time.
    is_selected_round = alt.datum.topology == topology
    y_acc = alt.Y("accuracy:Q", scale=alt.Scale(zero=False), title="accuracy")
    learning = (
        alt.Chart(by_round)
        .mark_line()
        .encode(
            x=alt.X("round:Q", title="round"),
            y=y_acc,
            color=alt.Color(
                "topology:N",
                scale=alt.Scale(
                    domain=list(_TOPOLOGY_COLORS),
                    range=list(_TOPOLOGY_COLORS.values()),
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            strokeWidth=alt.condition(
                is_selected_round, alt.value(3), alt.value(1.5)
            ),
            opacity=alt.condition(
                is_selected_round, alt.value(1.0), alt.value(0.6)
            ),
            tooltip=[
                "topology:N",
                "round:Q",
                alt.Tooltip("accuracy:Q", format=".1%"),
            ],
        )
    )
    # The solo expert does not discuss, so its accuracy is the same every round.
    expert_line = (
        alt.Chart(pd.DataFrame({"accuracy": [expert_p]}))
        .mark_rule(strokeDash=[5, 4], color="gray")
        .encode(y=y_acc)
    )
    expert_text = (
        alt.Chart(
            pd.DataFrame(
                {
                    "accuracy": [expert_p],
                    "round": [num_rounds],
                    "label": ["solo expert"],
                }
            )
        )
        .mark_text(align="right", dy=-8, color="gray")
        .encode(x="round:Q", y=y_acc, text="label:N")
    )
    st.altair_chart(learning + expert_line + expert_text, width="stretch")
    st.caption(
        "Round 0 is simultaneous voting, so the three topologies start at the "
        "same accuracy and differ only by how they discuss. The selected "
        "topology is bold; the dashed line is the solo expert."
    )

with right:
    st.subheader("Quality per unit time")
    by_size = _accuracy_by_size(
        member_p,
        leader_p,
        social_weight,
        rho,
        trust,
        num_rounds,
        num_trials,
        int(seed),
    ).copy()
    by_size["time"] = [
        dgrt.discussion_time(
            int(size), top, num_rounds, time_per_link=time_per_link
        )
        for size, top in zip(by_size["n"], by_size["topology"])
    ]
    by_size["quality per unit time"] = by_size["accuracy"] / by_size["time"]
    # The solo expert does not discuss, so it takes only the fixed time 1.
    expert_qpt = expert_p
    # The best size of each topology, and this group's point.
    best = by_size.loc[
        by_size.groupby("topology")["quality per unit time"].idxmax()
    ]
    this_rows = by_size[
        (by_size["n"] == n) & (by_size["topology"] == topology)
    ]
    this_group = this_rows.iloc[0]
    best_here = best[best["topology"] == topology].iloc[0]
    qcol1, qcol2 = st.columns(2)
    qcol1.metric(
        f"This group (n={n})",
        f"{this_group['quality per unit time']:.3f}",
        delta=f"{this_group['quality per unit time'] - expert_qpt:+.3f} vs "
        "expert",
        help=f"Solo expert: {expert_qpt:.3f}. Accuracy after {num_rounds} "
        f"rounds {this_group['accuracy']:.1%}, decision time "
        f"{this_group['time']:.3f}.",
    )
    qcol2.metric(
        f"Best size, {topology}",
        f"n = {int(best_here['n'])}",
        delta=f"{best_here['quality per unit time'] - expert_qpt:+.3f} vs "
        "expert",
        help=f"Quality per unit time at n = {int(best_here['n'])}: "
        f"{best_here['quality per unit time']:.3f}",
    )
    x_size = alt.X(
        "n:Q",
        title="group size n",
        scale=alt.Scale(domain=[2, _MAX_GROUP_SIZE]),
    )
    y_qpt = alt.Y(
        "quality per unit time:Q",
        scale=alt.Scale(zero=False),
        title="accuracy / decision time",
    )
    color = alt.Color(
        "topology:N",
        scale=alt.Scale(
            domain=list(_TOPOLOGY_COLORS), range=list(_TOPOLOGY_COLORS.values())
        ),
        legend=alt.Legend(title=None, orient="bottom"),
    )
    tooltip = [
        "topology:N",
        "n:Q",
        "links:Q",
        alt.Tooltip("accuracy:Q", format=".1%"),
        alt.Tooltip("time:Q", title="decision time", format=".3f"),
        alt.Tooltip("quality per unit time:Q", format=".3f"),
    ]
    # Draw the selected topology bold and the others faint.
    is_selected = alt.datum.topology == topology
    qpt_lines = (
        alt.Chart(by_size)
        .mark_line()
        .encode(
            x=x_size,
            y=y_qpt,
            color=color,
            strokeWidth=alt.condition(
                is_selected, alt.value(3), alt.value(1.5)
            ),
            opacity=alt.condition(is_selected, alt.value(1.0), alt.value(0.5)),
            tooltip=tooltip,
        )
    )
    best_points = (
        alt.Chart(best)
        .mark_point(filled=True, size=90, opacity=1)
        .encode(x=x_size, y=y_qpt, color=color, tooltip=tooltip)
    )
    # Ring this group's own point.
    this_point = (
        alt.Chart(this_rows)
        .mark_point(filled=False, size=220, color="black", strokeWidth=1.5)
        .encode(x=x_size, y=y_qpt)
    )
    expert_rule = (
        alt.Chart(pd.DataFrame({"quality per unit time": [expert_qpt]}))
        .mark_rule(strokeDash=[5, 4], color="gray")
        .encode(y=y_qpt)
    )
    expert_label = (
        alt.Chart(
            pd.DataFrame(
                {
                    "quality per unit time": [expert_qpt],
                    "n": [_MAX_GROUP_SIZE],
                    "label": ["solo expert"],
                }
            )
        )
        .mark_text(align="right", dy=-8, color="gray")
        .encode(x=x_size, y=y_qpt, text="label:N")
    )
    st.altair_chart(
        qpt_lines
        + expert_rule
        + expert_label
        + best_points
        + this_point,
        width="stretch",
    )
    st.caption(
        f"Decision time = 1 + {time_per_link} * links * {num_rounds} rounds. "
        "A fully connected group has n(n-1)/2 links, a hierarchical or "
        "hub-and-spoke group n-1, so talking to everyone gets expensive fast. "
        "Dots mark each topology's best size; the ring is this group. "
        f"Simulated over {num_trials:,} discussions per size."
    )
