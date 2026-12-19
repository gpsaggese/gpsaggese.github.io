---
title: "Committee or Authority? When Should an AI Agent Delegate?"
draft: true
authors:
  - Euphonia1
  - gpsaggese
date: 2026-12-18
description:
categories:
  - AI Research
  - Machine Learning
---

TL;DR: Committees of weaker agents can outperform a single strong agent in decision making, but performance degrades as correlation between members increase. Heirarchical networks can work for decreasing discussion time, but are less robust against adversaries. 

<!-- more -->

## The Question

An AI agent built on a large language model often faces a choice. It can answer a
sub-task with one call to its strongest model, or it can delegate: spawn
sub-agents, call tools, or sample the same model several times, and then take a
vote. The Condorcet Jury Theorem favors the group: if each member is right more
often than not and the members make independent mistakes, a larger majority is
right more often. Real sub-agents break these assumptions. Sub-agents that share a
base model, a prompt, or a context make the same mistakes. Every extra call costs
tokens and time. And one sub-agent that reads a malicious document can be turned
against the task. So when does delegating pay off?

## The Model

In our model, agents answer a yes/no question. Each sees the right answer plus
random noise and votes for the side its signal points to, so it is right with
probability $p$. The strong agent, the authority, is right with a higher
probability $p_e$. Every pair of agents has the same error correlation $\rho$: at
$\rho = 0$ the agents are independent, and at $\rho = 1$ they are clones that fail
together.

The group votes once, or first discusses for a few rounds, each agent moving part
of the way toward the opinions it hears. We compare three networks for the
discussion:

- **Fully connected**: everyone listens to everyone, as in a multi-agent debate
- **Hierarchical**: a tree of nested orchestrators, where each agent talks to its
  parent and its two children
- **Hub-and-spoke**: one orchestrator, with workers that talk only to it

Some agents can be adversaries, like a prompt-injected sub-agent: they always hold
the wrong answer, never change their mind, and keep the trust of the others.

## What We Found


### Correlated Sub-Agents Hit a Ceiling

A pool of sub-agents averages away each member's own noise, but not the part of
the error they share. Take sub-agents that are right 70% of the time ($p = 0.7$)
and a strong agent that is right 90% of the time ($p_e = 0.9$). Adding sub-agents
does not push the accuracy of the pool toward 100%: it approaches a ceiling set by
the correlation, 99.0% at $\rho = 0.05$ but only 88.0% at $\rho = 0.2$. The pool
can beat the strong agent only while $\rho < (\Phi^{-1}(p)/\Phi^{-1}(p_e))^2$,
where $\Phi^{-1}$ turns an accuracy into a signal-to-noise ratio. 

This means that we cannot keep adding weaker agents in order to improve accuracy. We also need to ensure that they have enough independence in their decision making.


### Network Topology

When agents are allowed to deliberate, different network topologies have different trade offs. Consider 3 different structures:

- **Hub-and-spoke**: A central hub node, with every other node only connected to the hub
- **Debate**: Every node is connected to every other node
- **The tree**: Like a company heirarchy, a root node with children, which can have grandchildren, etc


![The three networks: fully connected, hierarchical, and hub-and-spoke](./figures/topologies.png)
### Accuracy

We want our models to be accurate. A **debate** is the best way to do this, as the graph is fully connected which helps diminish the noise from any individual member. 
![](./figures/debate_accuracy.png)

**Heirarchical networks** struggle to be accurate due to the limited edges and large distance between nodes
![](./figures/hier_accuracy.png)

**Hub-and-spoke networks** are interesting. If all agents are of the same quality, than deliberation decreases model performance due to every spoke being largely influenced by the hub, decreasing the effective committee size. 

![](./figures/hub_spoke_accuracy.png)

However, if the hub is strong, weaker spokes allow deliberation to improve accuracy. The performance is still worse than that of a debate, but it will outperform hierarchical networks.

![](./figures/hub_spoke_accuracy_strong_leader.png)

### Time Quality

We want to be efficient with our resources. Every message between two agents takes time, so we measure quality per unit time: the accuracy divided by the decision
time, which grows with the number of links and the number of rounds.

A **debate** is the most accurate network when all agents are equally good, but every agent talks to every other one, so the number of links grows with the square of the group size: 21 links for 7 agents, but 435 for 30. Its agents also reach agreement within a few rounds, so later rounds add time without adding accuracy. Its quality per unit time peaks at a small group, about 5 agents, and then falls
quickly.

![](./figures/debate_time_quality.png)

**Hierarchical networks** need only one link per agent, and they are more accurate than hub-and-spoke when all agents are equally good. This makes the tree the most
efficient network when no agent is stronger than the others: its quality per unit time keeps rising up to about 15 agents, where it beats the solo expert. The catch is that information travels slowly up and down the tree, so it needs many rounds to reach its best accuracy.

![](./figures/hier_time_quality.png)

**Hub-and-spoke networks** are just as cheap, but when all agents are equally good, the hub's outsized influence keeps their accuracy low, and their efficiency with it.

![](./figures/hub_spoke_time_quality.png)

However, with a strong hub, hub-and-spoke becomes the most efficient network, even when a debate is slightly more accurate: it gets most of the accuracy for the price of one link per worker.

![](./figures/hub_spoke_time_quality_strong_leader.png)

### Adversary Robustness

We want our networks to survive a compromised agent, such as a sub-agent that reads a malicious document. We turn one agent into an adversary that always holds the wrong answer and never changes its mind.

A **debate** has no weak position: an adversary does about the same damage wherever it sits, so an attacker gains nothing by picking a target. But every agent hears the adversary in every round, so a long enough debate hands it the
decision.

![](./figures/debate_adversary.png)

**Hierarchical networks** contain a compromised leaf, which talks only to its parent, and a compromised root does far less damage than a compromised hub, since
it reaches the leaves only through the orchestrators below it. Their weak points are the inner orchestrators: an adversary there pulls its whole branch toward the wrong answer.

![](./figures/hier_adversary.png)

**Hub-and-spoke networks** contain a compromised worker: the hub averages its voice with all the honest workers, so the accuracy barely drops.

![](./figures/hub_spoke_adversary_worker.png)

However, a compromised hub is a single point of failure: every worker copies it, and within a few rounds the group is always wrong. Hub-and-spoke is safe only when the hub can be secured.

![](./figures/hub_spoke_adversary_hub.png)

## Design Rules for Agents That Delegate

- **Delegate for diversity, not volume.** More sub-agents help only while their
  errors are independent enough. Different base models, prompts, and contexts
  lower the correlation more than repeated samples of one model do.
- **Vote before reconciling.** Collect independent answers first, and let an
  orchestrator pull the others toward its view only if it runs the strongest
  model.
- **Choose the network by what can be secured.** Use an orchestrator with workers
  when the orchestrator runs the strongest model and reads no untrusted input, a
  debate when no agent is more trustworthy than another, and nested orchestrators
  when cost matters and the inner orchestrators can be secured.
- **Keep discussions short.** A few rounds capture nearly all of the benefit, and
  every extra round costs time and helps a stubborn adversary.

## Limitations

These results are properties of a simple model, not measurements of real systems.
LLM sub-agents are not noisy yes/no voters: their errors depend on how hard each
question is, their answers are rarely binary, and they persuade one another rather
than average their opinions. Our adversaries are a worst case: stubborn,
undetected, and fully trusted. We have not measured the accuracy, correlation, or
cost of any LLM system, so the design rules are hypotheses to test.

## Try It Yourself

- The interactive app lets you change the correlation, the network, and the
  adversaries, and see how the accuracy of the group responds:
  ```bash
  > git clone https://github.com/gpsaggese/gpsaggese.github.io.git
  > cd gpsaggese.github.io/class_project/msml610/Fall2026/projects/UmdTask655_MSML610_Fall2026_Agentic_Analysis_of_Committee_vs_Authority
  > ./docker_build.sh
  > ./docker_cmd.sh streamlit run src/app.py
  ```
- Then open http://localhost:8501 in a browser

## Read More

- The paper, as LaTeX source:
  [Committee or Authority? When Machine Learning Agents Should Delegate to Subprocesses](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask655_MSML610_Fall2026_Agentic_Analysis_of_Committee_vs_Authority/paper/paper.tex)
- The code and how to run it:
  [project README](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask655_MSML610_Fall2026_Agentic_Analysis_of_Committee_vs_Authority/README.md)
