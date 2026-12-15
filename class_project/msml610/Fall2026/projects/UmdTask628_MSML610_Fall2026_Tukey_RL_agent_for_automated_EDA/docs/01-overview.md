# Tukey in Plain Words

- For a reader who knows what a correlation is and nothing about causal
  discovery; every word in bold is in the glossary at the end

## What Tukey Is

- Tukey gets a table of numbers and has to work out what causes what. Its
  answer is a **causal graph**: an arrow from each column to the columns it
  directly affects
- That is hard: a correlation has no direction (A may drive B, B may drive A,
  or a third column may drive both), and the number of possible graphs
  explodes as columns are added
- So Tukey questions the data with statistical tools, and it may only ask so
  many questions per table
- On real data nobody knows the answer, so Tukey trains on tables generated
  from random graphs, where every answer gets an exact score

## One Episode

- An episode is one table, from the first question to the final graph. The
  two boxes marked "Never seen by the agent" hold the hidden graph, the test
  rows and the score

```mermaid
flowchart TD
    subgraph secret1["Never seen by the agent"]
        G["Hidden causal graph,<br/>its weights and noise"]
    end
    G -->|generates| DATA["Data table"]
    DATA -->|split| TRAIN["Training rows,<br/>standardized"]
    TRAIN --> EV["Evidence:<br/>everything the agent sees"]
    subgraph agent["The agent: a trained policy"]
        CHOOSER["Tool chooser"]
        DECODER["Graph decoder"]
    end
    BUDGET["Call budget"] --> CHOOSER
    EV --> CHOOSER
    CHOOSER -->|one call| TOOLS["Statistical tools:<br/>independence tests,<br/>regressions,<br/>direction tests,<br/>mutual information"]
    TOOLS -->|answer| EV
    CHOOSER -->|STOP, or budget used up| DECODER
    EV --> DECODER
    DECODER --> ANSWER["Proposed graph, a DAG"]
    subgraph secret2["Never seen by the agent"]
        TEST["Test rows, held out"]
        SCORE["Score:<br/>answer vs. hidden graph,<br/>plus test-row prediction"]
    end
    DATA -->|split| TEST
    ANSWER --> SCORE
    TEST --> SCORE
```

- The agent's whole view is its **evidence**: the training rows, rescaled so
  that every column has mean 0 and variance 1, plus the answer to every tool
  call so far. The rescaling removes a shortcut: in simulated data a column's
  variance tends to grow along the causal order
  ([`D4`](03-decisions.md#d4-standardize-columns-with-training-statistics))
- The tool chooser picks one call at a time, or STOP. The **matched budget**
  caps how many calls it gets
- The graph decoder then turns the evidence into a graph with no loops, a
  **DAG**
- The score is worked out after the episode, outside the agent: the answer
  is compared with the hidden graph and asked to predict the **held-out
  rows**. In training, that score is the reward

## Reading a Score

- One number per answer
  ([`D3`](03-decisions.md#d3-combine-structure-and-prediction-with-lam--05)):
  half of it measures structure, half prediction
  - Structure: the **structural distance (SHD)** from the answer to the graph
    the data can identify, divided by the number of true edges
  - Prediction: how much worse the answer predicts the held-out rows than
    the true graph does
- A score of 0 means as good as the true graph. It's a reference, not a
  ceiling: with few rows a wrong graph can score slightly above 0
- A score of -1 is what the empty graph, with no arrows at all, gets
- Examples from the API notebook (Cell 2.3): turning around an arrow the data
  can't orient anyway costs nothing (0.000); turning around one they can
  orient gives -0.198; drawing every possible arrow along one order gives
  -1.000, since the structure half punishes the extra arrows even though the
  prediction stays almost perfect
- What the methods reach on 600 sealed graphs of the main task (README,
  "Preliminary Results"): the prototype's **scripted rule** -0.413, the
  trained **policy** -0.275, GES -0.211 and DirectLiNGAM -0.184. The policy's
  gain over the rule is +0.138, 95% interval [0.125, 0.151]
- A decoder-only control recovers that gain: on 600 validation graphs,
  keeping the tool chooser from behaviour cloning and training only the graph
  decoder gives +0.137 [0.124, 0.150] over the rule, against +0.141 [0.128,
  0.154] for the full recipe, so a gain from learned test selection is not
  shown (README, "Preliminary Results")

## Glossary

- **Causal graph**: who causes what, drawn as arrows from causes to effects
- **DAG** (directed acyclic graph): a causal graph without loops; following
  the arrows never brings you back to where you started
- **Equivalence class (CPDAG)**: the DAGs that the data cannot tell apart,
  drawn as one graph that leaves the uncertain arrows undirected
- **PAG**: the target when a common cause is hidden; it can say "these two
  are linked, direction unknown", which a DAG cannot
  ([`D2`](03-decisions.md#d2-hidden-confounders-are-scored-against-a-pag))
- **Structural distance (SHD)**: the number of missing, extra or reversed
  edges between an answer and the target
- **Scripted rule**: the prototype's hand-written strategy, the baseline the
  policy has to beat
- **Policy**: the trained agent, a tool chooser plus a graph decoder
- **Behaviour cloning**: the first training step, where the policy copies the
  scripted rule's choices
  ([`D8`](03-decisions.md#d8-behaviour-cloning-then-reinforce))
- **REINFORCE**: the reinforcement-learning step after it: the policy tries
  choices, gets the score as reward, and makes good choices more likely
- **Curriculum**: training on easy graphs first and harder ones later, in four
  stages ([`05-sim-to-real.md`](05-sim-to-real.md))
- **Validation set**: graphs for development, to compare and tune; results on
  them are reported as development results
- **Sealed set**: test graphs (names start with `T_`) made once and evaluated
  a single time, after the code was frozen
  ([`D7`](03-decisions.md#d7-sealed-test-sets-are-used-once))
- **Manifest**: the file that pins a set: the seed and a hash of every graph,
  so anyone can check they have exactly the same graphs
- **Matched budget**: the cap on the policy's calls per graph, the scripted
  rule's median number of calls on graphs of the same size
  ([`D6`](03-decisions.md#d6-the-policy-runs-under-a-call-budget))
- **Evidence**: everything the agent may see: the standardized training rows
  and the answers to its tool calls
- **Held-out rows**: the test rows of a table, which the agent never sees;
  they only check how well its graph predicts
- **Suite**: 200 sealed graphs of one kind (a size, a generator or a shape);
  Milestone 4 has 22
- **Transfer**: how much a method's score changes from the main suite to
  another suite

## Where to Go Next

- [`tukey.API.ipynb`](../tukey.API.ipynb): one hidden graph, the tools, the
  scripted rule and the trained policy, step by step
- [`tukey.example.ipynb`](../tukey.example.ipynb): the stored results of all
  four milestones
- [`05-sim-to-real.md`](05-sim-to-real.md): the Milestone 4 report, on what
  generalizes, the curriculum, real data, and what the results do not show
- The [README](../README.md): how to build the project and run everything
