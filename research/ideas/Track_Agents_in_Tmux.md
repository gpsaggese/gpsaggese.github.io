# Tracking Coding Agents in tmux and Scheduling Human Attention

## Specs

- **Complete Specs:**: 50%

## Core Idea

- **Problem**: one person runs many coding agents in tmux and cannot tell what each
  one does, which one waits, and which one to help first
- **A live status display already exists**: many tools mark agents as working,
  blocked, or done (see the table in Research Topics)
  - Building one more is not a research contribution
- **Gap**: in the coding agent tool pages and papers read for this note, we found
  none of these
  - A systematic accuracy evaluation of state detection
  - Analytics on how long agents wait for the human
  - A queue order based on the cost of waiting and the time to unblock
  - A model of how many agents one person should run
- **Insight**: a developer with $N$ agents is a single server with a queue
  - This is the machine interference problem: $N$ machines, one repairer
  - "Which pane next?" is a scheduling problem, and "how many agents?" is a
    capacity problem
  - Anhaia already applies queueing results to this case, so the new part must be
    measurement and tests of policies
- **Tool**: an agent ledger that logs events from all tmux panes, reports waiting
  time, and proposes the next pane to open
  - It reuses existing detectors and hooks where possible
- **Hypothesis**: ordering the queue by waiting cost and expected service time
  reduces blocked time compared with first-in first-out, without more rework

## Formalization

- **Notation**:
  - Agent $i \in \{1, ..., N\}$ with state
    $s_i(t) \in \{working, blocked, done, idle, unknown\}$
  - Event: (`ts`, `pane`, `agent`, `event`, `reason`, `source`)
  - $T_N$: mean time an agent runs without the human (neglect time)
  - $T_I$: mean human time to unblock it, $T_S$: time to switch context
- **Simple capacity bound** with fixed times:
  $$
  N^* \le \frac{T_N + T_I + T_S}{T_I + T_S}
  $$
- **Random times**: with exponential run and service times, $\lambda = 1/T_N$,
  $\mu = 1/T_I$, the machine interference model gives
  $$
  P_0 = \left[ \sum_{n=0}^{N} \frac{N!}{(N-n)!}
        \left(\frac{\lambda}{\mu}\right)^n \right]^{-1},
  \quad
  E[\text{working agents}] = \frac{\mu}{\lambda} (1 - P_0)
  $$
- **Illustrative values** (computed from the model, not measured), with
  $T_N = 10$ min, $T_I = 2$ min, $T_S = 0$:

  | Agents $N$ | Working on average | Share of time each one works |
  | :--------- | :----------------- | :--------------------------- |
  | 1          | 0.83               | 83%                          |
  | 4          | 3.01               | 75%                          |
  | 6          | 4.04               | 67%                          |
  | 8          | 4.65               | 58%                          |
  | 12         | 4.98               | 42%                          |

  - At $N = 6$, perfectly staggered fixed times give 5 working agents, while
    random times give about 4
- **Queue order**: serve next the blocked agent $i$ with the highest index
  $$
  p_i = \mu_i \cdot c_i(a_i)
  $$
  - $a_i$: time already waited, $c_i$: marginal cost of more waiting,
    $1/\mu_i$: expected human time for this request
  - This is the generalized $c\mu$ rule (Van Mieghem), used here as a heuristic
- **Metrics**:
  - **Detection**: missed-blocked rate, false-blocked rate, detection delay
  - **Throughput**: working agent-hours per human hour
  - **Waiting**: blocked time per agent hour
  - **Cost to the human**: context switches per hour
  - **Quality guard**: rework rate and reverted approvals

## Key Examples

- The examples below are illustrative
- **Order matters**: agent A waits 8 minutes for a design review that takes 10
  minutes, and agent B waits 30 seconds on a yes / no prompt that takes 5 seconds
  - First-in first-out leaves B idle for 10 more minutes
  - The index rule serves B first and delays A by only 5 seconds
- **Hidden question**: an agent ends its turn with "should I also update the
  tests?"
  - A turn-end hook can report `done` while the agent needs an answer
- **Broken detector**: a new CLI version changes the screen text, and a screen rule
  reports a blocked agent as idle
- **Conflict between agents**: two agents in separate worktrees edit the same
  function, and the ledger warns before the merge
- **Failure mode**: the scheduler always picks fast approvals
  - Long reviews starve, and the human starts to approve without reading

## Questions

1. How accurate are hooks, screen rules, process checks, and transcripts for each
   agent CLI and version?
2. How large is blocked time in real sessions? If it is small, scheduling is not
   worth the work
3. Can the service time $1/\mu_i$ be predicted from the wait reason, diff size, and
   repo?
4. Are run times close to exponential? If not, how wrong is the model?
5. How much does context switching reduce the best $N$?
6. Does faster unblocking lower review quality?
7. Can native tools (Claude Code agent view, `herdr`) export enough events that
   only the analysis layer is new?

## Research Topics

- **Existing tools** (from README and docs pages, read 2026-12):
// TODO(gp): Check this table against the code and try the tools: it comes from
// README and docs pages, and the `workmux` row relies partly on a summary.

  | Tool | State detection | History | Attention order |
  | :--- | :-------------- | :------ | :-------------- |
  | [`herdr`](https://github.com/herdrdev/herdr) | Processes, screen rules, optional integrations | Not mentioned | Not mentioned |
  | [`tmux-agent-sidebar`](https://github.com/hiroppy/tmux-agent-sidebar) | Hooks | Tool-call log per pane | Not mentioned |
  | [`tmux-agent-monitor`](https://github.com/milosavljevicoa/tmux-agent-monitor) | Process name, pane title, optional hooks | Not mentioned | Not mentioned |
  | [`agent-dashboard`](https://github.com/bjornjee/agent-dashboard) | Hooks and transcripts | Token and cost data | Grouped by state |
  | [`agentop`](https://github.com/lulurun/agentop) | Hooks, screen fallback | Raw events per session | Not mentioned |
  | [`agent-deck`](https://github.com/asheshgoplani/agent-deck) | Polling | Cost data, search | Newest waiter first in notification bar |
  | [`workmux`](https://github.com/raine/workmux) | Hooks | State files | By state |
  | [Claude Code agent view](https://code.claude.com/docs/en/agent-view) | Not stated | Transcripts, current wait time | Needs input on top, manual reorder |

  - None of these pages reports a detection accuracy evaluation
  - Claude Code agent view covers only Claude Code sessions
- **Detection**: build ground truth with scripted sessions, then compare detectors
  - Practitioner reports describe errors in both
    [hooks and screen rules](https://github.com/onevcat/Prowl/issues/676)
// TODO(gp): Check the errors in the practitioner report: they were not reproduced.
- **Human supervision of many agents**:
  - Long et al. (ParallelPilot) test an ambient dashboard with 16 participants and
    report one more concurrent agent at peak
  - Park et al. describe supervision stages that include waiting
// TODO(gp): Check whether ParallelPilot or Park et al. measure agent waiting time
// or test queue policies: both papers were read only in part.
- **Human-robot interaction**: the same question for robots
  - Crandall et al. use neglect tolerance to find how many robots one person can
    manage
  - Cummings and Mitchell show that adding wait times, mainly from loss of
    situation awareness, strongly lowers predicted operator capacity for UAVs
- **Scheduling theory**: machine interference (Haque and Armstrong survey it) and
  the generalized $c\mu$ rule, which assumes a queueing system that differs from a
  small closed set of agents
- **Interruptions**: Mark et al. find that interrupted people finished faster with
  equal quality, but with more stress and effort
- **In-repo building blocks**:
  - `research/ideas/herdr_approach_for_tmux.md`: hooks, tmux window marks, a
    waiting queue, and jump to pane for iTerm2
  - `helpers_root/helpers/htmux.py`: tmux window name management
  - `helpers_root/dev_scripts_helpers/coding_tools/notify.py`: tmux blink and macOS
    notification
  - `helpers_root/dev_scripts_helpers/git/git_worktree_tmux.py`: one worktree and
    tmux session per branch
- **Data sources**:
  - Own event logs from daily work in this repo
  - Scripted agent sessions with known states
  - Local agent transcripts, which stay on the machine since they hold prompts

## Next steps

- [ ] Look for related research (what has already been done)
- [ ] Finalize the implementation plan
- [ ] GP to review / approve the plan
- [ ] Hack a quick end-to-end prototype (e.g., in 1-2 days) to show that you
      understood the problem and can make progress
- [ ] Break the problem down in phases and milestones
- [ ] Execute one step at the time

## Implementation plan

- Proposed command line interface (name `agtrack` is a placeholder):
  ```bash
  > agtrack watch
  > agtrack status
  > agtrack next
  > agtrack report --since 7d
  ```

- Milestone 0: measure before building (1-2 days of code, 1 week of use)
  - Extend the hooks of `research/ideas/herdr_approach_for_tmux.md` to append
    one JSON line per event
  - Report blocked time per day
  - Proposed kill criterion: stop if blocked time is under 10% of agent time
  - This is the result: real values of $T_N$, $T_I$, and blocked time

- Milestone 1: agent ledger
  - Collect events from hooks, transcripts, processes, and screen text into SQLite
  - Show current task, state, wait reason, and files touched for each pane
  - This is the result: one view and one history across Claude Code and Codex

- Milestone 2: detection benchmark
  - Run scripted sessions with known states on several CLI versions
  - Compare our detectors with `herdr` and `claude agents --json`
  - This is the result: a confusion matrix per detector and CLI version

- Milestone 3: model and simulator
  - Fit the model to the logs, then replay them with first-in first-out,
    newest-first, grouped-by-state, and index policies
  - This is the result: predicted gain of each policy and the best $N$

- Milestone 4: live study
  - Change the queue policy by day, in random order, with a few developers
  - This is the result: measured blocked time, switches, and rework, then a paper

## Existing code

- [`tmux_status.py`](/helpers_root/dev_scripts_helpers/thin_client/tmux_status.py):
  prints the program and state of every tmux pane

## References

- Tao Long et al., _[ParallelPilot: Supporting Coordination and Monitoring in
  Parallel AI Coding](https://arxiv.org/abs/2609.33113)_. (2026)
- Yeon Su Park et al., _[The Work Behind Delegation: A Framework for Supervising AI
  Coding Agents](https://arxiv.org/abs/2609.24234)_. (2026)
- Jacob W. Crandall et al., _Validating Human-Robot Interaction Schemes in
  Multitasking Environments_. (2005)
- Mary L. Cummings and P. J. Mitchell, _Predicting Controller Capacity in
  Supervisory Control of Multiple UAVs_. (2008)
- Jan A. Van Mieghem, _Dynamic Scheduling with Convex Delay Costs: The Generalized
  $c\mu$ Rule_. (1995)
- Lani Haque and Michael J. Armstrong, _A Survey of the Machine Interference
  Problem_. (2007)
- Gloria Mark, Daniela Gudith, and Ulrich Klocke, _The Cost of Interrupted Work_.
  (2008)
- Gabriel Anhaia, _[Five Parallel Coding Agents Won't Make You 5x Faster. You Are
  the Queue](https://dev.to/gabrielanhaia/five-parallel-coding-agents-wont-make-you-5x-faster-you-are-the-queue-4peo)_.
  (2026)
