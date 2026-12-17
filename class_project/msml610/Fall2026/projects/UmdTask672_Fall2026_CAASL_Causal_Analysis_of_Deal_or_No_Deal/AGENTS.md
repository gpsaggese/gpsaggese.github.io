# Project working instructions

Read this file before changing the project. Research methods are in
[RESEARCH_APPROACH.md](RESEARCH_APPROACH.md); implementation and delivery are in
[ARCHITECTURE.md](ARCHITECTURE.md) and [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## Research direction

Professor feedback received 2026-11-22 and 2026-12-06:

- Preserve reproducible findings in project Markdown and link them from PRs.
  Record new feedback, its date, and decisions in `progress.md`.
- Prioritize the simple EV benchmark and human decision evaluation. Deal means
  the offer is at least the remaining-prize mean; ties are Deal.
- Distinguish expected monetary gaps from realized winnings and sequential
  optimality. State uniform-prize and reject-all assumptions and missing paths
  after Deal. Disagreement alone does not establish irrationality.
- Evaluate explicit risk preferences. Investigate simple EV/round banker models
  before expanding complexity; retain existing models as supporting checks.
- Test hypotheses without presuming underperformance or making unsupported
  causal claims. Include unfavorable and null findings and verified literature.
- Keep detailed experiments in notebooks, dated findings/configurations in
  `progress.md`, selected results in the paper, and visual evidence in the
  [research Google Doc][research-google-doc]. Include evidence links in the PR.

## Changes and design

- Make the smallest change that meets the specification. Do not add
  dependencies, flags, files,
  abstractions, refactors, or formatting changes without a task requirement.
- Keep calculations pure: DataFrame/array inputs and outputs; I/O belongs in
  CLI orchestration. Use absolute `src.*` imports and public type hints.
- Use named column constants and `TOL`. Result-changing experiment settings
  come from saved JSON configurations; reject unknown keys.
- Validate required columns, types, finite/nonnegative values and unique keys.
  Errors name the column and affected row count. Preserve excluded rows with
  reasons; never silently drop, fill, clip or coerce invalid data.
- Keep undefined values as NaN and count them. Compare floats with tolerance.
- Prefer vectorized pandas/NumPy; no new `iterrows` or row-wise `apply`.
  Avoid repeated grouping. Document complexity above O(n), chunk bootstraps,
  and pass `np.random.default_rng(seed)` rather than using global seeds.
- Use one-line docstrings unless behavior needs explanation. Avoid comments
  that restate code and speculative options.

## Tests and verification

- Use tiny hand-computed pytest cases for calculations and invariants, including
  validation failures; do not assert desired research outcomes. Real-data tests
  are marked `integration`. Preserve fast, `slow`, and `superslow` tiers.
- Freeze research outcomes only after research review; explain changed frozen values
  in `progress.md`. Follow repository testing/notebook rules on conflicts.
- Run `python -m pytest tests -q --confcutdir=.` and report the actual result.
  Check the diff, preserve unrelated work, and do not commit or push until asked.
- Ask one question before coding if the specification is ambiguous. Report
  files changed, verification, assumptions and remaining work concisely.

## Research records

- Keep one dated `progress.md` entry per workday, extending today's entry and
  preserving older entries. Use Date, Screenshots, Learned, and Next fields;
  write `screenshot: to add` when no screenshot exists. Never invent evidence.
- Keep the research Google Doc link at the top of `progress.md` and in the PR.
- Save resolved configurations, seeds, input hashes, sample IDs, software
  versions, exclusions and evidence sufficient to reproduce reported results.
- Notebooks call `src` functions for calculations; `configs/smoke.json` provides
  the fast baseline configuration. Keep paper claims traceable to saved results.
- The final PR message links the Markdown blog, paper and research Google Doc,
  and credits Stuti Patel, Riya Puri and Giacinto Paolo Saggese.

[research-google-doc]: https://docs.google.com/document/d/11ZPG65jeYcgCpXfRy1uXLUIVwdLe3EtJ-0dUF4YuGWE/edit?tab=t.0#heading=h.qxvr8ydiexxd
