# Research plan

## Implemented research

| Area | Implementation and evidence |
| :--- | :--- |
| Audited baseline | `evaluate_humans`; resolved configurations, exclusions, sample IDs, and manifests |
| Human versus EV comparisons | Decision categories, accepted-offer gaps, show-level intervals |
| Risk sensitivity | CRRA grid, fixed and round-dependent rules, offset sensitivity |
| Previous outcomes | Association models, held-out prediction, and matching |
| Reporting | Paper, compact evidence tables, figures, and blog draft |

Implementation details are in [ARCHITECTURE.md](ARCHITECTURE.md); scientific
assumptions are in [RESEARCH_APPROACH.md](RESEARCH_APPROACH.md). Experiment
configurations and validation evidence are recorded in [progress.md](progress.md)
and the [paper manifest](paper/evidence/manifest.json).

## Final review and delivery

- Review the manuscript and blog against the saved evidence and causal limits.
- Keep project documentation concise and consistent with implemented methods.
- Review the blog preview and verify GitHub links before final submission.
- Include paper, blog, and [research Google Doc][research-google-doc] links in
  the final PR message; credit Stuti Patel, Riya Puri and Giacinto Paolo Saggese.
- Show the paper and blog in the final project video.
- Keep the final commit and PR limited to reviewed project files.

## Research extensions

Any extension should address a demonstrated limitation: independent verification
of edition-specific rules and the flagged unusual offer, stronger identification
of behavioral mechanisms, or external validation. Retain simple benchmarks and
add banker-model complexity only if it changes substantive conclusions.
The [paper's open questions](paper/09_open_questions.tex) retain the detailed
ideas on edition exclusions, utility assumptions, continuation value, selection,
causal identification, and external validation.

[research-google-doc]: https://docs.google.com/document/d/11ZPG65jeYcgCpXfRy1uXLUIVwdLe3EtJ-0dUF4YuGWE/edit?tab=t.0#heading=h.qxvr8ydiexxd
