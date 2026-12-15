# Archived 2,048-Token Pilot With Ambiguous Instructions

This pilot used the same fixed sample and 2,048-token allowance, but retained
the ambiguous global instruction "Return only the short final answer". Setup
commit `9a2753c` records that implementation. Three questions were scored: one
correct and two incorrect. A fourth selected question had an unsuccessful
generation attempt but no scored result when the run stopped.

The third scored question experienced six consecutive JSON validation rejections.
These failures are not a clean measure of model ability. The pilot was stopped
for protocol investigation rather than extended into the final comparison.

The later unscored controls tested JSON-object mode, a larger output allowance,
and clarified per-step instructions. Only the clarified instruction accepted
the previously failing prompt in these checks. The final configuration records
the new instruction verbatim, retains all 20 selected IDs, and begins a separate
result table. These three pilot rows must not be mixed into that final table.

The archived state includes all shared daily charges carried at retirement,
including protocol checks; it is not an isolated cost total for these three rows.
Root-level protocol reports preserve their individual accounting. Only IDs,
correctness, setup, and usage metadata are stored, never private questions,
references, predictions, traces, or credentials.
