# Archived 1,024-Token Pilot

These are pilot results from the earlier 1,024-completion-token setup, not the
revised audit's final scores. Eight questions were completed: one correct and
seven incorrect. Five incorrect cases experienced provider generation rejections;
two did not. Rejections alone do not establish why every final answer was wrong.

The run paused after five results at the user's request, resumed after the local
UTC-day reset, and was stopped after eight results for protocol investigation.
An additional selected question had an in-flight request when it stopped. Its
reservation remains charged in this archived state and in the revised ledger;
no provider-confirmed usage or scored answer is claimed for that request.

A paired unscored check showed one prompt rejected at 1,024 completion tokens but
accepted at 2,048, using 1,329 completion tokens. The corrected run retains the
same 20 IDs and starts with an empty result table. Do not combine these pilot
rows with that revised run or silently discard this history.

The archived configuration records the pilot's source hashes. Commit `37508d7`
contains the pilot runner and accounting implementation. Original preflight
metadata, the complete sample manifest, runtime versions, result CSV, and usage
state are retained here. The original preflight charge was 15,441 tokens,
including conservative estimates for requests with unknown usage.

Only IDs, correctness, setup, and usage metadata are stored. No private questions,
reference answers, predictions, traces, or credentials are included. Use the
archived files for diagnostics; do not resume them with the revised configuration.
