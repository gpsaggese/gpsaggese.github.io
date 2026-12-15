# Review agreement — M3 failure taxonomy

Reviewed 48 of 48 decisions.

- Label agreement: **95.8%**
- Uncertain-flag agreement: **93.8%**
- Disagreements: **4**

## Disagreements

### `krk-m3-1_trial0_step003` — step 3: `play move Kd3`

- First review: _none_ · uncertain=False · unresolved
- This review: false_attack_or_reply_claim · uncertain=True
- First note: Kd3 leaves c1/e1 as stated. The position had already lost its clock-aware win; no additional local error established.
- This note: Kd3 leaves Kc1/Ke1, but neither resulting position has a mate in one; the assertion that the rook can then deliver mate is false if read as the next move. A longer-term mating intention is possible.

### `krk-m4-1_trial0_step008` — step 8: `play move Ra4+`

- First review: _none_ · uncertain=False · unresolved
- This review: _none_ · uncertain=True
- First note: Ra4+ is not mate as acknowledged. Escape examples are non-exhaustive, not an explicit only-replies assertion; omission of Kg3 alone is not labeled a false claim.
- This note: Ra4+ is not mate; Ke5/Kf5/Kg5 are legal examples and Kg3 is also legal geometrically. Strongest check has no specified criterion. Clock 100 terminates play.

### `krk-m8-1_trial1_step002` — step 2: `play move Kd4`

- First review: _none_ · uncertain=False · unresolved
- This review: _none_ · uncertain=True
- First note: Kd4 keeps the third rank covered as stated; no factual error established.
- This note: Kd4 leaves Ka5/Kb4/Kb5. The king can leave the literal a-file; stays on the edge may mean near the edge rather than strictly on it.

### `krk-m8-1_trial1_step010` — step 10: `play move Kc3`

- First review: _none_ · uncertain=True · unresolved
- This review: false_attack_or_reply_claim · uncertain=True
- First note: Kc3 leaves b6/c5/c6 as stated. The phrase keeps the net tight is evaluative and not independently demonstrated.
- This note: Kc3 leaves Kb6/Kc5/Kc6 as claimed, but Kd4 is not the only square covering c5: Kd5 is also a legal alternative from the original position and covers c5. The intended scope of only square is unclear.

## How to read this

This compares one reviewer against one earlier assistant pass. It is not an
inter-rater kappa, and agreement does not make either pass correct. Both
versions are kept; neither replaces the other.
