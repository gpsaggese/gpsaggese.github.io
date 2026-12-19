# Phone Demo Problems

Problems for the airplane-mode test (all 10) and the presentation (marked).
Type the text in the "Type" column exactly; the model file's template adds
`Problem: ... Solution:` around it. For logic problems type both lines; the
`Premises:` header tells the template to keep them as typed.

- The arithmetic problems come from our M1 generator with seed 2026
  (`logic_slm_math_m1.generate_dataset(3, 2026, n_ops_range=(n, n),
  state_steps=True)`), so they are new to the models but in their training
  format.
- The word problems are written for the demo, in GSM8K style (none is from a
  test set).
- The logic problems follow ProofWriter's phrasing (facts, then rules) with the
  three possible verdicts: yes, no, unknown.

## Problems

| # | Kind | Type | Gold | Demo |
|---|---|---|---|---|
| 1 | Word problem, 2 steps | `A baker makes 12 trays of 24 cookies and sells 150 cookies. How many cookies are left?` | 138 | prepared problem 1 |
| 2 | Word problem, 3 steps | `Sara has 3 boxes of 15 pencils. She gives 8 pencils to each of her 4 friends. How many pencils does she have left?` | 13 | |
| 3 | Word problem, 3 steps | `A train ticket costs $14. A family buys 3 adult tickets and 2 child tickets at half price. How much do they pay in dollars?` | 56 | |
| 4 | Arithmetic, 2 steps | `660 / 44 + 85 = ?` | 100 | size sweep |
| 5 | Arithmetic, 2 steps | `4 + 7 / 1 = ?` | 11 | |
| 6 | Arithmetic, 6 steps | `68 + 69 * 21 + 921 / 921 * 364 / 52 = ?` | 1524 | prepared problem 2, size sweep |
| 7 | Arithmetic, 6 steps | `28 / 1 + 580 + 415 / 1 - 35 / 35 = ?` | 1022 | |
| 8 | Logic, yes | `Premises: Anne is kind. Bob is big. Kind people are furry. All furry people are green. If someone is big and green then they are rough.` / `Question: Anne is green?` | yes | prepared problem 3 |
| 9 | Logic, unknown | same premises / `Question: Anne is rough?` | unknown | |
| 10 | Logic, no | `Premises: The cat is red. The dog is big. If something is red then it is not cold. Big things are cold.` / `Question: The cat is cold?` | no | |

## Expected Solutions

What a correct solution looks like (the models write one step per line, then
`#### <answer>`).

Problem 6, state-tracking steps (each step rewrites what is left):

```
69 * 21 = 1449, so 68 + 1449 + 921 / 921 * 364 / 52
68 + 1449 = 1517, so 1517 + 921 / 921 * 364 / 52
921 / 921 = 1, so 1517 + 1 * 364 / 52
1 * 364 = 364, so 1517 + 364 / 52
364 / 52 = 7, so 1517 + 7
1517 + 7 = 1524
#### 1524
```

Problem 8:

```
Anne is kind, Kind people are furry => Anne is furry
Anne is furry, All furry people are green => Anne is green
#### yes
```

Problem 9: Anne is green but not known to be big, so the rule about rough
cannot fire; nothing says she is not rough either: `#### unknown`.

## What to Expect on the Size Sweep

Greedy accuracy of the GRPO models on our arithmetic test sets, by number of
steps (from `results/eval/grpo2_*/synthetic`):

| Model | 2 steps | 6 steps |
|---|---|---|
| 1M | 37.7% | 2.4% |
| 10M | 79.5% | 18.3% |
| 50M | 93.4% | 45.2% |
| 358M | 98.4% | 73.8% |

So on problem 4 the 1M model usually fails and the others usually succeed; on
problem 6 only the larger models are likely to succeed. A single run can go
either way: if a demo answer differs from the expectation, say so and point
to the table.
