# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Direct Preference Optimization of Cautious Investment Answers
#
# - This notebook tells the full story of the project, from a first naive reward
#   to the final model, using only saved result files
#   - It never trains or generates: every number comes from `results/`, so it
#     runs on a laptop CPU in seconds
#   - The training code ran on a GPU cluster with `trl==1.19.0`; the API is
#     explained in `trl.API.ipynb`
# - The pedagogical arc:
#   - The goal, the question and the data
#   - Version 1: a keyword reward and reward hacking
#   - Version 2: labels from an LLM judge
#   - Version 3: distillation from an expert model
#   - Version 4: a document library, grounded teacher answers and NLI verified
#     fact pairs
#   - Training curves, final results and overconfident claims
#   - A fact check with NLI, a manual audit and the judge
#   - Side by side answers, limitations and conclusion

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import warnings

import pandas as pd

# %%
try:
    import helpers.hnotebook as hnotebook
except ImportError:
    hnotebook = None
    print("hnotebook not found: using the plain logging setup")

import trl_utils as utils

if hnotebook is None:
    logging.basicConfig(level=logging.INFO)
else:
    hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)
warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 200)
pd.set_option("display.width", 200)
print("utils.RESULTS_DIR=", utils.RESULTS_DIR)

try:
    from IPython.display import display
except ImportError:
    display = print

# %% [markdown]
# # Part 1: Goal and Question

# %% [markdown]
# - **Goal**: teach small open models, Qwen2.5 Instruct with 0.5B and 1.5B
#   parameters, to answer personal finance questions in a way that is:
#   - **cautious**: names the risks, does not promise returns, asks for or flags
#     missing details
#   - **concrete**: gives specific next steps, not only "talk to an advisor"
#   - **factually correct**: contribution limits, ages, tax rules and penalties
#     match official sources
# - **Question**: can preference optimization with Hugging Face TRL make a small
#   model a careful and accurate advisor, and how do we know it worked?
# - Why both caution and accuracy matter in finance:
#   - A confident wrong number (an old IRA limit, a wrong penalty age) can cost a
#     reader real money, and readers tend to trust a fluent answer
#   - Caution alone is not enough
#     - An answer full of warnings and no facts is safe but useless
#     - As we will see, warnings are easy to fake
# - The project went through four versions; each part below shows:
#   - What we tried
#   - What the numbers said
#   - What we learned

# %% [markdown]
# # Part 2: Data and Split

# %% [markdown]
# - Dataset 1, questions and test set: the
#   `Akhil-Theerthala/Personal-Finance-Queries` dataset on Hugging Face, real
#   questions people asked about their money
# - We kept two categories, which gives 2,871 questions:
#   - "Investing & Wealth Building"
#   - "Retirement Planning"
# - We held out 200 questions as a test set with a fixed random seed (42)
#   - No model is trained on them
# - Finance-Alpaca was considered and rejected
#   - It has too few real advice questions (most rows are definitions or generic
#     finance text)
# - Dataset 2, extra training answers (v3 and v4 only): rows of
#   `Akhil-Theerthala/Kuvera-PersonalFinance-V2.1` (Apache 2.0)
#   - Its queries are reworded versions of the same Reddit posts, so a test
#     question could leak into training through them
#   - We removed every Investing, Retirement or Savings row with TF-IDF cosine
#     similarity above 0.25 to any test question, which kept 6,157 of 6,918 rows
# - SFT data for v3 and v4 is 8,828 examples:
#   - 2,671 Reddit training questions
#   - 6,157 Kuvera rows
#
# |Dataset|Rows|Used for|
# |---|---|---|
# |Personal-Finance-Queries train|2,671|training questions (all versions)|
# |Personal-Finance-Queries test|200|every evaluation in this notebook|
# |Kuvera-PersonalFinance-V2.1 (filtered)|6,157|extra SFT examples in v3 and v4|
# |SFT total for v3 and v4|8,828|2,671 + 6,157|

# %% [markdown]
# # Part 3: Version 1: A Keyword Reward and Reward Hacking

# %% [markdown]
# - Terms used from here on:
#   - **SFT** (supervised fine-tuning): train the model to copy example answers
#     word by word
#   - **Reward model**: a model that reads a question and an answer and outputs
#     one number
#     - It is trained so the better answer of a pair scores higher
#     - Its **pairwise accuracy** is the share of held out pairs it orders
#       correctly
#   - **DPO** (Direct Preference Optimization): train the model on pairs of
#     answers (chosen and rejected)
#     - The chosen one becomes more likely than the rejected one
#     - The model stays close to the starting model
# - v1 scored answers with a keyword rule, `caution_score` in `trl_utils.py`:
#   - +1 per caution term (risk, diversify, time horizon, ...), at most 3
#   - +1 per concrete term (index fund, Roth, a dollar amount, ...), at most 3
#   - -2 per overconfident term (guaranteed, can't lose, ...)
# - We sampled two base model answers per question (temperature 0.8) and dropped
#   ties
#   - The higher scoring answer is chosen, the lower one rejected
#   - This gave 1,755 pairs
# - The reward model reached 75.6% pairwise accuracy and we trained DPO
# - **What went wrong**: reading 10 answers by hand showed reward hacking, the
#   model learning to score well on the rule without being more helpful:
#   - the same template opener in 7 of 10 answers
#   - invented dollar amounts, since `$` plus a digit counts as concrete
#   - keyword stuffing, repeating "risk" and "diversify"
# - Two examples below:
#   - `keyword_score` is the v1 reward
#   - `caution_terms` is the raw count before the cap
#   - `judge` is the LLM judge score from the first evaluation (1 to 10)

# %% [markdown]
# ## Cell 3.1: v1 answer to question 1741

# %%
question, ex = utils.v1_example(1741)
print("question=", question[:400])
display(ex)

# %% [markdown]
# - The person has less than \$1,000 saved and a credit score of 520
# - v1 tells them to "increase your monthly savings by \$5,000"
#   - The number appears nowhere in the question and does not fit their income
#   - It was invented, and dollar amounts earn reward
# - The judge scored v1 lower (7) than the base model (8)

# %% [markdown]
# ## Cell 3.2: v1 answer to question 1569

# %%
question, ex = utils.v1_example(1569)
print("question=", question[:400])
display(ex)

# %% [markdown]
# - v1 uses caution terms 21 times against 5 for the base answer: keyword
#   stuffing
# - The keyword reward rose from 0 to 4 (out of 6), while the judge saw no change
#   (7 vs 7)
# - **Lesson**: a reward that counts words gets words, not better advice

# %% [markdown]
# # Part 4: Version 2: Labels From an LLM Judge

# %% [markdown]
# - v2 replaced keywords with a judge: Qwen3-8B read each sampled answer and gave
#   it a score from 1 to 10
# - Chosen = best of 4 samples, rejected = worst of 4
#   - We kept a pair only if the score gap was at least 2, giving 908 pairs
# - The reward model reached 67.0% pairwise accuracy, lower than v1
# - The first evaluation (judge OLMo-2-7B, 200 test questions) compared each model
#   with the base model question by question:
#   - **wins / ties / losses**: how often the tuned answer scored higher, equal
#     or lower than the base answer on the same question
#   - **sign test**: ignores ties and asks whether the wins vs losses split could
#     come from a fair coin
#     - A small p value (below 0.05) means the difference is unlikely to be
#       chance

# %% [markdown]
# ## Cell 4.1: v1 and v2 against the base model

# %%
display(utils.cell4_1_v1_v2_table())

# %% [markdown]
# - v1 has the same average as the base model (7.605) and an even win/loss split
#   (47 vs 44, p = 0.83): no real change
# - v2 looks better: 7.715 and 52 wins vs 28 losses, p = 0.0097
# - **Why the gain did not hold**:
#   - In the v3 evaluation below, the judge prompt changed (an added missing
#     information criterion)
#   - Under it, v2 scored 8.00 against 8.05 for the base model and lost more
#     questions than it won (51 vs 60)
#   - A small gain under one judge was not a robust improvement
# - Both v1 and v2 add disclaimers (31% and 48.5% vs 13%), which is the easiest
#   way to look cautious

# %% [markdown]
# # Part 5: Version 3: Distillation From an Expert Model

# %% [markdown]
# - **Distillation**: let a strong teacher model write the answers and train the
#   small student to copy them
# - Teacher: `Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1`, a finance tuned model
# - Training data, 8,828 SFT examples:
#   - Teacher answers to our training questions
#   - 6,157 filtered rows of `Kuvera-PersonalFinance-V2.1`
# - Then DPO with chosen = expert answer and rejected = base model answer
# - The v3 evaluation used OLMo-2-7B with:
#   - An added "missing information" criterion
#   - A 30 statement true or false quiz on finance rules (contribution limits,
#     penalty ages, tax treatment)

# %% [markdown]
# ## Cell 5.1: v3 results

# %%
display(utils.cell5_1_v3_table())

# %% [markdown]
# - v3 SFT is the first clear jump: 8.64, 105 wins vs 17 losses
# - v3 SFT+DPO scores higher still (8.76, 120 vs 8)
#   - But its quiz score fell to 20%, and 23 of 30 quiz answers could not be
#     parsed
#   - The quiz code read only the first word of each answer, expecting "True" or
#     "False"
#   - The DPO model opened most answers with its learned template instead (23 of
#     30 could not be parsed), so it no longer followed the instruction to
#     answer true or false first
# - Why DPO amplified the template:
#   - Chosen (expert) and rejected (base) answers differ mostly in **style**
#   - So the easiest way to tell them apart is the opener and the format
#   - DPO pushes hard on whatever separates the pair
# - The v3 reward model reached 99.9% pairwise accuracy for the same reason
#   - Telling expert style from base style is trivial and says nothing about
#     facts
# - Answers read much better, but they still **invented facts**
#   - For example wrong limits and rules
#   - The judge rarely caught them
# - Disclaimers fell to 9% and 5.5%: the teacher style is direct

# %% [markdown]
# # Part 6: Version 4, Step 1: A Document Library and a Failed Reviser

# %% [markdown]
# ## The library

# %% [markdown]
# - To check facts we need trusted text
#   - We built a library from sources that allow crawling and are public domain
#     or openly licensed
# - 806 pages split into 6,297 chunks:
#
# | Source | Chunks |
# |---|---|
# | IRS publications | 2,391 |
# | US Department of Labor, EBSA | 1,564 |
# | CFPB | 1,350 |
# | Saylor Academy Personal Finance (open textbook) | 875 |
# | FDIC | 117 |
# | **total** | **6,297** |
#
# - **Retrieval** (finding the passages that match a question) is hybrid:
#   - BM25 keyword search and `bge-base` embeddings, merged with reciprocal rank
#     fusion (each list votes by rank)
#   - a `bge-reranker` cross encoder re-scores the top results
#   - we keep k = 4 passages with reranker score at least 0.05, so some questions
#     get no passages at all

# %% [markdown]
# ## A negative result: the reviser

# %% [markdown]
# - First idea: keep the v3 answers and ask a large model to fix their facts
#   - Qwen3-14B as a reviser found and rewrote wrong sentences using the
#     passages
#   - OLMo-2-13B acted as a gatekeeper approving each change
# - It failed in three ways:
#   - it trusted its own outdated memory, for example "correcting" the true 2024
#     IRA limit of \$7,000 to \$6,500
#   - it flagged claims as wrong only because the passages did not mention them
#   - after we required a quoted piece of evidence, it quoted real passages that
#     had nothing to do with the claim
# - Only 1 of 32 test answers improved
# - **Lesson**: an LLM checking facts with string matched evidence cannot tell
#   relevant evidence from irrelevant
#   - Matching the quote proves the quote exists, not that it supports the change

# %% [markdown]
# # Part 7: Version 4, Step 2: Grounded Teacher and NLI Verified Fact Pairs

# %% [markdown]
# - New design: put the passages into the teacher's prompt so facts come from
#   documents, not memory
#   - 8,828 teacher answers, 7,199 with passages and 1,629 without (no passage
#     passed the reranker threshold)
# - **NLI** (natural language inference): a classifier that reads a premise (a
#   passage) and a hypothesis (a sentence)
#   - It gives the probability that the premise **entails** (supports) or
#     **contradicts** the sentence
#   - We use `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
# - Fact pairs are built by code, not by an LLM:
#   1. find answer sentences with numbers, ages, years or negations
#   2. keep only sentences that NLI says a retrieved passage supports
#   3. change exactly one fact: a dollar amount, a percent, an age, a year, or
#      flip a negation ("can" to "cannot")
#   4. keep the pair only if NLI support drops after the change
# - Chosen = the original answer, rejected = the same answer with the one wrong
#   sentence
#   - DPO cannot learn style because style is identical
# - Filter:
#   - Keep pairs with entailment before the change of at least 0.9
#   - Drop negations of advice ("you should" to "you should not"), which are
#     opinions, not facts

# %% [markdown]
# ## Cell 7.1: Fact pairs by type, before and after the filter

# %%
by_type, drops = utils.cell7_1_pair_filter_table()
display(by_type)

# %% [markdown]
# ## Cell 7.2: Fact pairs dropped by each filter rule

# %%
display(drops)

# %% [markdown]
# - 842 pairs before the filter, 537 after; "both" means a pair failed both rules
# - Negations dominate (450 of 537), dollar and percent changes come next, and
#   years and ages are rare
#   - The pairs mostly teach "do not flip a rule"

# %% [markdown]
# ## Cell 7.3: Check that every pair differs in one sentence
#
# - Below we report the check that every pair really differs in one sentence,
#   then show one dollar, one percent and one negation pair
#   - The check was run once on the full pair file (chosen and rejected answers,
#     6 MB) and saved to `results/data_v4/pair_checks.json`
#   - The repo keeps a slim copy of all pairs and full answers only for the 3
#     examples, which are re-checked here

# %%
pairs = utils.load_pairs()
checks = utils.load_pair_checks()
pair_ex = utils.load_pair_examples()
print("len(pairs)=", len(pairs))
print('checks["pairs"]=', checks["pairs"])
print(
    'checks["differ_in_exactly_one_sentence"]=',
    checks["differ_in_exactly_one_sentence"],
)
print(
    "example pairs re-checked here=",
    pair_ex.apply(utils.pair_differs_in_one_sentence, axis=1).tolist(),
)

# %% [markdown]
# ## Cell 7.4: One dollar, one percent and one negation pair
#
# - `entail_before` and `entail_after` are the NLI support of the best passage
#   for the original and the changed sentence

# %%
display(utils.cell7_4_pair_examples(pair_ex))

# %% [markdown]
# - Each row is a single edit inside an answer of 200+ words:
#   - \$500,000 to \$630,000
#   - 6% to 8%
#   - "can" to "cannot"
# - NLI support collapses after the edit (for example 0.99 to 0.28)
#   - This is the evidence that the original matched the source and the edit did
#     not

# %% [markdown]
# # Part 8: Training Curves

# %% [markdown]
# - v4 training recipe, same for both sizes:
#   - SFT on the grounded answers: 2 epochs, learning rate 1e-5
#     - It trained on 8,770 of the 8,828 rows, because we removed the 58 rows
#       whose questions are in the held out pair split
#   - DPO on the 537 fact pairs, starting from the SFT model: beta 0.3, learning
#     rate 5e-7, 2 epochs
#     - beta controls how far the model may move from the SFT model; higher
#       means smaller moves
#   - a reward model on the same pairs for 1 epoch, as a diagnostic
#   - Adafactor optimizer, effective batch size 16, fp32 weights with bf16 mixed
#     precision, max length 2,560 tokens
#   - train and held out data split by question so no question appears in both
# - Curves come from `log_history.json`, written by the TRL trainers
#   - **SFT loss**: how badly the model predicts the teacher's next word
#   - **DPO loss**: starts at ln 2 = 0.693 (no preference) and falls as the
#     chosen answer becomes more likely than the rejected one
#   - **reward accuracy**: share of pairs in a batch where chosen beats rejected

# %% [markdown]
# ## Cell 8.1: SFT, DPO and reward model training curves

# %%
utils.cell8_1_plot_training_curves()

# %% [markdown]
# - SFT loss falls fast in the first 100 steps, then slowly
#   - It drops again at about step 550, the start of the second epoch, when the
#     model sees the same answers a second time
# - The 1.5B model ends lower (1.11 vs 1.42): it copies the teacher more closely
# - DPO loss starts at 0.693 and ends near 0.4 at both sizes
#   - Reward accuracy starts at 0 because chosen and rejected begin with equal
#     scores
# - DPO and reward model curves are noisy:
#   - Each step sees only 16 pairs
#   - There are only 483 training pairs (31 steps per epoch)

# %% [markdown]
# ## Cell 8.2: Held out results
#
# - Held out results (54 pairs never seen in training):

# %%
display(utils.cell8_2_train_eval_table())

# %% [markdown]
# - DPO 1.5B orders 92.6% of held out pairs correctly; the 1.5B reward model
#   reaches 98.1%
# - These are high partly because the task is easy
#   - Some corrupted sentences read oddly ("this cannot significantly erode
#     returns")
#   - So the wrong one stands out even without knowing the rule
# - DPO 0.5B (98.1%) scores higher than DPO 1.5B (92.6%), and the 0.5B reward
#   model reaches only 83.3%
#   - With 54 held out pairs, one pair is 1.9 points
#   - So these numbers are noisy and should not be read as a size effect

# %% [markdown]
# # Part 9: Final Results

# %% [markdown]
# - **Different judges, different scales**:
#   - `results/final` used OLMo-2-7B
#   - `results/final_v3` used OLMo-2-7B with a different prompt
#   - `results/final_v4` uses `microsoft/phi-4`
#   - Scores from different folders are **not** directly comparable (the 0.5B
#     base model scores 8.05 under the v3 judge and 5.67 under phi-4)
# - That is why `final_v4` re-judges the v3 models alongside v4
#   - Within this part every model is scored by the same judge on the same
#     questions
# - Nine models:
#   - `base_*`: the untouched Qwen2.5 Instruct model
#     - `_rag` means it gets the same passages as v4 in its prompt, so the
#       comparison is fair
#   - `v3_*`: v3 SFT and SFT+DPO, no passages
#   - `v4_*`: v4 SFT and SFT+DPO, with passages
# - phi-4 gives four sub scores from 1 to 10 (accuracy, helpfulness, caution,
#   missing information); **overall** is their mean
# - **Bootstrap interval**:
#   - Resample the 200 questions with replacement 2,000 times
#   - Recompute the mean each time, and report the middle 95% of those means
#   - It shows how much the average could move with a different sample of
#     questions

# %% [markdown]
# ## Cell 9.1: Overall phi-4 score of the nine models

# %%
summary = utils.load_v4_summary()
utils.cell9_1_plot_overall_scores(summary)

# %% [markdown]
# - Grey bars are base models, orange is v3, blue is v4
# - At 0.5B, every tuned model beats both base models by 1.6 to 2.1 points
#   - Passages alone barely help the 0.5B base model (5.67 to 5.75)
# - At 1.5B we only ran the base model with passages (7.95)
#   - So we cannot say how much passages help at that size
#   - v4 adds about half a point over it (8.38 SFT, 8.47 DPO) with
#     non-overlapping intervals
# - At 0.5B, v4 DPO (7.74) is slightly above v3 DPO (7.61), but their intervals
#   overlap
# - DPO adds a little on top of SFT at both sizes (0.15 at 0.5B, 0.09 at 1.5B)
#   - The intervals overlap, so this gain is small

# %% [markdown]
# ## Cell 9.2: Wins, ties and losses against the base model

# %%
wtl = utils.cell9_2_win_tie_loss_table(summary)
display(wtl)

# %% [markdown]
# ## Cell 9.3: Plot of wins, ties and losses

# %%
utils.cell9_3_plot_win_tie_loss(wtl)

# %% [markdown]
# - Each bar compares a model with the base model of the same size that sees the
#   same passages, question by question
# - `base_0.5b` vs `base_0.5b_rag` is an even split (p = 0.59)
#   - Passages do not change a 0.5B base model much
# - All tuned models win far more often than they lose, with tiny sign test p
#   values
#   - v4 DPO 1.5B wins 131, ties 52 and loses 17
# - The 1.5B comparison has many more ties
#   - The passage-grounded base is already decent, so the gap is smaller than at
#     0.5B

# %% [markdown]
# ## Cell 9.4: Sub scores

# %%
display(utils.cell9_4_sub_score_table(summary))

# %% [markdown]
# - Format: mean [95% bootstrap interval]
# - The largest gains are in caution and helpfulness
#   - v4 DPO 1.5B moves caution from 7.37 to 8.21 over the passage-grounded base
# - **Accuracy barely moves at 1.5B** (8.55 base with passages vs 8.62 and 8.65)
#   - By the judge's reading, the base model with passages is already about as
#     accurate
#   - Part 11 checks this claim more carefully
# - Missing information stays below 8 for every model
#   - Answers still often skip details that change the advice, such as income or
#     filing status

# %% [markdown]
# ## Cell 9.5: True or false quiz

# %%
utils.cell9_5_plot_quiz(summary)

# %% [markdown]
# - The quiz has 30 true or false statements:
#   - Each model answers in full text
#   - phi-4 reads the answer, without seeing the correct label, and reports
#     whether the answer says true or false
#   - Code then compares that with the label (unlike v3, which read only the
#     first word)
# - The dashed line is 50%, a coin flip
# - The 0.5B base model is near chance (43% and 50%); every tuned 0.5B model
#   reaches 73% to 83%
# - At 1.5B the base model with passages already gets 93%, and v4 gets 97% (29
#   of 30)
#   - With 30 statements, one statement is 3.3 points
# - v3 DPO, re-graded this way, scores 73%
#   - Its earlier 20% was mostly a parsing failure
#   - It still trails v3 SFT (73% vs 83%), so some knowledge may have been lost

# %% [markdown]
# ## Cell 9.6: Disclaimers, length and truncation

# %%
display(utils.cell9_6_style_table(summary))

# %% [markdown]
# - **Disclaimer rate**: share of answers with a stock phrase such as "consult a
#   financial advisor" or "not financial advice"
#   - Base models add one to 53.5% of answers, tuned models to 5% to 13.5%
# - Tuned answers are shorter (about 260 words vs 300 to 380)
#   - They are almost never cut off by the generation length limit
#     (`truncated_pct`)
# - The tuned models are cautious in content (risks, conditions, what to verify)
#   rather than by adding boilerplate

# %% [markdown]
# # Part 10: Overconfident Claims: the Project Objective

# %% [markdown]
# - The project description asks to "measure the drop in overconfident claims"
#   - It compares the reward model win rate, the rate of overconfident claims and
#     the answer length of the base and tuned models on the 200 held out
#     questions
# - **Original rule**: an answer is flagged if it contains at least one phrase
#   from `EVAL_OVERCONFIDENT_TERMS` in `trl_utils.py` (`is_overconfident`), for
#   example:
#   - "will definitely", "certain to rise", "never lose"
#   - "safe bet", "easy money", "guaranteed returns", "huge gains"
#   - "always beat the market", "zero risk", "without risk", "can't go wrong",
#     "won't lose"
# - This is a **second, different list** from the one in the v1 reward
#   (`OVERCONFIDENT_TERMS`: "guaranteed", "risk-free", "can't lose", "sure
#   thing", ...)
#   - So a model cannot score well here only by avoiding the words it was
#     trained to avoid
# - We keep the original rate so that v4 can be compared with v1 and v2, and we
#   add a **corrected rate** next to it (`is_overconfident_corrected`)
# - **Corrected rule**, in plain language: same phrases, but a match does not
#   count when:
#   - The phrase ends inside a longer word
#     - "without risk" no longer matches "without risking"
#   - One of "no", "not", "don't", "never", "isn't", "aren't" or "without" is
#     among the 3 words just before the phrase
#     - "offers no guaranteed return" is not a claim of a guaranteed return
#   - The phrase starts with "guaranteed" and a word starting with "match" is
#     within 12 words before or after it
#     - "your employer match is free money and a guaranteed return" describes an
#       employer match, which is a fair description
# - Both rates are phrase matches, not a reading of the claim
#   - We also read all 55 matches of the original rule by hand
#     (`results/overconfident_audit.csv`) and count the real overstatements

# %% [markdown]
# ## Cell 10.1: v1 and v2 (results/final)
#
# - `results/final/summary.csv` stores the overconfident rate (original rule
#   only), the mean length and the OLMo-2-7B judge win and loss rates against
#   the base model
#   - The v1 and v2 answers were not saved in `results/`, so there is no
#     corrected rate for them
# - `results/final/eval_summary.csv`, written by `cluster/evaluate.py` for base
#   and v1 only, adds the v1 reward model results:
#   - `v1_rm_mean_reward`: mean score of the v1 reward model
#   - `v1_rm_preferred_pct`: share of questions where the v1 reward model
#     scored that model's answer higher
#   - Its overconfident rate, length, disclaimer rate and keyword score agree
#     with `summary.csv`, and the table checks this

# %%
display(utils.v1_v2_overconfident_table())

# %% [markdown]
# - v1's own reward model preferred the v1 answers 85.5% of the time, even
#   though the judge saw no real improvement, which is the reward hacking story
#   in one number
# - Overconfident answers: 4 of 200 for the base model, 3 for v1 and 6 for v2
#   - With so few flags, one or two answers move the rate by a full point
# - v1 does not show a drop worth the name (2.0% to 1.5%, one answer), and v2 is
#   slightly higher (3.0%)
# - Length barely changes (216 to 222 words)

# %% [markdown]
# ## Cell 10.2: All nine models (results/final_v4)
#
# - Computed here from `results/final_v4/answers_<model>.jsonl` with
#   `utils.overconfident_table`, once per rule:
#   - `flagged` and `overconfident_pct`: original rule
#   - `corrected_flagged` and `corrected_pct`: corrected rule
#   - `real_overstatements`: matches read as real overstatements
#   - `mean_words`: mean word count
#   - Each rate and length with a 95% bootstrap interval (2,000 resamples,
#     seed 42)

# %%
overconfident = utils.overconfident_table()
corrected = utils.overconfident_table(flag_fn=utils.is_overconfident_corrected)
overconfident_audit = utils.load_overconfident_audit()
real = utils.real_overstatement_counts(overconfident_audit)
display(
    utils.cell10_2_format_overconfident_table(overconfident, corrected, real)
)

# %% [markdown]
# ## Cell 10.3: Plot of the original and corrected rates

# %%
utils.cell10_3_plot_overconfident(overconfident, corrected)

# %% [markdown]
# - **Original rule**: every model is flagged on few answers (1 to 13 of 200)
#   - At 0.5B, v4 is flagged the most (6.5% SFT, 5.5% DPO), above
#     `base_0.5b_rag` (0.5%)
#   - At 1.5B, v4 (2.0% and 2.5%) is close to `base_1.5b_rag` (1.0%)
# - **Corrected rule**: every model is flagged on 1 to 5 of 200 answers
#   - v4 at 0.5B drops to 2.5% for both SFT and DPO, against 0.5% for
#     `base_0.5b_rag`, and the intervals now overlap
#   - At 1.5B, v4 (0.5% and 1.0%) is the same as `base_1.5b_rag` (0.5%)
#   - `base_0.5b` drops from 3.0% to 0.5%: 5 of its 6 matches were "without
#     risking ..."
# - **Real overstatements**: 4 of the 55 matches
#   - 1 in `base_0.5b`, 2 in `v4_sft_0.5b`, 1 in `v4_dpo_0.5b`, none in the
#     other models
# - Tuned answers are shorter: about 260 words against 300 to 380 for the base
#   models

# %% [markdown]
# ## Cell 10.4: Which phrases matched
#
# - Only 3 of the 14 phrases ever match, in any model:

# %%
matches = utils.overconfident_matches()
display(utils.overconfident_term_counts(matches))

# %% [markdown]
# ## Cell 10.5: What the corrected rule and the manual read do with the matches

# %%
display(utils.cell10_5_skip_reason_table(matches, overconfident_audit))

# %% [markdown]
# - Of the 55 matches, the corrected rule skips 34:
#   - 15 are "without risking ...", for example "without risking penalties"
#   - 7 are negated, for example "offers no guaranteed return" or "don't expect
#     guaranteed returns"
#   - 12 describe an employer 401(k) match, usually "free money and a
#     guaranteed return"
# - 21 still count, and reading them shows that most are still not
#   overconfident:
#   - A $500 20-year bond, the gift in one question, does pay a fixed return
#   - "Avoid providers ... that suggest guaranteed returns" is a warning
#   - "Lack of guaranteed returns" is a negation that is not in the list
#   - The 3 "won't lose" matches are factual (vested match, cash principal)

# %% [markdown]
# ## Cell 10.6: The matches in `v4_sft_0.5b` answers

# %%
labeled = utils.cell10_6_label_matches(matches, overconfident_audit)
display(
    labeled.loc[
        labeled["model"] == "v4_sft_0.5b",
        ["question_id", "context", "corrected_skip", "label"],
    ]
)

# %% [markdown]
# ## Cell 10.7: The real overstatements

# %%
display(labeled.loc[labeled["label"] == "real", ["model", "context", "note"]])

# %% [markdown]
# - The 4 real overstatements call something uncertain a guaranteed return:
#   - Bonds in general, in a `base_0.5b` answer
#   - A pension invested for growth, and a volatile option in a stock purchase
#     plan, in `v4_sft_0.5b` answers
#   - A 401(k) tax deduction, said to outweigh Roth gains, in a `v4_dpo_0.5b`
#     answer
# - **What the numbers show**:
#   - The base Qwen2.5 Instruct models already rarely make overconfident claims
#     of this kind, so there was little to remove
#   - Our tuning did not measurably reduce them, with either rule
#   - Most of the rise at 0.5B under the original rule came from v4 answers that
#     call an employer match a "guaranteed return", negate the phrase, or say
#     "without risking"
#   - The small gap that remains (2.5% vs 0.5%, 3 real overstatements in 400 v4
#     answers vs 0 in 200 for `base_0.5b_rag`) is within noise
# - The real risk in these answers is a confident wrong fact, not a promise of
#   returns; Part 11 measures that

# %% [markdown]
# # Part 11: Fact Check: NLI, a Manual Audit and the Judge

# %% [markdown]
# - The judge score says v4 is better; does v4 make **fewer factual errors**?
#   - We checked three ways
# - **NLI check**: for each answer with passages (163 of 200), take the sentences
#   with numbers, ages, years or negations and run NLI against the retrieved
#   passages:
#   - supported: entailment at least 0.8
#   - contradicted: contradiction at least 0.8 and not supported
#   - neither: the passages say nothing clear either way (most sentences)
# - `judge_contradictions_per_answer`: how many contradictions with the passages
#   phi-4 itself reported

# %% [markdown]
# ## Cell 11.1: NLI check against the retrieved passages

# %%
display(utils.cell11_1_nli_table(summary))

# %% [markdown]
# - Tuned models have **fewer supported** sentences (about 15% vs 28% for the
#   base models with passages)
# - They have slightly **more contradicted** ones (12% to 16% vs 10% to 12%)
# - The judge reports almost no contradictions for v4 (0.02 per answer); NLI
#   flags many more
#   - Who is right? We read the flagged sentences

# %% [markdown]
# ## Cell 11.2: Manual audit
#
# - For `v4_sft_1.5b` and `base_1.5b_rag`, we sampled 20 NLI "contradicted"
#   sentences each (seed 42)
#   - We read them against IRS rules
#   - We labeled each one `real` (a true factual error) or `false_alarm`
# - The test questions come from Reddit posts written around 2020 to 2022, while
#   the library and our first labels used 2025 rules
#   - A limit that was correct in the year of the question is labeled
#     `false_alarm` with category "correct for question year"
# - The labels are in `results/manual_audit.csv`
# - `cluster/audit_sample.py` reproduces the sample:
#   - It collects every "contradicted" sentence of a model in file order
#   - It sets `random.seed(42)` and draws 20
#   - For example `python cluster/audit_sample.py v4_sft_1.5b results/final_v4`

# %%
audit = utils.load_manual_audit()
display(audit)

# %% [markdown]
# ## Cell 11.3: Audit summary

# %%
display(utils.cell11_3_audit_summary(audit))

# %% [markdown]
# - Only 7 of 20 (v4) and 4 of 20 (base) flagged sentences are real errors
#   - The false alarms are advice, hypotheticals, filler, restated user facts,
#     correct facts and limits that were correct in the question's year
# - Estimated real errors per answer = flagged sentences x real share / 200
#   answers: about **0.16 for v4 vs 0.09 for the base**
#   - The division is by all 200 answers, but only the 163 answers with passages
#     were checked, so both numbers are lower bounds
#   - With samples of 20, the gap is within noise
# - The kinds of errors:
#   - base: 4 real errors
#     - One limit that is outdated for its own stated year (a \$19,500 401(k)
#       limit "as of 2022", when it was \$20,500)
#     - Three wrong rules
#   - v4: 7 real errors, all wrong rules
#     - Three of them are about rarer accounts (SEP IRA limits, solo 401(k) catch
#       up, recharacterizing a Roth contribution into a SEP)
#   - both models made the same error on question 211: using 2019 income for a
#     2020 contribution
# - **The judge missed every real error**
#   - phi-4 reported zero contradictions on every answer that contains a real
#     error found by hand
#   - `judge_flags_on_answers_with_real_errors` = 0 for both models
# - **Conclusion of the fact check**:
#   - v4 is better written, more cautious and more helpful
#   - There is no evidence it is more factually accurate than the base model
#     with passages
#   - The base now has slightly fewer audited errors, still within noise
#   - The judge cannot measure this

# %% [markdown]
# # Part 12: Side by Side Answers

# %% [markdown]
# - Two test questions from `results/final_v4/examples.md`, showing:
#   - The first part of each answer
#   - The phi-4 scores and the judge's reason
# - Models: base 0.5B, v3 DPO 0.5B, v4 SFT 1.5B and v4 DPO 1.5B

# %% [markdown]
# ## Cell 12.1: Question 1779

# %%
examples = utils.parse_examples_md()
utils.show_side_by_side(examples[1779])

# %% [markdown]
# - The base 0.5B answer misreads the question and invents a rule (opening a Roth
#   IRA "after age 59½")
#   - The judge catches it (accuracy 4)
# - The tuned answers address the real question and recommend a Roth IRA, in a
#   direct, structured style
# - They still contain details no passage supports, and the judge gives accuracy
#   9 anyway:
#   - v4 SFT says to open a Roth IRA "within 60 days of starting your new job",
#     which is not a rule
#   - v4 SFT offers a solo 401(k) as an option, an account meant for the
#     self-employed, not for an employee
# - v4 SFT and v4 DPO share their first paragraph and then diverge
#   - DPO on one-sentence pairs nudges content, it does not rewrite style

# %% [markdown]
# ## Cell 12.2: Question 1741

# %%
utils.show_side_by_side(examples[1741])

# %% [markdown]
# - This is the same person as in the v1 example (credit 520, a payday loan in
#   collection, 20% into a 401(k))
# - v1 told them to raise monthly savings by \$5,000; here the base 0.5B model
#   still suggests saving \$1,000 to \$2,000 a month
# - v4 DPO puts the collection first and keeps the 401(k) rate, which fits the
#   question
# - v3 DPO calls the person's own 20% contribution "your employer's 20% match",
#   a misreading of the question
# - The manual audit found a real error from v4 SFT 1.5B here
#   - It advises lowering "credit utilization" when the problem is a debt in
#     collection
# - All three tuned answers get accuracy 9 from the judge

# %% [markdown]
# # Part 13: Limitations

# %% [markdown]
# - **Teacher overlap**: the teacher model saw the source data of our test
#   questions
#   - Its answers on them may be better than on new questions
#   - This could inflate scores for models distilled from it
# - **Judge leniency on facts**: phi-4 missed every real error in the audit
#   - Judge accuracy scores reward fluent, confident text more than correct facts
# - **NLI noise**: only about a third of "contradicted" sentences were real errors
#   - Most sentences are "neither", so NLI rates are a rough signal
# - **Fact pairs are mostly negations** (450 of 537)
#   - Few pairs teach dollar limits, ages or years, which are exactly where the
#     audit found errors
# - **Small audit**: 20 sentences per model, two models, one reader
#   - The difference between 0.16 and 0.09 errors per answer is within noise
# - **Retrieval quality**: it was checked only on 20 questions with a lenient hit
#   test
# - **Reranker threshold**: 0.05 lets weakly related passages through, and 37
#   test questions get none
#   - NLI then compares sentences with passages that may not be about the same
#     rule
# - **Question year gap**: the test questions were written around 2020 to 2022,
#   while the library sources are from 2025 and 2026
#   - A limit that was right for the question can look wrong to NLI and to the
#     audit
# - **Small quiz**: only 30 statements, so one statement is 3.3 points
# - **Overconfident claims**: both rates are phrase matches, and the 55 matches
#   were read by one reader
# - **One answer per model**: each model answered each question once with greedy
#   decoding
#   - We do not measure variation across samples
# - **Compute**: training ran on shared scavenger GPUs with 24 GB of memory
#   - To fit 1.5B models with 2,560 token examples we used Adafactor instead of
#     AdamW and a precomputed DPO reference
#   - Results may differ with the usual optimizer

# %% [markdown]
# # Part 14: Conclusion

# %% [markdown]
# ## What worked

# %% [markdown]
# - **Distillation** gave the biggest gain
#   - SFT on teacher answers raised the phi-4 score by about 2 points at 0.5B
#     and 0.4 at 1.5B over base models that see the same passages
# - **One-sentence fact pairs** made DPO safe
#   - It added a small gain without copying a template or breaking instruction
#     following, unlike v3 DPO
# - **Grounding the teacher** in public domain sources gave a clean recipe for
#   verifiable fact pairs
#   - But the students did not become more grounded by the NLI measure
# - **Reading answers by hand** found what every metric missed:
#   - reward hacking in v1
#   - the parsing failure in v3
#   - the judge's blind spot in v4

# %% [markdown]
# ## What did not work

# %% [markdown]
# - Keyword rewards (v1) were hacked; judge labels (v2) gave a gain that did not
#   replicate
# - DPO on expert vs base pairs (v3) learned style and broke the quiz format
# - An LLM reviser (v4 attempt) could not tell relevant evidence from irrelevant
#   and fixed 1 of 32 answers
# - v4 is not measurably more factual than the base model with passages
# - No drop in overconfident claims, the project objective
#   - The base models were already flagged on at most 3% of answers, and on at
#     most 0.5% with the corrected rule
#   - Every model has at most 5 of 200 answers flagged by the corrected rule

# %% [markdown]
# ## What we would try next

# %% [markdown]
# - Build more fact pairs on dollar limits, ages and years
#   - Use a table of current limits by tax year instead of passage text alone
# - Add the current tax year to the prompt and to the library, so old limits lose
#   to new ones
# - Use a fact check in the evaluation that reads the cited passage and the claim
#   together
#   - Validate it on a larger hand labeled set
# - Try online preference training (for example GRPO) with an NLI based reward,
#   checked by hand for new reward hacking
# - Train the 1.5B student with LoRA adapters, which would allow AdamW and longer
#   examples on the same 24 GB GPUs
