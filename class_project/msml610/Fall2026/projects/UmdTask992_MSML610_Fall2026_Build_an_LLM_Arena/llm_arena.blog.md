---
title: "LLM Arena: We Made One Model Fight Itself 4,160 Times"
draft: true
authors:
    - AmeyHengle
    - Priyanka06081218
date: 2026-12-16
description:
categories:
    - AI Research
    - LLM
---

# LLM Arena: We Made One Model Fight Itself 4,160 Times

Amey Hengle (UID 122283961) and Priyanka Sadam (UID 122191822)

TL;DR: We made 16 sampling settings of one small language model fight each other
4,160 times and learned that the sampling rule matters more than the
temperature, that nothing beats greedy decoding, and that a stronger LLM judge
does not sharpen the ranking.

<!-- more -->

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig1.bracket_reveal.gif" alt="The arena's bracket: contenders reveal their sampling settings when they are knocked out" width="720">
</p>

## Background

Leaderboards such as [Chatbot Arena](https://arxiv.org/abs/2403.04132) rank
language models by showing a judge two anonymous answers to the same prompt and
asking which one is better. The votes are then turned into ratings with the
Bradley-Terry model, which is closely related to the Elo ratings used in chess.
Increasingly the judge is itself a large language model, an LLM judge, as in
[MT-Bench](https://arxiv.org/abs/2306.05685). An LLM judge is cheap and never
tires, but it is known to favor longer answers and
[the answer shown first](https://arxiv.org/abs/2406.07791), especially when the
two answers are close in quality.

When a language model writes, it picks each next word from a ranked list of
candidates. The **temperature** sets how often it takes a less likely word, and
the **truncation rule** removes unlikely words before the pick. Almost every
deployment sets both, usually with little evidence about what they do to
quality. A newer rule, [min-p sampling](https://arxiv.org/abs/2407.01082), was
proposed to keep text coherent even at high temperature, a claim that has since
been [debated](https://arxiv.org/abs/2506.13681).

## Problem Statement

Arenas are mostly used to compare different models, whose differences in
knowledge and skill are often large. We asked whether an arena can still tell
apart contestants that are all the same model and differ only in how their words
are sampled. Such contestants know exactly the same things but differ in
fluency, length and coherence, which are precisely the traits an LLM judge is
known to be swayed by. That makes them a hard and well-controlled test of the
arena itself.

We asked four research questions (RQs). The first is ours, and the other three
are the questions of the original project:

- **RQ1**: How do the temperature and the truncation rule change answer quality?
- **RQ2**: How many judgments does a stable ranking need?
- **RQ3**: Does a small LLM judge rank the settings as human experts and a
  stronger LLM judge would?
- **RQ4**: Does the best setting change with the kind of question?

## Experimental Setup

The figure gives an overview of the arena, from the question to the final
ranking.

<!--  rendered_images:begin -->
<!--  ```tikz -->
<!--  \usetikzlibrary{arrows.meta} -->
<!--  \definecolor{greenfill}{HTML}{A9DDB0} -->
<!--  \definecolor{greenline}{HTML}{4F9A5C} -->
<!--  \definecolor{greentext}{HTML}{1F4E2E} -->
<!--  \definecolor{orangefill}{HTML}{FFC98A} -->
<!--  \definecolor{orangetint}{HTML}{FFF3E3} -->
<!--  \definecolor{orangeline}{HTML}{D98E2B} -->
<!--  \definecolor{orangetext}{HTML}{6B4517} -->
<!--  \definecolor{tealfill}{HTML}{B7DDD0} -->
<!--  \definecolor{tealline}{HTML}{6FA890} -->
<!--  \definecolor{tealtext}{HTML}{1F4E39} -->
<!--  \definecolor{redfill}{HTML}{F4A6A6} -->
<!--  \definecolor{redline}{HTML}{D64545} -->
<!--  \definecolor{redtext}{HTML}{7A1F1F} -->
<!--  \definecolor{bluetint}{HTML}{EAF2FC} -->
<!--  \definecolor{blueline}{HTML}{3C6FB0} -->
<!--  \definecolor{bluetext}{HTML}{1F4E79} -->
<!--  \definecolor{neutralfill}{HTML}{F4F6F8} -->
<!--  \definecolor{neutralline}{HTML}{C7D0DA} -->
<!--  \definecolor{ink}{HTML}{3A4A5C} -->
<!--  \definecolor{muted}{HTML}{5B6B7C} -->
<!--  \definecolor{arrow}{HTML}{7B8794} -->
<!--  \begin{tikzpicture}[ -->
<!--    font=\sffamily, -->
<!--    >={Stealth[length=2mm]}, -->
<!--    panel/.style={rounded corners=6pt, line width=0.8pt}, -->
<!--    card/.style={rounded corners=5pt, line width=0.8pt, align=center}, -->
<!--    pill/.style={draw=orangeline, fill=orangefill, text=orangetext, rounded corners=4pt, -->
<!--                 line width=0.8pt, minimum width=2.7cm, minimum height=0.52cm, font=\sffamily\footnotesize}, -->
<!--    title/.style={font=\sffamily\small\bfseries}, -->
<!--    sub/.style={font=\sffamily\scriptsize, text=muted}, -->
<!--    flow/.style={->, draw=arrow, line width=0.8pt} -->
<!--  ] -->
<!--  % Input: the prompt. -->
<!--  \node[card, draw=greenline, fill=greenfill, minimum width=2.0cm, minimum height=1.45cm] (prompt) at (1.0, 3.7) -->
<!--    {{\small\bfseries\color{greentext}Prompt}\\[1pt]{\scriptsize\color{greentext}MT-Bench}\\[-2pt]{\scriptsize\color{greentext}question}}; -->
<!--  % Contestants: one model, many settings. -->
<!--  \draw[panel, draw=orangeline, fill=orangetint] (2.55, 1.15) rectangle (6.35, 6.25); -->
<!--  \node[title, text=orangetext] at (4.45, 5.9) {One open-weight model}; -->
<!--  \node[sub] at (4.45, 5.52) {16 settings, each a contestant}; -->
<!--  \node[pill] at (4.45, 4.9) {Greedy}; -->
<!--  \node[pill] at (4.45, 4.2) {No truncation}; -->
<!--  \node[pill] at (4.45, 3.5) {Top-p 0.9}; -->
<!--  \node[pill] at (4.45, 2.8) {Min-p 0.1}; -->
<!--  \node[sub, align=center] at (4.45, 1.75) {five temperatures, 0.6 to 2.2,\\plus a twin with another seed}; -->
<!--  % Blind match-up of two contestants' answers. -->
<!--  \draw[panel, draw=neutralline, fill=neutralfill] (6.95, 1.15) rectangle (9.75, 6.25); -->
<!--  \node[title, text=ink] at (8.35, 5.9) {Blind match-up}; -->
<!--  \node[sub] at (8.35, 5.52) {2 settings, judged twice}; -->
<!--  \node[card, draw=orangeline, fill=orangefill, minimum width=2.3cm, minimum height=1.2cm] (ansA) at (8.35, 4.45) -->
<!--    {{\small\bfseries\color{orangetext}Answer A}\\[1pt]{\scriptsize\color{orangetext}(setting hidden)}}; -->
<!--  \node[card, draw=orangeline, fill=orangefill, minimum width=2.3cm, minimum height=1.2cm] (ansB) at (8.35, 2.65) -->
<!--    {{\small\bfseries\color{orangetext}Answer B}\\[1pt]{\scriptsize\color{orangetext}(setting hidden)}}; -->
<!--  % Judges. -->
<!--  \node[card, draw=tealline, fill=tealfill, minimum width=3.35cm, minimum height=1.15cm] (llm) at (12.45, 4.7) -->
<!--    {{\small\bfseries\color{tealtext}LLM judge}\\[1pt]{\scriptsize\color{tealtext}Qwen2.5 7B: A / B / tie}}; -->
<!--  \node[card, draw=redline, fill=redfill, minimum width=3.35cm, minimum height=1.15cm] (human) at (12.45, 2.4) -->
<!--    {{\small\bfseries\color{redtext}Human (expert) judge}\\[1pt]{\scriptsize\color{redtext}audits the LLM judge}}; -->
<!--  \draw[dashed, draw=ink, line width=0.8pt] (llm.south) -- (human.north) -->
<!--    node[midway, right=2pt, font=\sffamily\bfseries\footnotesize, text=ink] {RQ3}; -->
<!--  % Output: the ranking. -->
<!--  \draw[panel, draw=blueline, fill=bluetint] (14.75, 1.15) rectangle (18.55, 6.25); -->
<!--  \node[title, text=bluetext] at (16.65, 5.9) {Ranking}; -->
<!--  \node[sub] at (16.65, 5.52) {Bradley-Terry, 95\% CI}; -->
<!--  \foreach \lab/\val/\hw/\y in {Min-p/1080/34/4.75, Greedy/1077/29/4.05, Top-p/1035/38/3.35, No trunc./870/43/2.65} { -->
<!--    \node[anchor=east, font=\sffamily\footnotesize, text=muted] at (16.3, \y) {\lab}; -->
<!--    \pgfmathsetmacro{\len}{(\val - 760) / 340 * 1.7} -->
<!--    \pgfmathsetmacro{\hl}{\hw / 340 * 1.7} -->
<!--    \fill[blueline] (16.4, \y - 0.14) rectangle ({16.4 + \len}, \y + 0.14); -->
<!--    \draw[ink, line width=0.6pt] ({16.4 + \len - \hl}, \y) -- ({16.4 + \len + \hl}, \y); -->
<!--    \draw[ink, line width=0.6pt] ({16.4 + \len - \hl}, \y - 0.08) -- ({16.4 + \len - \hl}, \y + 0.08); -->
<!--    \draw[ink, line width=0.6pt] ({16.4 + \len + \hl}, \y - 0.08) -- ({16.4 + \len + \hl}, \y + 0.08); -->
<!--  } -->
<!--  \node[sub] at (16.65, 1.75) {mean rating per rule, turn 1}; -->
<!--  % Flow. -->
<!--  \draw[flow] (prompt.east) -- (2.55, 3.7); -->
<!--  \draw[flow] (6.35, 3.7) -- (6.95, 3.7); -->
<!--  \draw[flow] (9.75, 3.55) to[out=0, in=180] (llm.west); -->
<!--  \draw[flow, dashed] (9.75, 3.55) to[out=0, in=180] (human.west); -->
<!--  \draw[flow] (llm.east) to[out=0, in=180] (14.75, 3.7); -->
<!--  \end{tikzpicture} -->
<!--  ``` -->
<!--  label=fig:setup -->
<!--  caption=The setup: one model's sampling settings meet in blind match-ups, an LLM judge decides them, a human expert judge audits the LLM judge, and the verdicts become a ranking -->
<!--  rendered_images:end -->
<!--  render_images:begin -->

<p align="center">
  <img src="./llm_arena.blog.md.figs/llm_arena.blog.1.png" alt="The setup: one model's sampling settings meet in blind match-ups, an LLM judge decides them, a human expert judge audits the LLM judge, and the verdicts become a ranking" width="760">
</p>

<!--  render_images:end -->

Every contestant is [Llama 3.2 3B Instruct](https://arxiv.org/abs/2407.21783), a
small open-weight model that we ran locally through
[Ollama](https://github.com/ollama/ollama). What changes from one contestant to
the next is only how the model picks its words. The simplest contestant uses
greedy decoding, which always takes the single most likely next word and
therefore gives the same answer every time. The other 15 contestants sample at
one of five temperatures between 0.6 and 2.2, under one of three truncation
rules. The temperature reshapes the model's probabilities before each pick:
values below 1 sharpen them toward the likely words, and values above 1 flatten
them so that rare words are picked more often. A temperature of 2.2 is far
beyond what anyone would use in practice, and we included it to put the
truncation rules under stress.

The truncation rules differ in which words they let the model pick from. With no
truncation, the model samples from its entire vocabulary, so even a nonsensical
word keeps a small chance at every step, and at high temperature that chance
stops being small. Top-p 0.9, also called
[nucleus sampling](https://arxiv.org/abs/1904.09751), keeps the smallest set of
most likely words whose probabilities add up to 90% and discards the rest. Min-p
0.1 keeps every word that is at least a tenth as likely as the most likely word.
The difference is subtle but matters. Top-p keeps whatever words are needed to
reach 90% of the probability, which can include a long tail of unlikely words
that a high temperature then promotes. The min-p cut-off is tied to the most
likely word instead, so a confident model keeps only a few candidates and an
uncertain one keeps more.

We also added a twin: a second copy of one setting, top-p 0.9 at temperature
0.6, that differs only in its random seed. The twin meets only its sibling, on
all 80 questions, and a fair arena should rate the two equally. Any gap between
them measures the noise of the whole pipeline, from sampling to judging to
rating.

The questions are the 80 two-turn questions of MT-Bench, ten in each of eight
categories: writing, roleplay, reasoning, math, coding, extraction, STEM and
humanities. In the second turn, a follow-up question, each setting continues
from its own first answer. Every answer was capped at 1,024 tokens, and 552 of
the 2,720 answers hit that cap, most of them from the untruncated settings at
high temperature.

The LLM judge is [Qwen2.5 7B Instruct](https://arxiv.org/abs/2412.15115), also
run locally, with the prompt that MT-Bench uses for pairwise comparisons. It
sees the question and two answers labeled A and B, without knowing which
settings wrote them, and replies A, B or tie. For math, reasoning and coding
questions it also sees MT-Bench's reference answer. Using
[Inflection AI's corrected MT-Bench](https://github.com/InflectionAI/Inflection-Benchmarks),
we later found that 13 of those 30 reference answers are wrong or rest on a
flawed premise. Dropping those questions leaves the ranking almost unchanged.

A fight is one verdict on two answers to the same question. Because LLM judges
tend to prefer the answer shown first, every match-up is fought twice with the
answers swapped, and a setting wins only if it wins both times; otherwise the
match-up counts as a tie. Each of the 120 pairs of settings met on eight
questions, one from each category, on both turns, and the twins met on all 80
questions. That makes 2,080 match-ups and 4,160 verdicts, all of them produced
on one laptop.

The verdicts become ratings with the Bradley-Terry model, on a scale where the
average setting sits at 1000 and a 100-point gap means the stronger setting wins
about 64% of its match-ups. To put error bars on the ratings, we resample whole
questions rather than single votes, because all the votes on one question reuse
the same answers and are [not independent](https://arxiv.org/abs/2411.00640).
When we compare many settings at once, we also correct for multiple testing, so
that a few lucky gaps do not look significant.

Two independent checks audit the LLM judge. MT-Bench released votes from human
experts on pairs of answers from six other models, and we ran our judge on 300
of those items to see how often it agrees with the experts and with the GPT-4
judge that MT-Bench used. We also asked a much stronger LLM judge, Claude Opus
5.5, to judge 200 of our own match-ups in both orders: 140 close calls, in which
both answers finished on their own, 30 in which one answer ran into the length
cap, and 30 twin match-ups.

Finally, we turned the stored verdicts into a [Gradio](https://www.gradio.app)
tournament app. The 16 settings are seeded into a bracket under hidden names,
and each game is a series on real questions. Every game replays a verdict that
the LLM judge actually gave, so the app shows the same results the ranking was
built from. Players can also cast their own votes, which the app records next to
the judge's.

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig2.series_game.png" alt="A series game: two hidden contenders answer the same question" width="720">
</p>

## Results and Discussion

### RQ1: What Do Temperature and Truncation Do?

To summarize how each truncation rule responds to temperature, we fit a straight
line through its five ratings and report the slope: the change in rating per
+1.0 of temperature, with its 95% interval.

| **Truncation rule** | **Turn 1**          | **Turn 2**          |
| ------------------- | ------------------- | ------------------- |
| No truncation       | -255 (-301 to -212) | -299 (-341 to -259) |
| Top-p 0.9           | -95 (-135 to -60)   | -66 (-98 to -37)    |
| Min-p 0.1           | +10 (-18 to +36)    | +15 (-13 to +43)    |
| Top-p minus min-p   | -105 (-151 to -61)  | -82 (-124 to -40)   |

Every slope except min-p's is significant after correcting for multiple tests.
Without truncation, a setting loses about 255 points for every +1.0 of
temperature on the first turn, which takes it from competitive to hopeless
within the range we tested. Top-p loses about 95 points, and min-p shows no
measurable decline at all, so the difference between top-p and min-p is itself
significant on both turns. The second turn tells the same story, and the
rankings of the two turns agree closely, with a Spearman correlation of 0.90.

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig3.ratings_by_temperature.png" alt="Ratings of the settings by temperature, one line per truncation rule; the gray band is greedy decoding" width="560">
</p>

The chart shows what the slopes mean in practice. Without truncation, the
answers collapse from temperature 1.4: 88% of them run into the 1,024-token cap
at 1.4, and all of them do at 1.8 and 2.2. These are not repetition loops but
strings of unrelated words, often mixing several scripts. On a simple remainder
puzzle at temperature 2.2, the min-p setting still worked through the arithmetic
and gave the right answer, while the untruncated setting wrote "Enlightenment
LEDs Maritime sitcom Monsters". Under min-p, no answer reaches the cap from
temperature 1.4 upward, and the answers stay about as long as those of greedy
decoding.

The next chart compares every setting with greedy decoding. Filled markers are
gaps that remain significant after correcting for testing 15 settings at once.

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig4.gaps_to_greedy.png" alt="Rating gap of every setting to greedy decoding with its 95% interval, and the gap between the two twins" width="560">
</p>

Five settings lose clearly to greedy decoding: the three untruncated settings at
temperature 1.4 and above, which trail it by 307 to 401 points, and top-p at 1.8
and 2.2 on the first turn. None wins. The nine best settings, greedy decoding
included, lie within 47 points of each other, and the two twins tie at exactly 0
points, with an interval of -39 to +39. Min-p did not make the model better than
greedy decoding; it made high temperature safe. That agrees with the
[finding](https://aclanthology.org/2025.naacl-long.211/) that greedy decoding is
hard to beat on most tasks, and it supports the narrower version of the min-p
claim, coherence at high temperature, rather than the claim of better answers.

### RQ2: How Many Judgments Does a Stable Ranking Need?

Each pair of settings met on eight questions. To see how the uncertainty depends
on that number, we estimated every gap to greedy decoding again using only 2, 4
or 6 of each pair's questions, drawn at random five times.

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig5.vote_budget.png" alt="Uncertainty of the rating gaps against the number of questions per pair, measured and projected" width="560">
</p>

The intervals shrink with the square root of the number of questions, as
expected: their average half-width falls from 67 points with two questions per
pair to 49 points with all eight. Extending that curve, pinning every gap to
within about 25 points would take 31 questions per pair, or 7,600 verdicts per
turn instead of 2,080, roughly four times our budget. A precision of 15 points
would need 86 questions per pair, more than MT-Bench contains.

The coarse ranking is already stable. When we split the questions into two
random halves and rank the settings on each half, the two rankings agree well
overall, with a Spearman correlation of 0.76, because the collapsed settings
land at the bottom either way. Among the 13 settings that still write coherent
text, the agreement falls to 0.51, so the order at the top depends on which
questions happen to be asked. This is in line with
[estimates](https://arxiv.org/abs/2601.09084) that near-even preferences need
hundreds to thousands of judgments. The app makes the same point visible: about
a quarter of best-of-5 series end level, and the app reports them as "too close
to call" rather than inventing a winner.

### RQ3: Does the LLM Judge Rank Like Humans and a Stronger Judge?

On the 300 MT-Bench items with expert votes, our 7B judge agrees with the
experts 83% of the time when it picks a winner, close to the 85% of MT-Bench's
GPT-4 judge and the 85% at which two experts agree with each other. It returns
more ties than either, so when ties are counted its agreement drops to 60%,
against 66% for GPT-4. One caveat is that these votes have been public since
2023, so a newer judge may have seen them during training.

On our own match-ups the judge is far less decided. The answer shown first wins
58.7% of its verdicts that pick a winner, and on close calls it gives the same
verdict in both orders only 57% of the time, so 70% of the close match-ups end
as ties once the two orders are combined. Length, by contrast, matters little
here: the longer answer wins only 55% of the decisive close-call verdicts.

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig6.two_judges.png" alt="Left: share of match-ups called a tie by each judge. Right: share of close-call picks that agree with the overall ranking of the settings" width="640">
</p>

The stronger judge, Claude Opus 5.5, is much more decisive on the same close
calls. It gives the same verdict in both orders 89% of the time, shows no
preference for the first answer, and leaves only 31% of close match-ups tied,
against 66% for the 7B judge. If its decisive verdicts were as informative as
the 7B judge's, that alone would halve the number of votes the arena needs.

They are not measurably more informative. We checked each decisive verdict
against a ranking of the settings built from the 7B judge's verdicts on all the
other match-ups. The stronger judge's picks follow that ranking 59% of the time,
against 62% for the 7B judge, and the information each of its votes carries is
not significantly higher. Because that ranking comes from the 7B judge, the test
might favor it, but a ranking built from the second turn, which shares no
answers with these match-ups, gives the same result. The twins explain why:
between two copies of the same setting, where there is nothing to find, the
stronger judge still picks a winner 70% of the time, splitting its picks evenly
between the two. A decisive judge resolves the difference between the two
answers in front of it, and with one answer per setting and question, that
difference is mostly noise as far as the settings are concerned.

### RQ4: Does the Kind of Question Change the Winner?

High temperature is often recommended for creative writing and avoided for math,
so we repeated the slope test within each MT-Bench category, and within two
groups: open-ended questions (writing, roleplay, STEM and humanities) and
closed-ended ones (math, reasoning, coding and extraction).

<p align="center">
  <img src="./llm_arena.blog.md.figs/fig7.question_categories.png" alt="Rating change per +1.0 of temperature for top-p 0.9 and min-p 0.1 in each question category" width="560">
</p>

The pattern is the same everywhere. Top-p declines with temperature in six of
the eight categories and stays flat in math and extraction, while min-p stays
flat in all of them. The gap between the two rules is about as large on
open-ended questions, -105 points per +1.0 of temperature, as on closed-ended
ones, -81 points, and no category rewards high temperature. Each category holds
only 120 match-ups, though, so only large effects could have shown up, and a
smaller advantage for creative tasks cannot be ruled out.

## Conclusion

We set out to answer the original project's questions on an arena of
near-identical contestants, and each now has an answer grounded in data. For
RQ1, the truncation rule rather than the temperature decides whether answers
survive: min-p stays level with greedy decoding up to temperature 2.2, and no
setting beats greedy decoding. For RQ2, eight questions per pair separate the
degraded settings but not the nine best, which would need roughly four times the
judgments. For RQ3, the 7B judge agrees with human experts about as often as
GPT-4 when it commits, and a stronger judge, though more decisive, does not
order the settings more reliably. For RQ4, the winner does not detectably change
with the kind of question. Together, the results suggest that when contestants
are this close, an arena is limited more by the answers and questions it samples
than by the strength of its judge.

## Future Work

Three extensions follow from what we left unmeasured. First, several answers per
setting and question would average out the answer-level noise that limited RQ2
and RQ3, and would let us measure diversity, the property that high temperatures
are meant to buy and that we did not test. Second, votes from people playing the
arena app would check the LLM judge against humans on our own answers rather
than on MT-Bench's. The larger step, proposed in the original project, is to use
the arena as a shared measurement backend for agent comparisons, starting with
[Comparison of Data Science Agents](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Comparison_of_Data_Science_Agents.md).
There, the analyses that two agents produce on the same dataset would meet in
blind match-ups instead of being scored with a hand-weighted rubric, a rating
per dataset would show whether the agent rankings reverse from one dataset to
another, and experts would audit the LLM judge on the close calls. The
safeguards of this study carry over directly: swapped orders, a twin to measure
the noise floor, and a vote budget planned in advance.

Everything is public:

- **Original problem**:
  [Issue #992](https://github.com/gpsaggese/gpsaggese.github.io/issues/992)
- **Arena code and first study**:
  [PR #1038](https://github.com/gpsaggese/gpsaggese.github.io/pull/1038)
- **Decoding study (RQ1 to RQ4)**:
  [PR #1106](https://github.com/gpsaggese/gpsaggese.github.io/pull/1106)
- **Code and data**:
  [project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena)
- **Paper**:
  [`paper/paper.pdf`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena/paper/paper.pdf)

This project was done for MSML610 at the University of Maryland. We thank GP for
his guidance.

## References

- Bradley, R. A., and Terry, M. E. (1952).
  [Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://doi.org/10.2307/2334029).
  Biometrika
- Chiang, W.-L., et al. (2024).
  [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132).
  ICML 2024
- Grattafiori, A., et al. (2024).
  [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). arXiv
- Holtzman, A., et al. (2020).
  [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751).
  ICLR 2020
- Inflection AI (2024).
  [Inflection-Benchmarks: MT-Bench Inf](https://github.com/InflectionAI/Inflection-Benchmarks).
  GitHub
- Lee, W. Y. (2026).
  [How Many Human Judgments Are Enough? Feasibility Limits of Human Preference Evaluation](https://arxiv.org/abs/2601.09084).
  arXiv
- Miller, E. (2024).
  [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640).
  arXiv
- Nguyen, M. N., et al. (2025).
  [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082).
  ICLR 2025
- Qwen Team (2024).
  [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). arXiv
- Schaeffer, R., Kazdan, J., and Denisov-Blanch, Y. (2026).
  [Min-p, Max Exaggeration: A Critical Analysis of Min-p Sampling in Language Models](https://arxiv.org/abs/2506.13681).
  TMLR
- Shi, L., et al. (2025).
  [Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge](https://arxiv.org/abs/2406.07791).
  IJCNLP-AACL 2025
- Song, Y., et al. (2025).
  [The Good, The Bad, and The Greedy: Evaluation of LLMs Should Not Ignore Non-Determinism](https://aclanthology.org/2025.naacl-long.211/).
  NAACL 2025
- Zheng, L., et al. (2023).
  [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
  NeurIPS 2023 Datasets and Benchmarks
