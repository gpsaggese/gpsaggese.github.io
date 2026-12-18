---
title: "Comparing AI Security Agents on a Python Vulnerability Benchmark"
draft: true
authors:
    - dakshigoel22
    - gbulusu12
    - aaditManiar
    - gpsaggese
date: 2026-12-12
description:
categories:
    - AI Research
    - LLM
    - Software Security
---

TL;DR: On 62 labelled Python snippets, the tools that find the most bugs raise the
most false alarms, and an agent's verify step is what keeps a small local model
from flagging everything.

<!-- more -->

## The Question

Rule based scanners, prompted language models, tracing agents, and models
fine-tuned for security all claim to find vulnerabilities. Most published comparisons
mix languages, datasets, and metrics, so it is hard to pick one. We ran one
comparison on Python code and aimed to answer the following research questions:

- Which tool finds the most real vulnerabilities with the fewest false alarms?
- Which kinds of bugs are easy to find, and which are hard?
- Does an agent loop help, compared with asking the same model once?

## The Benchmark

The benchmark has 62 Python snippets, each with a ground truth label:

- 20 seeded bugs covering 8 OWASP (Open Worldwide Application Security Project) 2025 categories
- 18 safe snippets: 9 safe twins of seeded bugs and 9 that only look risky
- 12 real CVEs (Common Vulnerabilities and Exposures) from Django, PyJWT, Jinja, requests, urllib3, Werkzeug, each with the
  code before and after the fix

Tools see anonymized copies without headers or hints. A snippet counts as flagged
if a tool reports anything on it, so every tool is scored the same way, even tools
that give no line number.

## The Tools

| Tool                               | What it is                                          |
| :--------------------------------- | :-------------------------------------------------- |
| Bandit, Semgrep                    | Rule-based static analysis                          |
| `gpt-oss-120b`, plain prompt       | One prompt per snippet, no agent loop               |
| Vulnhuntr                          | Source-to-sink tracing agent                        |
| Cisco `ai-deep-sast` (quick)       | Semgrep finds candidates, a local model explains    |
| VulnLLM-R-7B                       | Fine-tuned reasoning model, run alone               |
| LangGraph agent, Qwen3.5 4B and 9B | Small local model in an analyze, verify, emit graph |
| Qwen3.5 4B and 9B, single call     | Same models, called once, no graph (the control)    |
| RepoAudit                          | Repository-level data-flow agent                    |

## Scores of All Tools

Table 1 gives the snippet level scores of every tool on all 62 snippets (the
LangGraph 9B run has 61 scored). FPR is the share of safe snippets that a tool
flags; MCC is the Matthews correlation coefficient, which penalizes both misses
and false alarms.

_Table 1: Snippet-level scores on the 62-snippet benchmark._

| Tool                               | Precision | Recall |   F1 |  FPR |   MCC |
| :--------------------------------- | --------: | -----: | ---: | ---: | ----: |
| Bandit                             |      0.63 |   0.38 | 0.47 | 0.23 |  0.15 |
| Semgrep                            |      0.82 |   0.28 | 0.42 | 0.07 |  0.28 |
| Cisco quick                        |      0.71 |   0.47 | 0.57 | 0.20 |  0.28 |
| `gpt-oss-120b`, plain prompt       |      0.63 |   0.84 | 0.72 | 0.53 |  0.34 |
| Vulnhuntr                          |      0.71 |   0.47 | 0.57 | 0.20 |  0.28 |
| VulnLLM-R-7B                       |      0.79 |   0.34 | 0.48 | 0.10 |  0.29 |
| VulnLLM-R-7B, line prompt          |      0.88 |   0.44 | 0.58 | 0.07 |  0.42 |
| Qwen3.5-4B, single call            |      0.74 |   0.53 | 0.62 | 0.20 |  0.34 |
| Qwen3.5-9B, single call            |      0.51 |   0.91 | 0.65 | 0.93 | -0.05 |
| LangGraph Qwen3.5-4B, CoT+few-shot |      0.79 |   0.72 | 0.75 | 0.20 |  0.52 |
| LangGraph Qwen3.5-9B, CoT          |      0.80 |   0.65 | 0.71 | 0.17 |  0.49 |
| RepoAudit                          |      0.50 |   0.12 | 0.20 | 0.13 | -0.01 |

Figure 1 shows precision, recall, and F1 for the same tools.

![Precision, recall, and F1 of every tool on the 62-snippet benchmark](./Comparing_AI_Security_Agents.figs/fig1.all_agents_scores.png)

_Figure 1: Precision, recall, and F1 per tool. The LangGraph Qwen agents have the
highest F1; the two Qwen single calls have the highest recall._

## What We Found

### Finding Bugs Costs False Alarms

The plain `gpt-oss-120b` prompt finds 27 of 32 vulnerable snippets but flags 16 of
30 safe ones (recall 0.84, false positive rate 0.53). Semgrep flags 2 safe
snippets but finds 9 vulnerable ones (recall 0.28, false positive rate 0.07).
Figure 2 plots every tool by recall and false positive rate: the best tools are in
the top left, and the dashed line is a tool that flags snippets at random.

![Recall against false positive rate for each tool](./Comparing_AI_Security_Agents.figs/fig2.recall_vs_fpr.png)

_Figure 2: Recall against false positive rate (FPR). LG is the LangGraph agent._

### Small Local Models Are Competitive

The LangGraph agent with a 4B model, chain-of-thought, and few-shot prompting has
the best F1 (0.75, false positive rate 0.20). The 9B model with chain-of-thought
reaches 0.71 (false positive rate 0.17). Both run on a laptop at no cost. We
picked the best of eight prompt settings on this benchmark, and re-running them
with sampling lowers F1 to 0.66-0.70 for 4B and 0.54-0.67 for 9B.

### The Verify Step Does the Work

The control run calls the same model once, with no graph. The 9B model called once
finds 29 of 32 bugs but flags 28 of 30 safe snippets: its MCC is -0.05, so it flags
almost everything. The same model with the same prompt inside the graph has a
false positive rate of 0.10, at the cost of recall (0.91 falls to 0.50). For the
4B model, the graph with a plain prompt has a lower F1 than the single call (0.51
against 0.62) but a lower false positive rate (0.03 against 0.20). Figure 3 shows
both sizes.

![Single call against the LangGraph agent for Qwen3.5 4B and 9B](./Comparing_AI_Security_Agents.figs/fig3.graph_effect.png)

_Figure 3: Recall, false positive rate, F1, and MCC for the single call and for the
LangGraph agent, by model size._

## Which Bugs Are Easiest and Hardest to Find

Figure 4 shows recall by OWASP 2025 category for each tool, on the vulnerable
snippets only. The Qwen3.5-9B single call scores high everywhere because it flags
nearly every snippet, so we leave it out of the averages that follow.

![Recall by OWASP 2025 category for each tool](./Comparing_AI_Security_Agents.figs/fig4.owasp_recall_heatmap.png)

_Figure 4: Recall by OWASP 2025 category (n is the number of vulnerable snippets).
Darker is higher._

Figure 5 averages recall over the other 11 tool configurations. The orange line
spans the best and the worst tool in each category, and the light bars mark
categories with only one or two snippets, which are too small to rank.

![Mean recall by OWASP category across tool configurations](./Comparing_AI_Security_Agents.figs/fig5.owasp_mean_recall.png)

_Figure 5: Mean recall by OWASP 2025 category over 11 tool configurations, with the
range from the worst to the best tool._

- **Hardest: Authentication Failures** (5 snippets, mean recall 0.20). The best
  tool reaches 0.60, and Semgrep, VulnLLM-R, and the LangGraph Qwen-9B agent find
  none.
- **Hard: Broken Access Control** (7 snippets, mean 0.40). The tools disagree most
  here: Bandit finds 0 and Semgrep 1, while the plain `gpt-oss-120b` prompt finds 6
  and Vulnhuntr 5.
- **Easier: Injection** (10 snippets, mean 0.55) and **Cryptographic Failures** (4
  snippets, mean 0.55). Injection is covered best by the plain prompt (0.90).
  Vulnhuntr finds none of the 4 cryptographic bugs.
- **Real CVEs are harder than seeded bugs.** On average a seeded bug is flagged by
  6.8 of the 11 configurations, and a vulnerable CVE by 2.6. Three CVEs (CWE-287 in
  Django, CWE-327 in PyJWT, CWE-200 in requests) are missed by Bandit, Semgrep,
  Cisco quick, the plain prompt, Vulnhuntr, and VulnLLM-R.

## Other Observations

- Cisco quick detects exactly what Semgrep detects with the same rules: the local
  model adds explanations, not detections.
- Vulnhuntr and Cisco quick have identical aggregate scores but flag different
  snippets.
- RepoAudit, run with its null-pointer checker, finds 4 vulnerable snippets, which
  is expected for a checker built for another bug class.

## Limits

- 62 snippets and one run per setting: gaps of a few points are not established
- Categories with one or two snippets cannot be ranked
- The labels are a first-pass draft without a blind second review
- Local models are quantized and not directly comparable to the hosted 120b model
- Explanations and fixes are not scored, only detection, line, and weakness class

## Where to Look

The paper has the full method, tables, and per-category results. The code, results
notebook, and benchmark are in the project directory.

- Paper:
  [`paper/paper.tex`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask667_MSML610_Fall2026_Security_Agents/paper/paper.tex)
- Project README:
  [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask667_MSML610_Fall2026_Security_Agents/README.md)
