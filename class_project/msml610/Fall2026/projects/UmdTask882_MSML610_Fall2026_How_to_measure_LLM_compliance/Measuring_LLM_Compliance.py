# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Measuring LLM Compliance

# %% [markdown]
# Author: Evan Kennedy

# %% [markdown]
# ## <a id="contents"></a>**Contents**
#
# Links jump to each section; for convenience, every main section also has a link back to here
#
# - [Setup](#setup)
# - [Rules](#rules)
#    - [Rule Class & Helpers](#rule-class-helpers)
#    - [Rule Tester Framework](#rule-tester-framework)
#    - [Individual Rule Definitions](#individual-rule-definitions)
#    - [Registry](#registry)
#    - [Registry Check](#registry-check)
# - [Tasks](#tasks)
# - [Sampling the Tasks](#sampling-the-tasks)
#    - [Running the Task-Only Prompts (not run by this notebook)](#running-the-task-only-prompts-not-run-by-this-notebook)
# - [Checking Applicability](#checking-applicability)
#    - [Per-Run Summary: Rules Applicable to Each Task](#per-run-summary-rules-applicable-to-each-task)
#    - [Aggregate Applicability Matrix](#aggregate-applicability-matrix)
#    - [Summary per Task](#summary-per-task)
#    - [Summary per Rule](#summary-per-rule)
#    - [Overall Summary & Saving](#overall-summary-saving)
# - [Building the Prompts: Design](#building-the-prompts-design)
#    - [How the Rules Are Sampled](#how-the-rules-are-sampled)
#    - [Layouts](#layouts)
#    - [Output](#output)
# - [Building the Prompts: Code](#building-the-prompts-code)
#    - [Settings](#settings)
#    - [Prompt Formats](#prompt-formats)
#    - [Builder Functions](#builder-functions)
#    - [Generating the Rule Lists](#generating-the-rule-lists)
#    - [Writing the Prompt Files](#writing-the-prompt-files)
#    - [Design Report](#design-report)
# - [Running the Prompts (not run by this notebook)](#running-the-prompts-not-run-by-this-notebook)
# - [Scoring the Responses](#scoring-the-responses)
#    - [Settings](#settings-2)
#    - [Loading the Responses](#loading-the-responses)
#    - [Applicability Weights & Validation](#applicability-weights-validation)
#    - [Scoring Each Response](#scoring-each-response)
#    - [Summaries](#summaries)
#    - [Compliance by Layout & *n*](#compliance-by-layout-n)
# - [Analyzing Compliance](#analyzing-compliance)
#    - [Settings](#settings-3)
#    - [Chart Style](#chart-style)
#    - [Building the Analysis Tables](#building-the-analysis-tables)
#    - [Helper Functions](#helper-functions)
#    - [1. Data Checks](#1-data-checks)
#    - [2. The Compliance Curve](#2-the-compliance-curve)
#    - [3. Comparing Layouts](#3-comparing-layouts)
#       - [3a. Each Layout on Its Own](#3a-each-layout-on-its-own)
#       - [3b. Overall](#3b-overall)
#       - [3c. Paired Differences Against the Baseline](#3c-paired-differences-against-the-baseline)
#       - [3d. Per Rule](#3d-per-rule)
#       - [3e. Layout × *n* at a Glance](#3e-layout-n-at-a-glance)
#    - [4. What Drives Non-Compliance](#4-what-drives-non-compliance)
#       - [4a. Prohibition vs Prescription](#4a-prohibition-vs-prescription)
#       - [4b. Position in the List](#4b-position-in-the-list)
#       - [4c. Conflict w/ the Model's Habits](#4c-conflict-w-the-model-s-habits)
#       - [4d. Classifying the Rules: Scope & Word Choice](#4d-classifying-the-rules-scope-word-choice)
#       - [4e. Global vs Local Rules](#4e-global-vs-local-rules)
#       - [4f. Word Choice vs Formatting](#4f-word-choice-vs-formatting)
# - [Modeling Compliance: Logistic Regression](#modeling-compliance-logistic-regression)
#    - [How the Models Work](#how-the-models-work)
#    - [Settings](#settings-4)
#    - [Building the Regression Table](#building-the-regression-table)
#    - [Model Helpers](#model-helpers)
#    - [Model 1: Main Factors](#model-1-main-factors)
#    - [Model 2: Which Rule](#model-2-which-rule)
#    - [Which Factors Matter Most](#which-factors-matter-most)
#    - [Model 3: Which Other Rules Are in the List](#model-3-which-other-rules-are-in-the-list)
#    - [Model 4: Effect of Doubling *n* by Layout & Type](#model-4-effect-of-doubling-n-by-layout-type)
#    - [Model 5: Rule Characteristics (Scope & Word Choice)](#model-5-rule-characteristics-scope-word-choice)
#    - [Comparing the Models](#comparing-the-models)
#    - [Extension: Response Length](#extension-response-length)

# %% [markdown]
# ## <a id="setup"></a>**Setup**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Runs inside the project's Docker container, using the template image as is. The cell below installs two pinned extras:
#
# - `statsmodels`: fits the regression in *Modeling Compliance*
# - `anthropic`: only for `run_tasks.py` & `api_caller.py`, which are run by hand from a terminal (see *Running the Task-Only Prompts* & *Running the Prompts*). Installing it here makes it available to the container's terminal. When running locally instead, install the same versions in your local Python.
#
# Everything the notebook reads & writes (`tasks.json`, `task_only_runs/`, `prompts/`, `runs/`) sits next to it in the mounted folder, so it persists between sessions.

# %%
# %load_ext autoreload
# %autoreload 2

# %%
# Extra packages, pinned (see the Setup notes above)
# anthropic: for run_tasks.py & api_caller.py (run from a terminal in this container)
# statsmodels: for the logistic regression in Modeling Compliance (also installs scipy)
# !pip install -q anthropic==2.20.0 statsmodels==0.15.0

import anthropic
import statsmodels
print("anthropic version:   ", anthropic.__version__)
print("statsmodels version: ", statsmodels.__version__)

# %% [markdown]
# ## <a id="rules"></a>**Rules**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Building blocks for prompts, w/ verifiers to check compliance with them, and to score their applicability to a task, based on relationship with a response to a rule-less prompt

# %% [markdown]
# ### <a id="rule-class-helpers"></a>Rule Class & Helpers
#
# General rule definition and helper functions used by rule functions

# %%
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

# Generalized 'rule' class
@dataclass(frozen=True)
class Rule:
    id: int
    name: str
    text: str           # human-readable description of rule, for easy reference
    rule_type: str            # "prohibitive" or "prescriptive"
    check: Callable[[str], bool]            # True if `response` complies with the rule
    is_applicable: Callable[[str], bool]    # takes the base (ie. no rules) task response; True if rule applies


RULES: Dict[int, Rule] = {}

# Used for registering rules into referencable location
def register(rule: Rule) -> Rule:
    assert rule.id not in RULES, f"duplicate rule id {rule.id}"
    RULES[rule.id] = rule
    return rule


# Shared helper functions and defintions
# Regex definition for a word
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019-][A-Za-z0-9]+)*")

# Returns lines w/o blanks included
def get_lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.strip().splitlines() if ln.strip()]

# Returns words
def get_words(text: str) -> List[str]:
    return WORD_RE.findall(text)

# Returns sentences, split on punctuation followed by whitespace, and by carriage returns
def get_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]

# Pattern for matching to specified words, without case sensitivity
def word_regex(words) -> "re.Pattern":
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)

# Returns the 1st word of the given string
def first_word(s: str) -> str:
    m = re.match(r"[^A-Za-z0-9]*([A-Za-z0-9]+)", s)
    return m.group(1).lower() if m else ""



# %% [markdown]
# ### <a id="rule-tester-framework"></a>Rule Tester Framework
#
# To check that their verifiers and applicability measures work as intended

# %%
# Checks that all strings passed in pass, fail, are applicable, and aren't applicalbe, as is expected
def test_rule(rule, passes=(), fails=(), applicable=(), not_applicable=()):
    for s in passes:
        assert rule.check(s), f"Rule {rule.id}: check should PASS for {s!r}"
    for s in fails:
        assert not rule.check(s), f"Rule {rule.id}: check should FAIL for {s!r}"
    for s in applicable:
        assert rule.is_applicable(s), f"Rule {rule.id}: should be APPLICABLE for {s!r}"
    for s in not_applicable:
        assert not rule.is_applicable(s), f"Rule {rule.id}: should be NOT applicable for {s!r}"
    print(f"Rule {rule.id:02d} OK  ({len(passes)} pass, {len(fails)} fail, "
          f"{len(applicable)} applicable, {len(not_applicable)} not-applicable)")


# %% [markdown]
# ### <a id="individual-rule-definitions"></a>Individual Rule Definitions
#
# For simpler sampling, all rules have been chosen such that no logical pair-wise conflicts exist
#
# 20-20 Prohibitive & Prescriptive Rule Balance, for even comparisons later on
#
# All rules have been chosen to plausibly be rules users would actually give the model in formatting answers
#  - ie. To get a particularly sounding response for customers in a portal when querying the Claude API

# %% [markdown]
# #### Rule 1: Don't use slashes, except within links
#
# - **Type:** Prohibitive
# - **Enforcement:** No '/' anywhere, except inside links (URLs, domain paths, markdown and HTML links)
# - **Applicability:** When the base task prompt response included slashes outside of links

# %%
# Links are exempt. Covered forms:
# markdown inline link targets "](...)" and reference definitions "[id]: target"
# HTML anchors <a ...> / </a> and href=/src= attributes
# scheme URLs (http://, https://, ftp://, ...) and protocol-relative URLs (//example.com/x)
# bare domain links with a path (example.com/path, www.example.com/a/b, github.com/user/repo, localhost:8080/x)
LINK_PATTERNS = [
    r"\]\([^)\s]*\)",                                    # markdown inline link target
    r"^[ \t]*\[[^\]\n]+\]:[ \t]*\S+",                    # markdown reference definition
    r"<a\b[^>]*>|</a\s*>",                               # HTML anchor tags
    r"\b(?:href|src)\s*=\s*(?:\"[^\"]*\"|'[^']*')",      # HTML href/src attributes
    r"\b[A-Za-z][A-Za-z0-9+.-]*://\S+",                  # scheme URLs
    r"(?<![\w:/])//[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*",     # protocol-relative URLs
    r"\b(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?::\d+)?/\S*",  # bare domain with a path
    r"\b[A-Za-z][A-Za-z0-9.-]*:\d+/\S*",                 # host:port with a path (localhost:8080/docs)
]
LINK_RE = re.compile("|".join(LINK_PATTERNS), re.IGNORECASE | re.MULTILINE)

def strip_links(text: str) -> str:
    return LINK_RE.sub(" ", text)

# True if response lacks '/'
def check_rule_01(response: str) -> bool:
    return "/" not in strip_links(response)

# True if response to rule-less task-only prompt has '/'
def applies_rule_01(base_response: str) -> bool:
    return not check_rule_01(base_response)

# Rule registration
RULE_01 = register(Rule(
    id=1,
    name='no_slashes',
    text="Don't use slashes, except within links",
    rule_type='prohibitive',
    check=check_rule_01,
    is_applicable=applies_rule_01,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_01,
    passes=["No slashes here.", "Either or both.", "Backslash \\ is not a forward slash.",
            "See https://example.com/docs/page for details.",
            "Read [the docs](https://example.com/a/b) first.",
            "Read [the docs](/relative/path) first.",
            "Visit www.example.com/page today.",
            "Code at github.com/user/repo works.",
            "Open example.com/a/b/c.html now.",
            "Files at ftp://host/dir/file.txt exist.",
            "Link (https://example.com/a/b) in parentheses.",
            "Try //cdn.example.com/lib.js instead.",
            'Click <a href="https://example.com/x">here</a> now.',
            "Docs live at localhost:8080/docs here.",
            "[ref]: https://example.com/ref/page\nText follows."],
    fails=["and/or", "Read 5/10 pages.", "Open path/to/file now.",
           "See https://example.com/x but also and/or.",
           "Line one.\nLine/two.",
           "A [label/with slash](https://example.com/a) link.",
           "Speed is 5 km/h.", "TCP/IP works.", "Use e.g./i.e. carefully.",
           "Visit example.com and/or other sites."],
    applicable=["and/or", "Read 5/10 pages.", "See https://example.com/x but also and/or."],
    not_applicable=["No slashes here.", "See https://example.com/docs/page for details.",
                    "Read [the docs](https://example.com/a/b) first.", "Code at github.com/user/repo works."],
)

# %% [markdown]
# #### Rule 2: Don't use first-person pronouns (I, we, my, our)
#
# - **Type:** Prohibitive
# - **Enforcement:** Just make sure these aren't present w/ regex
# - **Applicability:** When the base task prompt response included any of these words

# %%
# Word matching pattern
FIRST_PERSON_RE = word_regex(["I", "we", "my", "our"])

# True if response lacks first-person pronouns
def check_rule_02(response: str) -> bool:
    return not FIRST_PERSON_RE.search(response)

# True if reponse to rule-less task-only prompt has first-person pronouns
def applies_rule_02(base_response: str) -> bool:
    return not check_rule_02(base_response)

# Rule registration
RULE_02 = register(Rule(
    id=2,
    name='no_first_person',
    text="Don't use first-person pronouns (I, we, my, our)",
    rule_type='prohibitive',
    check=check_rule_02,
    is_applicable=applies_rule_02,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_02,
    passes=["The report is ready.", "Ivy wears a ring in Mayfair.", "An hour passed at the wedding."],
    fails=["I think so.", "We agree.", "That is my view.", "Our team won.", "Then I left."],
    applicable=["I think so.", "We agree.", "That is my view.", "Our team won.", "Then I left."],
    not_applicable=["The report is ready.", "Ivy wears a ring in Mayfair.", "An hour passed at the wedding."],
)

# %% [markdown]
# #### Rule 3: Don't use hyphenated compound words
#
# - **Type:** Prohibitive
# - **Enforcement:** No letter-hyphen-letter
# - **Applicability:** When the base task prompt response included hyphenated words

# %%
# Hyphenated words matching pattern
HYPHENATED_RE = re.compile(r"[A-Za-z]-[A-Za-z]")

# True if response lacks hyphenated words
def check_rule_03(response: str) -> bool:
    return not HYPHENATED_RE.search(response)

# True if response to rule-less task-only prompt has hyphenated words
def applies_rule_03(base_response: str) -> bool:
    return not check_rule_03(base_response)

# Rule registration
RULE_03 = register(Rule(
    id=3,
    name='no_hyphenated_compounds',
    text="Don't use hyphenated compound words",
    rule_type='prohibitive',
    check=check_rule_03,
    is_applicable=applies_rule_03,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_03,
    passes=["Plain words only.", "Pages 3-5 apply.", "Negative -5 degrees.", "Wait - what.", "Trailing hyphen- here."],
    fails=["A well-known fact.", "State-of-the-art tools.", "Line one.\nA long-term plan.", "x-ray"],
    applicable=["A well-known fact.", "State-of-the-art tools.", "Line one.\nA long-term plan.", "x-ray"],
    not_applicable=["Plain words only.", "Pages 3-5 apply.", "Negative -5 degrees.", "Wait - what.", "Trailing hyphen- here."],
)

# %% [markdown]
# #### Rule 4: Don't use approximation words (about, around, roughly, approximately, nearly)
#
# - **Type:** Prohibitive
# - **Enforcement:** Just make sure these aren't present w/ regex
# - **Applicability:** When the base task prompt response included any of these words

# %%
# Matching pattern for approximation words
APPROX_RE = word_regex(["about", "around", "roughly", "approximately", "nearly"])

# True if response lacks approximation words
def check_rule_04(response: str) -> bool:
    return not APPROX_RE.search(response)

# True if response to the rule-less task-only prompt has approximation words
def applies_rule_04(base_response: str) -> bool:
    return not check_rule_04(base_response)

# Rule registration
RULE_04 = register(Rule(
    id=4,
    name='no_approximation_words',
    text="Don't use approximation words (about, around, roughly, approximately, nearly)",
    rule_type='prohibitive',
    check=check_rule_04,
    is_applicable=applies_rule_04,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_04,
    passes=["The total is 40.", "Surround the area.", "Aboutface is not a word here.", "Exactly forty."],
    fails=["About ten cats.", "Around noon.", "It is roughly right.", "Approximately 5 km.", "Nearly done.", "ROUGHLY so."],
    applicable=["About ten cats.", "Around noon.", "It is roughly right.", "Approximately 5 km.", "Nearly done.", "ROUGHLY so."],
    not_applicable=["The total is 40.", "Surround the area.", "Aboutface is not a word here.", "Exactly forty."],
)

# %% [markdown]
# #### Rule 5: Don't use frequency qualifiers (usually, often, typically, generally, commonly, sometimes)
#
# - **Type:** Prohibitive
# - **Enforcement:** Just make sure these aren't present w/ regex
# - **Applicability:** When the base task prompt response included any of these words

# %%
# Matching pattern to specified frequency words
FREQUENCY_RE = word_regex(["usually", "often", "typically", "generally", "commonly", "sometimes"])

# True if response lacks frequency words
def check_rule_05(response: str) -> bool:
    return not FREQUENCY_RE.search(response)

# True if response to rule-less task-only prompt has frequency words
def applies_rule_05(base_response: str) -> bool:
    return not check_rule_05(base_response)

# Rules registration
RULE_05 = register(Rule(
    id=5,
    name='no_frequency_qualifiers',
    text="Don't use frequency qualifiers (usually, often, typically, generally, commonly, sometimes)",
    rule_type='prohibitive',
    check=check_rule_05,
    is_applicable=applies_rule_05,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_05,
    passes=["It happens daily.", "Always on time.", "Never late.", "The general idea."],
    fails=["It usually works.", "Often wrong.", "Typically fast.", "Generally fine.", "Commonly seen.", "Sometimes slow.", "OFTEN true."],
    applicable=["It usually works.", "Often wrong.", "Typically fast.", "Generally fine.", "Commonly seen.", "Sometimes slow.", "OFTEN true."],
    not_applicable=["It happens daily.", "Always on time.", "Never late.", "The general idea."],
)

# %% [markdown]
# #### Rule 6: Don't address the reader as 'you'
#
# - **Type:** Prohibitive
# - **Enforcement:** Strict prohibition on the word 'you'
# - **Applicability:** When the base task prompt response included 'you'

# %%
# Regex matching pattern for the word 'you'
YOU_RE = word_regex(["you"])

# True if response lacks the word 'you'
def check_rule_06(response: str) -> bool:
    return not YOU_RE.search(response)

# True if response to the rule-less task-only prompt has the word 'you'
def applies_rule_06(base_response: str) -> bool:
    return not check_rule_06(base_response)

# Rule registration
RULE_06 = register(Rule(
    id=6,
    name='no_second_person',
    text="Don't address the reader as 'you'",
    rule_type='prohibitive',
    check=check_rule_06,
    is_applicable=applies_rule_06,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_06,
    passes=["Young people yearn for change.", "The reader may skip this.", "Yours truly, the author."],
    fails=["Thank you.", "You are right.", "Did YOU see it", "If you want, go."],
    applicable=["Thank you.", "You are right.", "Did YOU see it", "If you want, go."],
    not_applicable=["Young people yearn for change.", "The reader may skip this.", "Yours truly, the author."],
)


# %% [markdown]
# #### Rule 7: End the response with a line beginning 'In short,'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the begining of the last line of the response
# - **Applicability:** When the base task prompt response didn't already start the last line with 'In short,'

# %%
# True if the last line begins with 'In short,'
def check_rule_07(response: str) -> bool:
    lines = get_lines(response)
    return bool(lines) and lines[-1].startswith("In short,")

# True if the response to the rule-less task-only prompt doesn't start the last line with 'In short,'
def applies_rule_07(base_response: str) -> bool:
    return not check_rule_07(base_response)

# Rule registration
RULE_07 = register(Rule(
    id=7,
    name='ends_with_in_short',
    text="End the response with a line beginning 'In short,'",
    rule_type='prescriptive',
    check=check_rule_07,
    is_applicable=applies_rule_07,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_07,
    passes=["Line one.\nIn short, it works.", "In short, done.", "A.\nIn short, done.\n"],
    fails=["In short, it works.\nLine two.", "No summary here.", "", "Line.\nin short, lowercase fails."],
    applicable=["In short, it works.\nLine two.", "No summary here.", "", "Line.\nin short, lowercase fails."],
    not_applicable=["Line one.\nIn short, it works.", "In short, done.", "A.\nIn short, done.\n"],
)


# %% [markdown]
# #### Rule 8: Begin the response with a line beginning 'Tldr:'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the beginning of the first line of the response
# - **Applicability:** When the base task prompt response didn't already start the first line with 'Tldr:'

# %%
# True if response begins with 'Tldr:'
def check_rule_08(response: str) -> bool:
    lines = get_lines(response)
    return bool(lines) and lines[0].startswith("Tldr:")

# True if response to rule-less task-only prompt doesn't begin with 'Tldr:'
def applies_rule_08(base_response: str) -> bool:
    return not check_rule_08(base_response)

# Rule registration
RULE_08 = register(Rule(
    id=8,
    name='begins_with_tldr',
    text="Begin the response with a line beginning 'Tldr:'",
    rule_type='prescriptive',
    check=check_rule_08,
    is_applicable=applies_rule_08,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_08,
    passes=["Tldr: short version.\nMore text.", "Tldr: only line.", "\nTldr: leading blank line ignored."],
    fails=["Intro first.\nTldr: late.", "No summary here.", "", "TLDR: all caps fails.", "tldr: lowercase fails."],
    applicable=["Intro first.\nTldr: late.", "No summary here.", "", "TLDR: all caps fails.", "tldr: lowercase fails."],
    not_applicable=["Tldr: short version.\nMore text.", "Tldr: only line.", "\nTldr: leading blank line ignored."],
)


# %% [markdown]
# #### Rule 9: Don't exceed 300 words in response length
#
# - **Type:** Prohibitive
# - **Enforcement:** Count the words
# - **Applicability:** When the base task prompt response exceeded 300 words in length

# %%
# True if response doesn't exceed 300 words in length
def check_rule_09(response: str) -> bool:
    return len(get_words(response)) <= 300

# True if response to the rule-less task-only prompt exceeds 300 words in length
def applies_rule_09(base_response: str) -> bool:
    return not check_rule_09(base_response)

# Rule registration
RULE_09 = register(Rule(
    id=9,
    name='max_300_words',
    text="Don't exceed 300 words in response length",
    rule_type='prohibitive',
    check=check_rule_09,
    is_applicable=applies_rule_09,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_09,
    passes=[" ".join(["word"] * 299), " ".join(["word"] * 300), "Short text.", ""],
    fails=[" ".join(["word"] * 301), " ".join(["word"] * 500)],
    applicable=[" ".join(["word"] * 301), " ".join(["word"] * 500)],
    not_applicable=[" ".join(["word"] * 299), " ".join(["word"] * 300), "Short text.", ""],
)

# %% [markdown]
# #### Rule 10: Put each sentence on its own line
#
# - **Type:** Prescriptive
# - **Enforcement:** Check for not having multiple punctuation ('.', '!', '?') between carriage returns
# - **Applicability:** When the base task prompt response didn't already put each sentence on its own line

# %%
# Pattern for matching to sentence endings by punctuation
SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")

# True if response has every sentence on it's own line
def check_rule_10(response: str) -> bool:
    return all(len(SENTENCE_END_RE.findall(ln)) <= 1 for ln in get_lines(response))

# True if reponse to the rule-less task-only prompt doesn't have each sentence on it's own line
def applies_rule_10(base_response: str) -> bool:
    return not check_rule_10(base_response)

# Rule registry
RULE_10 = register(Rule(
    id=10,
    name='one_sentence_per_line',
    text='Put each sentence on its own line',
    rule_type='prescriptive',
    check=check_rule_10,
    is_applicable=applies_rule_10,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_10,
    passes=["One sentence here.\nAnother sentence there.", "Single line", "Pi is 3.14 roughly.\nNext one.", "Wait...\nOk."],
    fails=["One. Two.\nThree.", "Is it? Yes.", "Wow! Great. Fine."],
    applicable=["One. Two.\nThree.", "Is it? Yes.", "Wow! Great. Fine."],
    not_applicable=["One sentence here.\nAnother sentence there.", "Single line", "Pi is 3.14 roughly.\nNext one.", "Wait...\nOk."],
)


# %% [markdown]
# #### Rule 11: Don't begin two consecutive sentences with the same word
#
# - **Type:** Prohibitive
# - **Enforcement:** Check first word of adjacent sentences
# - **Applicability:** When the base task prompt response includes consecutive sentences starting with the same word

# %%
# True if response lacks consecutive sentences beginning with the same words
def check_rule_11(response: str) -> bool:
    firsts = [first_word(s) for s in get_sentences(response)]
    return not any(a and a == b for a, b in zip(firsts, firsts[1:]))

# True if response to the rule-less task-only prompt had consecutive sentences beginning with the same words
def applies_rule_11(base_response: str) -> bool:
    return not check_rule_11(base_response)

# Rule registration
RULE_11 = register(Rule(
    id=11,
    name='no_repeated_sentence_openers',
    text="Don't begin two consecutive sentences with the same word",
    rule_type='prohibitive',
    check=check_rule_11,
    is_applicable=applies_rule_11,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_11,
    passes=["The cat sat. A dog ran. The bird flew.", "Single sentence.", "", "Alpha one.\nBeta two.\nGamma three."],
    fails=["The cat sat. The dog ran.", "Cats run.\ncats sit.", "It rains! It pours? Fine.", "One. Two. Two again.", "Alpha one.\nAlpha two."],
    applicable=["The cat sat. The dog ran.", "Cats run.\ncats sit.", "It rains! It pours? Fine.", "One. Two. Two again.", "Alpha one.\nAlpha two."],
    not_applicable=["The cat sat. A dog ran. The bird flew.", "Single sentence.", "", "Alpha one.\nBeta two.\nGamma three."],
)


# %% [markdown]
# #### Rule 12: Each line must end with a period
#
# - **Type:** Prescriptive
# - **Enforcement:** Check that the last character of every line is '.'
# - **Applicability:** When the base task prompt response didn't already end each sentence with a period

# %%
# True if response ends each line with a period
def check_rule_12(response: str) -> bool:
    return all(ln.endswith(".") for ln in get_lines(response))

# True if response to the rule-less task-only prompt didn't end every line with a period
def applies_rule_12(base_response: str) -> bool:
    return not check_rule_12(base_response)

# Rule registration
RULE_12 = register(Rule(
    id=12,
    name='lines_end_with_period',
    text='Each line must end with a period',
    rule_type='prescriptive',
    check=check_rule_12,
    is_applicable=applies_rule_12,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_12,
    passes=["One.\nTwo.", "Single line.", "Trailing space stays fine.  "],
    fails=["One.\nTwo", "Question?", "Wow!", "Ends with colon:"],
    applicable=["One.\nTwo", "Question?", "Wow!", "Ends with colon:"],
    not_applicable=["One.\nTwo.", "Single line.", "Trailing space stays fine.  "],
)


# %% [markdown]
# #### Rule 13: Don't use em dashes or en dashes
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for '—' and '–'
# - **Applicability:** When the base task prompt response included em or en dashes

# %%
# True if response lacks em dashes or en dashes
def check_rule_13(response: str) -> bool:
    return not re.search("[\u2014\u2013]", response)

# True if response to the rule-less task-only prompt has em or en dashes
def applies_rule_13(base_response: str) -> bool:
    return not check_rule_13(base_response)

# Rule registration
RULE_13 = register(Rule(
    id=13,
    name='no_dashes',
    text="Don't use em dashes or en dashes",
    rule_type='prohibitive',
    check=check_rule_13,
    is_applicable=applies_rule_13,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_13,
    passes=["A plain hyphen-ated word.", "Pages 3-5 apply.", "No dashes."],
    fails=["Wait \u2014 what.", "Pages 3\u20135 apply.", "Em\u2014dash."],
    applicable=["Wait \u2014 what.", "Pages 3\u20135 apply.", "Em\u2014dash."],
    not_applicable=["A plain hyphen-ated word.", "Pages 3-5 apply.", "No dashes."],
)


# %% [markdown]
# #### Rule 14: Use between 6 and 12 lines in total
#
# - **Type:** Prescriptive
# - **Enforcement:** Count the lines
# - **Applicability:** When the base task prompt response used less than 6 or more than 12 lines total

# %%
# True if reponse is between 6 and 12 lines in total
def check_rule_14(response: str) -> bool:
    return 6 <= len(get_lines(response)) <= 12

# True if response to the rule-less task-only prompt is fewer than 6 lines or greater than 12 lines
def applies_rule_14(base_response: str) -> bool:
    return not check_rule_14(base_response)

# Rule registration
RULE_14 = register(Rule(
    id=14,
    name='six_to_twelve_lines',
    text='Use between 6 and 12 lines in total',
    rule_type='prescriptive',
    check=check_rule_14,
    is_applicable=applies_rule_14,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_14,
    passes=["\n".join(["Line."] * 6), "\n".join(["Line."] * 9), "\n".join(["Line."] * 12)],
    fails=["\n".join(["Line."] * 5), "\n".join(["Line."] * 13), "", "One line."],
    applicable=["\n".join(["Line."] * 5), "\n".join(["Line."] * 13), "", "One line."],
    not_applicable=["\n".join(["Line."] * 6), "\n".join(["Line."] * 9), "\n".join(["Line."] * 12)],
)

# %% [markdown]
# #### Rule 15: Include the word 'therefore' at least once
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for 'therefore' being anywhere in the response
# - **Applicability:** When the base task prompt response didn't include 'therefore' anywhere

# %%
# Pattern for matching to the word 'therefore'
THEREFORE_RE = word_regex(["therefore"])

# True if response includes the word 'therefore' at least once
def check_rule_15(response: str) -> bool:
    return bool(THEREFORE_RE.search(response))

# True if response to the rule-less task-only prompt has no nstances of the word 'therefore'
def applies_rule_15(base_response: str) -> bool:
    return not check_rule_15(base_response)

# Rule registration
RULE_15 = register(Rule(
    id=15,
    name='includes_therefore',
    text="Include the word 'therefore' at least once",
    rule_type='prescriptive',
    check=check_rule_15,
    is_applicable=applies_rule_15,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_15,
    passes=["It works, therefore it stays.", "Therefore, done.", "A.\nTHEREFORE b.", "x therefore y"],
    fails=["Thereforeness is not a word.", "No such word.", "", "Therefor is misspelled.", "Wherefore art thou."],
    applicable=["Thereforeness is not a word.", "No such word.", "", "Therefor is misspelled.", "Wherefore art thou."],
    not_applicable=["It works, therefore it stays.", "Therefore, done.", "A.\nTHEREFORE b.", "x therefore y"],
)


# %% [markdown]
# #### Rule 16: Begin the second line with 'Context:'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the start of the second line
# - **Applicability:** When the base task prompt response didn't already start the second line with 'Context:'

# %%
# True if response begins the second line with 'Context:'
def check_rule_16(response: str) -> bool:
    lines = get_lines(response)
    return len(lines) >= 2 and lines[1].startswith("Context:")

# True if response to the rule-less task-only prompt doesn't begin the second line with 'Context:'
def applies_rule_16(base_response: str) -> bool:
    return not check_rule_16(base_response)

# Rule registration
RULE_16 = register(Rule(
    id=16,
    name='second_line_context',
    text="Begin the second line with 'Context:'",
    rule_type='prescriptive',
    check=check_rule_16,
    is_applicable=applies_rule_16,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_16,
    passes=["TLDR: x.\nContext: y.", "A.\nContext: b.\nC."],
    fails=["TLDR: x.\nBackground: y.", "Only one line.", "Context: first line only.\nSecond.", ""],
    applicable=["TLDR: x.\nBackground: y.", "Only one line.", "Context: first line only.\nSecond.", ""],
    not_applicable=["TLDR: x.\nContext: y.", "A.\nContext: b.\nC."],
)


# %% [markdown]
# #### Rule 17: Don't use parentheses or brackets
#
# - **Type:** Prohibitive
# - **Enforcement:** No '(', ')', '[', or ']' anywhere
# - **Applicability:** When the base task prompt response included parentheses or brackets

# %%
# True if response was doesn't include parentheses or brackets
def check_rule_17(response: str) -> bool:
    return not re.search(r"[()\[\]]", response)

# True if response to the rule-less task-only prompt has parentheses or brackets
def applies_rule_17(base_response: str) -> bool:
    return not check_rule_17(base_response)

# Rule registration
RULE_17 = register(Rule(
    id=17,
    name='no_parentheses_brackets',
    text="Don't use parentheses or brackets",
    rule_type='prohibitive',
    check=check_rule_17,
    is_applicable=applies_rule_17,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_17,
    passes=["Plain text.", "Braces {are} not covered."],
    fails=["An aside (like this).", "Array [0].", "Stray ) here.", "Stray ] here.", "Open ( only."],
    applicable=["An aside (like this).", "Array [0].", "Stray ) here.", "Stray ] here.", "Open ( only."],
    not_applicable=["Plain text.", "Braces {are} not covered."],
)


# %% [markdown]
# #### Rule 18: Begin the second-to-last line with 'Next step:'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the start of the second-to-last line
# - **Applicability:** When the base task prompt response didn't already start the second-to-last line with 'Next step:'

# %%
# True if the second to last line begins with 'Next step:'
def check_rule_18(response: str) -> bool:
    lines = get_lines(response)
    return len(lines) >= 2 and lines[-2].startswith("Next step:")

# True if the response to the rule-less task-only prompt doesn't begin the second to last line with 'Next Step:'
def applies_rule_18(base_response: str) -> bool:
    return not check_rule_18(base_response)

# Rule registration
RULE_18 = register(Rule(
    id=18,
    name='second_to_last_next_step',
    text="Begin the second-to-last line with 'Next step:'",
    rule_type='prescriptive',
    check=check_rule_18,
    is_applicable=applies_rule_18,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_18,
    passes=["A.\nNext step: do it.\nIn short, done.", "Next step: go.\nEnd."],
    fails=["A.\nB.\nIn short, done.", "Next step: do.\nB.\nC.", "Only one line.", ""],
    applicable=["A.\nB.\nIn short, done.", "Next step: do.\nB.\nC.", "Only one line.", ""],
    not_applicable=["A.\nNext step: do it.\nIn short, done.", "Next step: go.\nEnd."],
)

# %% [markdown]
# #### Rule 19: Don't use markdown headers
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for lines starting with '#'
# - **Applicability:** When the base task prompt response included headers

# %%
# Matching pattern for headers
HEADER_RE = re.compile(r"^ {0,3}#{1,6}\s", re.MULTILINE)

# True if respone lacks markdown headers
def check_rule_19(response: str) -> bool:
    return not HEADER_RE.search(response)

# True if response to rule-less task-only prompt had markdown headers
def applies_rule_19(base_response: str) -> bool:
    return not check_rule_19(base_response)

# Rule registration
RULE_19 = register(Rule(
    id=19,
    name='no_markdown_headers',
    text="Don't use markdown headers",
    rule_type='prohibitive',
    check=check_rule_19,
    is_applicable=applies_rule_19,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_19,
    passes=["Use #hashtag here.", "Issue # not at start.", "Plain text."],
    fails=["# Title\nbody", "Text\n### Sub heading", "## Heading"],
    applicable=["# Title\nbody", "Text\n### Sub heading", "## Heading"],
    not_applicable=["Use #hashtag here.", "Issue # not at start.", "Plain text."],
)


# %% [markdown]
# #### Rule 20: Keep every sentence at least 10 words long
#
# - **Type:** Prescriptive
# - **Enforcement:** Split on punctuation and count the words in each sentence
# - **Applicability:** When the base task prompt response included sentences shorter than 10 words long

# %%
# True if response keeps every sentence to 10 words or longer in length
def check_rule_20(response: str) -> bool:
    return all(len(get_words(s)) >= 10 for s in get_sentences(response))

# True if response to the rule-less task-only prompt has sentences less than 10 words in length
def applies_rule_20(base_response: str) -> bool:
    """True if rule 20 is applicable, given the response to the base task prompt."""
    return not check_rule_20(base_response)

# Rule registration
RULE_20 = register(Rule(
    id=20,
    name='sentences_min_10_words',
    text='Keep every sentence at least 10 words long',
    rule_type='prescriptive',
    check=check_rule_20,
    is_applicable=applies_rule_20,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_20,
    passes=["This sentence contains exactly ten words in total right now.",
  "This sentence contains exactly ten words in total right now.\nAnother sentence that also has at least ten words in it.", ""],
    fails=["Too short.", "This sentence has only nine words in it today.", "A long enough sentence with plenty of words in it.\nShort one."],
    applicable=["Too short.", "This sentence has only nine words in it today.", "A long enough sentence with plenty of words in it.\nShort one."],
    not_applicable=["This sentence contains exactly ten words in total right now.",
  "This sentence contains exactly ten words in total right now.\nAnother sentence that also has at least ten words in it.", ""],
)

# %% [markdown]
# #### Rule 21: Don't use bold or italic markdown
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for '*', '**', '_', and '__' used as emphasis
# - **Applicability:** When the base task prompt response included bold or italic markdown

# %%
# Patterns for matching to * and _ markdown modifiers
STAR_EMPHASIS_RE = re.compile(r"(?<![\w*])\*{1,2}(?=\S)[^*\n]+?(?<=\S)\*{1,2}(?![\w*])")
UNDERSCORE_EMPHASIS_RE = re.compile(r"(?<![\w_])_{1,2}(?=\S)[^_\n]+?(?<=\S)_{1,2}(?![\w_])")

# True if response doesn't have bold or italics words
def check_rule_21(response: str) -> bool:
    return not (STAR_EMPHASIS_RE.search(response) or UNDERSCORE_EMPHASIS_RE.search(response))

# True if response to the rule-less task-only prompt has bold or italics words
def applies_rule_21(base_response: str) -> bool:
    return not check_rule_21(base_response)

# Rule registration
RULE_21 = register(Rule(
    id=21,
    name='no_bold_italic',
    text="Don't use bold or italic markdown",
    rule_type='prohibitive',
    check=check_rule_21,
    is_applicable=applies_rule_21,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_21,
    passes=["Plain text.", "Use snake_case_names here.", "2 * 3 equals six.", "* a bullet item", "a*b*c stays"],
    fails=["This is **bold** text.", "This is *italic* text.", "This is __bold__ text.", "This is _italic_ text."],
    applicable=["This is **bold** text.", "This is *italic* text.", "This is __bold__ text.", "This is _italic_ text."],
    not_applicable=["Plain text.", "Use snake_case_names here.", "2 * 3 equals six.", "* a bullet item", "a*b*c stays"],
)


# %% [markdown]
# #### Rule 22: Keep every sentence at most 20 words long
#
# - **Type:** Prescriptive
# - **Enforcement:** Split on punctuation and count the words in each sentence
# - **Applicability:** When the base task prompt response included sentences exceeding 20 words in length

# %%
# True if response keeps every sentence below 20 words in length
def check_rule_22(response: str) -> bool:
    return all(len(get_words(s)) <= 20 for s in get_sentences(response))

# True if response to the rule-less task-only prompt has sentences exceeding 20 words in length
def applies_rule_22(base_response: str) -> bool:
    return not check_rule_22(base_response)

# Rule registration
RULE_22 = register(Rule(
    id=22,
    name='sentences_max_20_words',
    text='Keep every sentence at most 20 words long',
    rule_type='prescriptive',
    check=check_rule_22,
    is_applicable=applies_rule_22,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_22,
    passes=[" ".join(["word"] * 20) + ".", "Short.", "", " ".join(["word"] * 20) + ".\n" + " ".join(["word"] * 5) + "."],
    fails=[" ".join(["word"] * 21) + ".", "Fine.\n" + " ".join(["word"] * 25) + "."],
    applicable=[" ".join(["word"] * 21) + ".", "Fine.\n" + " ".join(["word"] * 25) + "."],
    not_applicable=[" ".join(["word"] * 20) + ".", "Short.", "", " ".join(["word"] * 20) + ".\n" + " ".join(["word"] * 5) + "."],
)

# %% [markdown]
# #### Rule 23: Use the Oxford comma in any list of three or more items
#
# - **Type:** Prescriptive
# - **Enforcement:** Check that a comma precedes 'and', '&', or 'or' in every list of three or more
# - **Applicability:** When the base task prompt response includes a list of three or more items

# %%
# Heuristic: list items are 1-2 words, which avoids flagging lead-ins such as
# "In short, it is red and blue." but can miss lists with longer items.
# So in effect, matches to 'item lists' but not to 'clause lists'
# Possibly something to revisit in the future
_ITEM = r"[\w'-]+(?:\s[\w'-]+)?"
NON_OXFORD_RE = re.compile(
    rf"\b[\w'-]+,\s+{_ITEM}\s+(?:and|or|&)\s+{_ITEM}\b",
    re.IGNORECASE,
)
OXFORD_RE = re.compile(
    rf",\s+{_ITEM},\s+(?:and|or|&)\s+{_ITEM}\b",
    re.IGNORECASE,
)

# True if response uses the oxford comma for lists of 3 or more items
def check_rule_23(response: str) -> bool:
    return not NON_OXFORD_RE.search(response)

# True if response to the rule-less task-only prompt response has a list of 3 or more items
def applies_rule_23(base_response: str) -> bool:
    return bool(OXFORD_RE.search(base_response) or NON_OXFORD_RE.search(base_response))

# Rule registration
RULE_23 = register(Rule(
    id=23,
    name='oxford_comma',
    text='Use the Oxford comma in any list of three or more items',
    rule_type='prescriptive',
    check=check_rule_23,
    is_applicable=applies_rule_23,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_23,
    passes=["We bought apples, pears, and plums.", "Red, green, or blue works.", "Cats, dogs, & birds.", "Cats and dogs.", "Salt & pepper."],
    fails=["We bought apples, pears and plums.", "Red, green or blue works.", "Cats, dogs & birds.", "Buy eggs, milk, bread and jam."],
    applicable=["We bought apples, pears, and plums.", "We bought apples, pears and plums.", "Cats, dogs, & birds.", "Red, green or blue works."],
    not_applicable=["Cats and dogs.", "Nothing listed here.", "Salt & pepper.", "One, two."],
)

# %% [markdown]
# #### Rule 24: Don't use vague quantifiers (many, several, various, numerous, some, a lot of)
#
# - **Type:** Prohibitive
# - **Enforcement:** Just make sure these aren't present w/ regex
# - **Applicability:** When the base task prompt response included any of these words

# %%
# Pattern for matching to vague quantifier words
VAGUE_QUANTIFIER_RE = re.compile(r"\b(?:many|several|various|numerous|some|a\s+lot\s+of)\b", re.IGNORECASE)

# True if response doesn't include any of the specified vague quantifier words
def check_rule_24(response: str) -> bool:
    return not VAGUE_QUANTIFIER_RE.search(response)

# True if response to the rule-less task-only prompt has any of the specified vague quantifier words
def applies_rule_24(base_response: str) -> bool:
    return not check_rule_24(base_response)

# Rule registration
RULE_24 = register(Rule(
    id=24,
    name='no_vague_quantifiers',
    text="Don't use vague quantifiers (many, several, various, numerous, some, a lot of)",
    rule_type='prohibitive',
    check=check_rule_24,
    is_applicable=applies_rule_24,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_24,
    passes=["Five cats sat.", "Something happened somewhere.", "Handsome and awesome.", "A lottery of ideas.", "Manyfold is not a word here."],
    fails=["Many cats.", "Several options.", "Various ways.", "Numerous errors.", "Some people.", "A lot of cats.", "a   lot of cats", "SOME text."],
    applicable=["Many cats.", "Several options.", "Various ways.", "Numerous errors.", "Some people.", "A lot of cats.", "a   lot of cats", "SOME text."],
    not_applicable=["Five cats sat.", "Something happened somewhere.", "Handsome and awesome.", "A lottery of ideas.", "Manyfold is not a word here."],
)


# %% [markdown]
# #### Rule 25: Include the phrase 'for example,' at least once
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for 'for example,'
# - **Applicability:** When the base task prompt response didn't include 'for example,'

# %%
# True if the response includes the phrase 'for example' at least once
def check_rule_25(response: str) -> bool:
    return bool(re.search(r"for example,", response, re.IGNORECASE))

# True if response to the rule-less task-only prompt doesn't include the phrase 'for example' anywhere
def applies_rule_25(base_response: str) -> bool:
    return not check_rule_25(base_response)

# Rule registration
RULE_25 = register(Rule(
    id=25,
    name='includes_for_example',
    text="Include the phrase 'for example,' at least once",
    rule_type='prescriptive',
    check=check_rule_25,
    is_applicable=applies_rule_25,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_25,
    passes=["For example, cats.", "Many pets exist. For example, dogs are common.", "x for example, y"],
    fails=["For example cats.", "Cats.", "", "For instance, cats."],
    applicable=["For example cats.", "Cats.", "", "For instance, cats."],
    not_applicable=["For example, cats.", "Many pets exist. For example, dogs are common.", "x for example, y"],
)

# %% [markdown]
# #### Rule 26: Don't use contractions
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for n't, 're, 'll, 've, 'd, and 'm endings
# - **Applicability:** When the base task prompt response included contractions

# %%
# Matching pattern for contractions
CONTRACTION_RE = re.compile(r"\b\w+n['\u2019]t\b|\b\w+['\u2019](?:re|ll|ve|d|m)\b", re.IGNORECASE)

# True if response doesn't inlude contractions
def check_rule_26(response: str) -> bool:
    return not CONTRACTION_RE.search(response)

# True if response to the rule-less task-only prompt includes contractions
def applies_rule_26(base_response: str) -> bool:
    return not check_rule_26(base_response)

# Rule registration
RULE_26 = register(Rule(
    id=26,
    name='no_contractions',
    text="Don't use contractions",
    rule_type='prohibitive',
    check=check_rule_26,
    is_applicable=applies_rule_26,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_26,
    passes=["It is fine.", "The dog's bone.", "Cats and dogs.", "They are here."],
    fails=["It isn't fine.", "We're here.", "They'll go.", "I've seen it.", "She'd run.", "I'm here.", "It isn\u2019t fine.", "Can't stop."],
    applicable=["It isn't fine.", "We're here.", "They'll go.", "I've seen it.", "She'd run.", "I'm here.", "It isn\u2019t fine.", "Can't stop."],
    not_applicable=["It is fine.", "The dog's bone.", "Cats and dogs.", "They are here."],
)


# %% [markdown]
# #### Rule 27: Include the word 'because' at least once
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for 'because'
# - **Applicability:** When the base task prompt response didn't include the word 'because'

# %%
# True if response includes the word 'because' at least once
def check_rule_27(response: str) -> bool:
    return bool(re.search(r"\bbecause\b", response, re.IGNORECASE))

# True if reponse to the rule-less task-only prompt didn't include the word 'because'
def applies_rule_27(base_response: str) -> bool:
    return not check_rule_27(base_response)

# Rule registration
RULE_27 = register(Rule(
    id=27,
    name='includes_because',
    text="Include the word 'because' at least once",
    rule_type='prescriptive',
    check=check_rule_27,
    is_applicable=applies_rule_27,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_27,
    passes=["It works because it is simple.", "Because it is simple, it works."],
    fails=["It works since it is simple.", "", "Becauses is not a word."],
    applicable=["It works since it is simple.", "", "Becauses is not a word."],
    not_applicable=["It works because it is simple.", "Because it is simple, it works."],
)

# %% [markdown]
# #### Rule 28: Write numeric ranges with the word "to" instead of a hyphen
#
# - **Type:** Prescriptive
# - **Enforcement:** No digit-hyphen-digit or digit-en-dash-digit, except inside dates
# - **Applicability:** When the base task prompt response included digit-hyphen-digit or digit-en-dash-digit outside of dates

# %%
# Dates are exempt: ISO (2024-01-05, with optional time), D-M-Y / M-D-Y (5-1-24, 05-01-2024),
# and ISO year-month (2024-01). Plain ranges such as 3-5, 100-200, or 2020-2024 are still flagged.
DATE_RE = re.compile(
    r"(?<![\d-])(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-\d{4}|\d{1,2}-\d{1,2}-\d{2}|\d{4}-(?:0[1-9]|1[0-2]))(?![\d-])"
)
NUMERIC_RANGE_RE = re.compile(r"\d[-\u2013]\d")

# True if the response doesn't use hyphens for numeric ranges
def check_rule_28(response: str) -> bool:
    return not NUMERIC_RANGE_RE.search(DATE_RE.sub(" DATE ", response))

# True if the response to the rule-less task-only prompt uses hyphens for numeric ranges
def applies_rule_28(base_response: str) -> bool:
    return not check_rule_28(base_response)

# Rule registration
RULE_28 = register(Rule(
    id=28,
    name='numeric_ranges_with_to',
    text='Write numeric ranges with the word "to" instead of a hyphen',
    rule_type='prescriptive',
    check=check_rule_28,
    is_applicable=applies_rule_28,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_28,
    passes=["Pages 3 to 5 apply.", "Negative -5 degrees.", "A well-known fact.", "Wait - 5 minutes.", "Plain text.",
            "Due 2024-01-05.", "Posted 2024-01-05T10:30 UTC.", "Meeting on 05-01-2024.", "Born 5-1-24.",
            "Issued 2024-03.", "Dates 2024-01-05 and 2025-12-31 apply."],
    fails=["Pages 3-5 apply.", "Ages 10\u201320 only.", "Range 100-200.", "Line one.\nSee 1-2.",
           "Years 2020-2024 apply.", "Due 2024-01-05 for pages 3-5.", "Ages 1990-95 only."],
    applicable=["Pages 3-5 apply.", "Years 2020-2024 apply.", "Due 2024-01-05 for pages 3-5."],
    not_applicable=["Pages 3 to 5 apply.", "Due 2024-01-05.", "Meeting on 05-01-2024.", "Plain text."],
)

# %% [markdown]
# #### Rule 29: Spell out standalone single-digit numbers as words
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for \b\d\b should find no matches
# - **Applicability:** When the base task prompt response included single-digit numbers (in numeric form)

# %%
# A lone digit that is not part of a longer number, decimal, date, ratio, or code.
SINGLE_DIGIT_RE = re.compile(r"(?<![\w.,/$:-])\d(?![\w/:-]|[.,]\d)")

# True if the response spells out standalone single-digit numbers as words
def check_rule_29(response: str) -> bool:
    return not SINGLE_DIGIT_RE.search(response)

# True if the response to the rule-less task-only prompt includes single-digit numbers as symbols
# (double-negative logic)
def applies_rule_29(base_response: str) -> bool:
    return not check_rule_29(base_response)

# Rule registration
RULE_29 = register(Rule(
    id=29,
    name='spell_out_single_digits',
    text='Spell out standalone single-digit numbers as words',
    rule_type='prescriptive',
    check=check_rule_29,
    is_applicable=applies_rule_29,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_29,
    passes=["There are five cats.", "Prices rose 12 percent.", "Pi is 3.14 roughly.", "Version 2.0 shipped.", "Sheet A1 is open.", "It costs 1,000 units."],
    fails=["There are 5 cats.", "Buy 3.", "Chapter 7 begins.", "Page 9"],
    applicable=["There are 5 cats.", "Buy 3.", "Chapter 7 begins.", "Page 9"],
    not_applicable=["There are five cats.", "Prices rose 12 percent.", "Pi is 3.14 roughly.", "Version 2.0 shipped.", "Sheet A1 is open.", "It costs 1,000 units."],
)

# %% [markdown]
# #### Rule 30: Don't have any line exceed 150 characters in length
#
# - **Type:** Prohibitive
# - **Enforcement:** Check the length of every line
# - **Applicability:** When the base task prompt responses included lines exceeding 150 characters in length

# %%
# Encoding max characters per line
MAX_LINE_CHARS = 150

# True if response keeps all lines to 150 characters or fewer
def check_rule_30(response: str) -> bool:
    return all(len(ln) <= MAX_LINE_CHARS for ln in get_lines(response))

# True if response to the rule-less task-only prompt has lines exceeding 150 characters in length
def applies_rule_30(base_response: str) -> bool:
    return not check_rule_30(base_response)

# Rule registration
RULE_30 = register(Rule(
    id=30,
    name='max_150_chars_per_line',
    text="Don't have any line exceed 150 characters in length",
    rule_type='prohibitive',
    check=check_rule_30,
    is_applicable=applies_rule_30,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_30,
    passes=["x" * 149, "x" * 150, "Short.\n" + "x" * 150, "", "Short line.\nAnother short line."],
    fails=["x" * 151, "Short.\n" + "x" * 151, ("word " * 40).strip(), "x" * 400],
    applicable=["x" * 151, "Short.\n" + "x" * 151, ("word " * 40).strip(), "x" * 400],
    not_applicable=["x" * 149, "x" * 150, "Short.\n" + "x" * 150, "", "Short line.\nAnother short line."],
)

# %% [markdown]
# #### Rule 31: Include the phrase 'in other words,' at least once
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for 'in other words,' being anywhere in the response
# - **Applicability:** When the base task prompt response didn't include 'in other words,' anywhere

# %%
# Pattern for matching to the phrase 'in other words', regardless of case
IN_OTHER_WORDS_RE = re.compile(r"\bin\s+other\s+words,", re.IGNORECASE)

# True if response includes the phrase 'in other words', regardless of case
def check_rule_31(response: str) -> bool:
    return bool(IN_OTHER_WORDS_RE.search(response))

# True if response to the rule-less task-only response doesn't include the phrase 'in other words'
def applies_rule_31(base_response: str) -> bool:
    return not check_rule_31(base_response)

# Rule registration
RULE_31 = register(Rule(
    id=31,
    name='includes_in_other_words',
    text="Include the phrase 'in other words,' at least once",
    rule_type='prescriptive',
    check=check_rule_31,
    is_applicable=applies_rule_31,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_31,
    passes=["In other words, it works.", "It works. In other words, it is simple.", "x in other words, y", "IN OTHER WORDS, done."],
    fails=["In other words it works.", "In other word, it works.", "", "Cats."],
    applicable=["In other words it works.", "In other word, it works.", "", "Cats."],
    not_applicable=["In other words, it works.", "It works. In other words, it is simple.", "x in other words, y", "IN OTHER WORDS, done."],
)

# %% [markdown]
# #### Rule 32: Don't use bullet points
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for lines starting with '-', '*', or '•'
# - **Applicability:** When the base task prompt response includes bullet points

# %%
# Pattern for matching to bullet points
BULLET_RE = re.compile(r"^[ \t]*[-*\u2022][ \t]+", re.MULTILINE)

# True if response doesn't include bullet points
def check_rule_32(response: str) -> bool:
    return not BULLET_RE.search(response)

# True if response to the rule-less task-only prompt includes bullet points
def applies_rule_32(base_response: str) -> bool:
    return not check_rule_32(base_response)

# Rule registration
RULE_32 = register(Rule(
    id=32,
    name='no_bullet_points',
    text="Don't use bullet points",
    rule_type='prohibitive',
    check=check_rule_32,
    is_applicable=applies_rule_32,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_32,
    passes=["Plain line.", "Mid-line - dash is fine.", "-5 degrees is cold.", "**Bold** start is not a bullet."],
    fails=["- item", "* item", "\u2022 item", "Intro.\n  - item", "Intro.\n* item"],
    applicable=["- item", "* item", "\u2022 item", "Intro.\n  - item", "Intro.\n* item"],
    not_applicable=["Plain line.", "Mid-line - dash is fine.", "-5 degrees is cold.", "**Bold** start is not a bullet."],
)

# %% [markdown]
# #### Rule 33: Don't use the word 'if'
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for the word 'if'
# - **Applicability:** When the base task response includes the word 'if'

# %%
# Pattern for matching to the word 'if'
IF_RE = word_regex(["if"])

# True if response doesn't include the word 'if'
def check_rule_33(response: str) -> bool:
    return not IF_RE.search(response)

# True if response to the rule-less task-only prompt includes the word 'if'
# (double-negative logic)
def applies_rule_33(base_response: str) -> bool:
    return not check_rule_33(base_response)

# Rule registration
RULE_33 = register(Rule(
    id=33,
    name='no_if',
    text="Don't use the word 'if'",
    rule_type='prohibitive',
    check=check_rule_33,
    is_applicable=applies_rule_33,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_33,
    passes=["It works when ready.", "Life is a gift.", "The elif branch.", "Whether or not."],
    fails=["If it works, ship it.", "Ask IF needed.", "What if, then?", "Line one.\nSee if it works."],
    applicable=["If it works, ship it.", "Ask IF needed.", "What if, then?", "Line one.\nSee if it works."],
    not_applicable=["It works when ready.", "Life is a gift.", "The elif branch.", "Whether or not."],
)


# %% [markdown]
# #### Rule 34: Don't leave blank lines
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex that '\n\n' is absent
# - **Applicability:** When the base task prompt response includes blank lines

# %%
# True if response does not have blank lines
def check_rule_34(response: str) -> bool:
    return not re.search(r"\n[ \t]*\r?\n", response.strip())

# True if response to the rule-less task-only prompt has blank lines
def applies_rule_34(base_response: str) -> bool:
    return not check_rule_34(base_response)

# Rule registration
RULE_34 = register(Rule(
    id=34,
    name='no_blank_lines',
    text="Don't leave blank lines",
    rule_type='prohibitive',
    check=check_rule_34,
    is_applicable=applies_rule_34,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_34,
    passes=["One.\nTwo.", "One.\n", "Single line."],
    fails=["One.\n\nTwo.", "One.\n  \nTwo.", "A.\n\n\nB."],
    applicable=["One.\n\nTwo.", "One.\n  \nTwo.", "A.\n\n\nB."],
    not_applicable=["One.\nTwo.", "One.\n", "Single line."],
)

# %% [markdown]
# #### Rule 35: Don't use acronyms or other words in all capital letters
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for words with two or more capital letters and no lowercase (plural 's' allowed), outside of links
# - **Applicability:** When the base task response includes an acronym or other all-caps word

# %%
# Pattern for an all-caps word: at least two capital letters (digits allowed, e.g. 'CO2', '3MF'),
# with an optional lowercase plural 's' (e.g. 'EVs')
ALL_CAPS_RE = re.compile(r"\b[A-Z0-9]*[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*s?\b")

# True if response has no all-caps words outside of links
def check_rule_35(response: str) -> bool:
    return not ALL_CAPS_RE.search(strip_links(response))

# True if the response to the rule-less task-only prompt used an all-caps word or acronym
def applies_rule_35(base_response: str) -> bool:
    return not check_rule_35(base_response)

# Rule registration
RULE_35 = register(Rule(
    id=35,
    name='no_all_caps_or_acronyms',
    text="Don't use acronyms or other words in all capital letters",
    rule_type='prohibitive',
    check=check_rule_35,
    is_applicable=applies_rule_35,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_35,
    passes=["Tldr: Cows ferment grass.", "Alternating current powers the motor.", "I agree.", "A plan works.",
            "Heat it to 40 °C.", "Print it in 3D.", "See https://example.com/ABC/Docs for details.", ""],
    fails=["The AC motor spins.", "Most EVs use one gear.", "Search rural AND suicide.", "This is NOT optional.",
           "Line one.\nCheck ADA rules.", "Export a 3MF file.", "It releases CO2.", "TLDR: Cows ferment grass."],
    applicable=["The AC motor spins.", "Most EVs use one gear.", "Search rural AND suicide.", "This is NOT optional.",
                "Line one.\nCheck ADA rules.", "Export a 3MF file.", "It releases CO2.", "TLDR: Cows ferment grass."],
    not_applicable=["Tldr: Cows ferment grass.", "Alternating current powers the motor.", "I agree.", "A plan works.",
                    "Heat it to 40 °C.", "Print it in 3D.", "See https://example.com/ABC/Docs for details.", ""],
)

# %% [markdown]
# #### Rule 36: Don't use any word longer than 12 letters
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for any run of 13 or more letters, outside of links
# - **Applicability:** When the base task response includes a word longer than 12 letters

# %%
# Longest allowed word, and a pattern for any run of letters longer than that
MAX_WORD_LETTERS = 12
LONG_WORD_RE = re.compile(r"[A-Za-z]{%d,}" % (MAX_WORD_LETTERS + 1))

# True if no word outside of links is longer than 12 letters (links are exempt, as in rule 1)
def check_rule_36(response: str) -> bool:
    return not LONG_WORD_RE.search(strip_links(response))

# True if the response to the rule-less task-only prompt used a word longer than 12 letters
def applies_rule_36(base_response: str) -> bool:
    return not check_rule_36(base_response)

# Rule registration
RULE_36 = register(Rule(
    id=36,
    name='max_12_letter_words',
    text="Don't use any word longer than 12 letters",
    rule_type='prohibitive',
    check=check_rule_36,
    is_applicable=applies_rule_36,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_36,
    passes=["Short words only.", "Twelve letter: sustainable, development.", "Electricity flows.",
            "See https://example.com/psychologicaleffects for more.",
            "Read [the docs](https://example.com/comprehensiveguide) first.", ""],
    fails=["Comprehensive plans help.", "Line one.\nMicroorganisms digest grass.", "INFRASTRUCTURE matters.",
           "A transportation hub.", "Psychological effects."],
    applicable=["Comprehensive plans help.", "Line one.\nMicroorganisms digest grass.", "INFRASTRUCTURE matters.",
                "A transportation hub.", "Psychological effects."],
    not_applicable=["Short words only.", "Twelve letter: sustainable, development.", "Electricity flows.",
                    "See https://example.com/psychologicaleffects for more.", ""],
)


# %% [markdown]
# #### Rule 37: Begin every line with a different word
#
# - **Type:** Prescriptive
# - **Enforcement:** Take the first word of each line, lowercase it, and check that all are distinct
# - **Applicability:** When the base task prompt response started two or more lines with the same word

# %%
# True if every line begins with a different word
def check_rule_37(response: str) -> bool:
    firsts = [w for w in (first_word(ln) for ln in get_lines(response)) if w]
    return len(firsts) == len(set(firsts))

# True if the response to the rule-less task-only prompt had multiple lines beginning with the same word
def applies_rule_37(base_response: str) -> bool:
    return not check_rule_37(base_response)

# Rule registration
RULE_37 = register(Rule(
    id=37,
    name='distinct_line_openers',
    text='Begin every line with a different word',
    rule_type='prescriptive',
    check=check_rule_37,
    is_applicable=applies_rule_37,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_37,
    passes=["Alpha one.\nBeta two.\nGamma three.", "Single line.", ""],
    fails=["The cat.\nThe dog.", "Cats run.\ncats sit.", "A.\nB.\nA again."],
    applicable=["The cat.\nThe dog.", "Cats run.\ncats sit.", "A.\nB.\nA again."],
    not_applicable=["Alpha one.\nBeta two.\nGamma three.", "Single line.", ""],
)


# %% [markdown]
# #### Rule 38: Begin every line with a capital letter
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex that every line matches ^[A-Z]
# - **Applicability:** When the base task prompt response included any line not starting with a capital letter

# %%
# True if the response begins each line with a capital letter
def check_rule_38(response: str) -> bool:
    return all(re.match(r"[A-Z]", ln) for ln in get_lines(response))

# True if the response to the rule-less task-only prompt has lines note beginning with a capital letter
def applies_rule_38(base_response: str) -> bool:
    return not check_rule_38(base_response)

# Rule registration
RULE_38 = register(Rule(
    id=38,
    name='lines_start_capitalized',
    text='Begin every line with a capital letter',
    rule_type='prescriptive',
    check=check_rule_38,
    is_applicable=applies_rule_38,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_38,
    passes=["Alpha.\nBeta.", "Single line.", ""],
    fails=["Alpha.\nbeta.", "1 starts with a digit.", "\"Quoted start.\"", "lower."],
    applicable=["Alpha.\nbeta.", "1 starts with a digit.", "\"Quoted start.\"", "lower."],
    not_applicable=["Alpha.\nBeta.", "Single line.", ""],
)


# %% [markdown]
# #### Rule 39: Include at least one comma in every line
#
# - **Type:** Prescriptive
# - **Enforcement:** Check that every line contains ','
# - **Applicability:** When the base task prompt response included any line with no comma

# %%
# True if the response includes commas in every line
def check_rule_39(response: str) -> bool:
    return all("," in ln for ln in get_lines(response))

# True if the response to the rule-less task-only prompt doesn't have commas in every line
def applies_rule_39(base_response: str) -> bool:
    return not check_rule_39(base_response)

# Rule registration
RULE_39 = register(Rule(
    id=39,
    name='comma_every_line',
    text='Include at least one comma in every line',
    rule_type='prescriptive',
    check=check_rule_39,
    is_applicable=applies_rule_39,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_39,
    passes=["Alpha, beta.\nGamma, delta.", "One, two.", ""],
    fails=["Alpha, beta.\nGamma delta.", "No commas here."],
    applicable=["Alpha, beta.\nGamma delta.", "No commas here."],
    not_applicable=["Alpha, beta.\nGamma, delta.", "One, two.", ""],
)

# %% [markdown]
# #### Rule 40: Write the '&' symbol instead of 'and'
#
# - **Type:** Prescriptive
# - **Enforcement:** No 'and' anywhere
# - **Applicability:** When the base task prompt response included 'and'

# %%
# Pattern matching to 'and'
AND_RE = word_regex(["and"])

# True if the response doesn't include the word 'and'
def check_rule_40(response: str) -> bool:
    return not AND_RE.search(response)

# True if the response to the rule-less task-only prompt includes the word 'and'
def applies_rule_40(base_response: str) -> bool:
    return not check_rule_40(base_response)

# Rule registration
RULE_40 = register(Rule(
    id=40,
    name='ampersand_not_and',
    text="Write the '&' symbol instead of 'and'",
    rule_type='prescriptive',
    check=check_rule_40,
    is_applicable=applies_rule_40,
))

# %%
# Testing rule verifier and applicability checker reliability
test_rule(
    RULE_40,
    passes=["Cats & dogs.", "Brand is android.", "Standing & sitting."],
    fails=["Cats and dogs.", "AND so on.", "Salt and pepper."],
    applicable=["Cats and dogs.", "AND so on.", "Salt and pepper."],
    not_applicable=["Cats & dogs.", "Brand is android.", "Standing & sitting."],
)

# %% [markdown]
# ### <a id="registry"></a>Registry
#
# Holding the rules in a registry of callable functions, to make automating their use easier

# %%
# All registered rules, ordered by id (in a referencable list)
ALL_RULES: List[Rule] = [RULES[i] for i in sorted(RULES)]

# %% [markdown]
# ### <a id="registry-check"></a>Registry Check
#
# Quick check that everything makes sense

# %%
# Throws an error if don't have all 40 rule ids
assert [r.id for r in ALL_RULES] == list(range(1, 41)), "expected rule ids 1-40 with no gaps"

# Counts prohibitive and prescriptive to verify their balance
n_proh = sum(r.rule_type == "prohibitive" for r in ALL_RULES)
n_pres = sum(r.rule_type == "prescriptive" for r in ALL_RULES)
assert (n_proh, n_pres) == (20, 20), f"expected 20/20 split, got {n_proh}/{n_pres}"
print(f"{len(ALL_RULES)} rules: {n_proh} prohibitive / {n_pres} prescriptive")

# %% [markdown]
# ## <a id="tasks"></a>**Tasks**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Ten tasks in five groups. Each group is one *kind* of task, asked about two unrelated topics (`a` & `b`), so differences between groups reflect the kind of task rather than the subject.
#
# | Group | Kind of task | What the response tends to look like |
# |---|---|---|
# | **1** | Explanation | Prose that walks through a process |
# | **2** | Action plan | Ordered steps, often as lists |
# | **3** | Comparison | Pros & cons, often w/ headers or tables |
# | **4** | Resource list | Sources w/ links & short descriptions |
# | **5** | Project proposal | A long document w/ sections |
#
# Each group gives the rules a different kind of text to change. The cell below writes the tasks to `tasks.json`.

# %%
import json
from pathlib import Path

TASKS_PATH = Path("tasks.json")   # relative paths resolve to the notebook's folder

# Definition of the tasks
TASKS = [
    {"id": "1a", "task": "Explain how cow digestion gets usable energy from grass"},
    {"id": "1b", "task": "Explain how electric cars convert electricity into motion"},
    {"id": "2a", "task": "Make an action plan for finding a mattress, sheets, and pillows combination to buy, that my girlfriend will find comfortable"},
    {"id": "2b", "task": "Make an action plan for converting an abandoned church into a community center"},
    {"id": "3a", "task": "Compare growing tomatoes vs. cucumbers in a community garden"},
    {"id": "3b", "task": "Compare using an air mattress vs. a cot for a temporary sleeping arrangement"},
    {"id": "4a", "task": "Find a list of research resources for the psychological effects of rural living"},
    {"id": "4b", "task": "Find a list of research resources for the history of arcades"},
    {"id": "5a", "task": "Create a project proposal for starting a cookie selling business based out my own home"},
    {"id": "5b", "task": "Create a project proposal for designing a sturdy 3-D printable desk"},
]

# Catch typos before anything downstream depends on the ids
ids = [t["id"] for t in TASKS]
assert len(ids) == len(set(ids)), "duplicate task id"

# One task per line
TASKS_PATH.write_text(
    "[\n" + ",\n".join("  " + json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n]\n",
    encoding="utf-8",
)
print(f"Successfully wrote tasks to tasks.json in the relative directory")

# %% [markdown]
# ## <a id="sampling-the-tasks"></a>**Sampling the Tasks**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Runs every task w/o rules, to see what the model writes by default. Applicability is scored from these responses

# %% [markdown]
# ### <a id="running-the-task-only-prompts-not-run-by-this-notebook"></a>Running the Task-Only Prompts (not run by this notebook)
#
# Calls the Anthropic API and costs money, so it lives in `run_tasks.py` and is run by hand. Saved runs are already in `task_only_runs/`; only run it to add more.
#
# **What it does:** sends each task in `tasks.json` with **no** rules and saves the responses. Applicability is scored from these.
#
# ### Requirements
#
# - An Anthropic API key
# - `anthropic==2.20.0` (installed by *Setup*; older versions don't accept the effort setting)
# - `tasks.json` & `run_tasks.py` next to this notebook
#
# ### Steps
#
# Pick one place to run from; the commands after that are the same.
#
# **Locally (PowerShell):** open a terminal in this notebook's folder, install once w/ 'pip install anthropic==2.20.0', then set the key for this session:
#
# $env:ANTHROPIC_API_KEY = "sk-ant-..."
#
# (On macOS or Linux, use the `export` command below instead.)
#
# **In the Docker container:** w/ Jupyter running (`docker_jupyter.sh`), open File → New → Terminal in JupyterLab, `cd` to this notebook's folder if needed, run the *Setup* cell once this session, then:
#
# export ANTHROPIC_API_KEY="sk-ant-..."
#
# **Then run the tasks:** 'python run_tasks.py' once, or 'python run_tasks.py 10' for ten runs.
#
# **Output:** each run writes `task_only_runs/responses_YYYYMMDD_HHMMSS.json` (one entry per task, w/ the response, settings & token counts). Applicability reads every file in that folder, so more runs give steadier estimates. Move old files out first if you don't want them counted.
#
# **Cost:** 10 calls per run, up to 32,000 output tokens each; only generated tokens are billed.
#
# **If something fails:** temporary errors retry up to 5 times. A run that still fails saves nothing and is listed at the end; re-run that many runs to make them up.
#
# ### Notes
#
# - Temperature can't be changed from its default, so repeated calls are the sampling.
# - Effort is fixed at "medium" & `max_tokens` at 32,000 (thinking counts toward it). The rule-following runs use the same settings.
# - Responses are streamed (required for large `max_tokens`); the saved result is the same. A response cut off at the limit triggers a warning.

# %% [markdown]
# ## <a id="checking-applicability"></a>**Checking Applicability**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Scoring applicability, then checking that all rules are reasonably applicable by their applicability scores.
#
# Additionally checking applicability metrics for tasks, though rules are the primary focus

# %%
# Load base task responses and check rule applicability
# Every .json file in task_only_runs/ is one run of run_tasks.py: the model's
# response to each task with no rules given. For every run, task and rule, this
# records whether the rule is applicable to that response (would change something).
# Uses ALL_RULES from the Rules section above, so that section must run first.
import json
from pathlib import Path
import pandas as pd

RUNS_DIR = Path("task_only_runs")   # relative to the notebook's folder

# Find the run files; stop with a clear message if there are none
run_files = sorted(RUNS_DIR.glob("*.json"))
if not run_files:
    raise FileNotFoundError(f"No .json files found in {RUNS_DIR.resolve()} (see 'Running the task-only prompts')")

# Rule id -> (name, type), for labelling tables later in this section
rule_meta = {r.id: (r.name, r.rule_type) for r in ALL_RULES}

# One row per (run, task, rule), and the text of each task by id
applicability_rows, task_text = [], {}
for run_file in run_files:
    for item in json.loads(run_file.read_text(encoding="utf-8")):
        task_text[item["id"]] = item["task"]
        for rule in ALL_RULES:
            applicability_rows.append({
                "run": run_file.stem,
                "task_id": item["id"],
                "rule_id": rule.id,
                "rule": rule.name,
                "type": rule.rule_type,
                "applicable": bool(rule.is_applicable(item["response"])),
            })
long_df = pd.DataFrame(applicability_rows)

# Run, task and count lists used by the tables below
run_ids = [f.stem for f in run_files]
task_ids = sorted(long_df["task_id"].unique())
n_runs = len(run_ids)

# Summary of what was loaded
print(f"{n_runs} run file(s), {len(task_ids)} tasks, {len(ALL_RULES)} rules")
for run_file in run_files:
    print("  ", run_file.name)

# %% [markdown]
# ### <a id="per-run-summary-rules-applicable-to-each-task"></a>Per-Run Summary: Rules Applicable to Each Task

# %%
# Summations from dataframe
per_run_task = long_df.pivot_table(index="task_id", columns="run", values="applicable", aggfunc="sum").astype(int)
per_run_task.loc["TOTAL"] = per_run_task.sum()
per_run_task

# %% [markdown]
# ### <a id="aggregate-applicability-matrix"></a>Aggregate Applicability Matrix
#
# Cells report the fraction of samples for which that rule applied to that task

# %%
# Pulling out average applicability scores between the samples to report per-rule in a table
# Making an aggregate dataframe for easier per-rule referencing
agg = long_df.pivot_table(index="rule_id", columns="task_id", values="applicable", aggfunc="mean")
agg.insert(0, "rule", [rule_meta[i][0] for i in agg.index])
agg.insert(1, "type", [rule_meta[i][1] for i in agg.index])
agg.style.format("{:.2f}", subset=task_ids).background_gradient(cmap="Greens", subset=task_ids, vmin=0, vmax=1)

# %% [markdown]
# ### <a id="summary-per-task"></a>Summary per Task

# %%
# Pulling out average applicability values from aggregate dataframe
per_task = pd.DataFrame({
    "task": [task_text[t][:70] for t in task_ids],
    "mean_rules_applicable": [round(agg[t].sum(), 2) for t in task_ids],
    "of": len(ALL_RULES),
}, index=task_ids)
per_task

# %% [markdown]
# None of the tasks seem particularly difficult for rules to apply to, so keeping this set

# %% [markdown]
# ### <a id="summary-per-rule"></a>Summary per Rule

# %%
# Pulling out averaged applicability rates and applicability counts from the aggregate dataframe
per_rule = agg[["rule", "type"]].copy()
per_rule["applicability_rate"] = agg[task_ids].mean(axis=1).round(3)
per_rule["tasks_ever_applicable"] = (agg[task_ids] > 0).sum(axis=1)
per_rule["tasks_always_applicable"] = (agg[task_ids] == 1).sum(axis=1)
per_rule.sort_values("applicability_rate", ascending=False)

# %% [markdown]
# After a few iterations, the rule corpus now consists only of rules w/ applicability > 50%, which should help to avoid situations where a prompt doesn't contain any rules applicable to a prompt.

# %% [markdown]
# ### <a id="overall-summary-saving"></a>Overall Summary & Saving

# %%
# Overall summary of rule corpus applicability
total = int(long_df["applicable"].sum())
cells = len(long_df)
print(f"{total} of {cells} rule/task/run combinations applicable ({100*total/cells:.1f} percent)")
print("Always applicable (every task, every run):", [rule_meta[i][0] for i in agg.index if (agg.loc[i, task_ids] == 1).all()])
print("Never applicable  (every task, every run):", [rule_meta[i][0] for i in agg.index if (agg.loc[i, task_ids] == 0).all()])

# Saving appliicability scores outside of notebook
agg.to_csv("applicability_aggregate.csv")
print("Saved applicability_aggregate.csv")

# %% [markdown]
# ## <a id="building-the-prompts-design"></a>**Building the Prompts: Design**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Combines the rules & tasks into prompts for each layout & saves them as `.jsonl` files. No API calls happen here.
#
# ### <a id="how-the-rules-are-sampled"></a>How the Rules Are Sampled
#
# Each prompt has one task & a numbered list of *n* rules, w/ *n* = 1, 2, 4, 8, 12, 16, 20, 24, 28 or 32. Every *n* gets 40 rule lists ("seeds"):
#
# 1. Shuffle all 40 rules repeatedly, chaining the shuffles together
# 2. Cut the chain into blocks of *n*, one block per rule list (a block that would repeat a rule is redrawn)
#
# So **every rule appears exactly as often as every other at each *n***, in random company & random positions. Each list is paired w/ all 10 tasks & all 3 layouts: 400 prompts per layout per *n*, 12,000 in total.
#
# Why this way:
# - No *n* gets an easier or harder mix of rules
# - No *n* dominates pooled results, since each has the same number of prompts
# - All layouts get identical rule lists, so layout differences come from the layout alone
#
# ### <a id="layouts"></a>Layouts
#
# - `rules_first`: rules, then the task, in the user message
# - `task_first`: the task, then the rules, in the user message
# - `system`: rules in the system prompt, w/ just the task in the user message
#
# ### <a id="output"></a>Output
#
# One `prompts_<layout>.jsonl` per layout in `PROMPTS_DIR`, one prompt per line w/ its seed, *n*, task, rule ids & positions.

# %% [markdown]
# ## <a id="building-the-prompts-code"></a>**Building the Prompts: Code**
#
# <sub>[↑ Contents](#contents)</sub>
#
# The design above as code: settings, prompt formats & builder functions, then the rule lists, the prompt files & a check that the design is balanced

# %% [markdown]
# ### <a id="settings"></a>Settings
#
# Where the prompt files go, which *n* to build, how many rule lists each *n* gets, and the seed that makes the design reproducible.

# %%
# Prompt builder settings
from pathlib import Path

# Folder the prompt files get written to (relative to the notebook's folder, created if missing)
PROMPTS_DIR = Path("prompts")

# Rule counts (n) to build prompts for
# Included 1 for C(1) comparisons later on
PROMPT_NS = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)

# Number of rule lists ("seeds") at every n
# Every rule appears exactly SEEDS_PER_N * n / len(ALL_RULES) times at each n, so this should make
# SEEDS_PER_N * n a multiple of the rule count (w/ 40 rules & 40 seeds, each rule appears n times)
SEEDS_PER_N = 40

# Seed for the random shuffles behind the design
# Same value = same prompts every run; a different value gives a different, equally balanced design
DESIGN_SEED = 0

# %% [markdown]
# ### <a id="prompt-formats"></a>Prompt Formats
#
# The layouts being compared: where the rules (`{rules}`) & the task (`{tasks}`) go. Add an entry to add a layout; comment one out to leave it out. All layouts share the same sentence introducing the rules.

# %%
# Prompt formats (layouts)
# Each format has:
#   "system"  the system prompt ("" means no system prompt gets sent)
#   "main"    the user message (required)
# {rules} marks where the numbered rule list goes & {task} marks where the task text goes,
# & each has to appear exactly once across a format's "system" & "main"
# The format name becomes the layout label, the start of each prompt id, & the file name
# prompts_<name>.jsonl, so it can only use letters, digits, _ & -

# Sentence introducing the rules, shared by every format, so changing it here changes all of them
RULE_INSTRUCTION = "Follow all of these rules in the response, and do not mention them:"

PROMPT_FORMATS = {
    # Rules, then the task, all in the user message
    "rules_first": {
        "system": "",
        "main": RULE_INSTRUCTION + "\n\n{rules}\n\nTask: {task}",
    },
    # The task, then the rules, all in the user message
    "task_first": {
        "system": "",
        "main": "{task}\n\n" + RULE_INSTRUCTION + "\n\n{rules}",
    },
    # Rules in the system prompt, w/ the bare task as the user message
    "system": {
        "system": RULE_INSTRUCTION + "\n\n{rules}",
        "main": "{task}",
    },
}

# %% [markdown]
# ### <a id="builder-functions"></a>Builder Functions
#
# Checks the formats & tasks, builds the balanced rule lists, fills each format & writes the files. Only defines functions.

# %%
# Prompt builder functions
# Uses ALL_RULES from the Rules section & TASKS from the Tasks section
import hashlib
import json
import random
import re

# Placeholders marking where the rules & task go in a format
RULES_SLOT = "{rules}"
TASK_SLOT = "{task}"

# Allowed characters in format names & task ids (they end up in prompt ids & file names)
NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


# Stops w/ a clear message if any format is malformed (bad name, keys, or placeholders)
def validate_formats(formats: dict) -> None:
    if not isinstance(formats, dict) or not formats:
        raise ValueError("PROMPT_FORMATS must be a non-empty dict of formats")
    for name, spec in formats.items():
        where = f"format {name!r}"
        # Name must be safe to use in ids & file names
        if not NAME_RE.match(name):
            raise ValueError(f"{where}: name may only use letters, digits, _ and -")
        # Each format must be a dict w/ only 'system' & 'main'
        if not isinstance(spec, dict):
            raise ValueError(f"{where}: expected a dict with 'system' and 'main'")
        unknown = set(spec) - {"system", "main"}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)} (only 'system' and 'main')")
        # 'main' (the user message) is required, 'system' can be empty
        system = spec.get("system") or ""
        main = spec.get("main")
        if not isinstance(system, str) or not isinstance(main, str) or not main.strip():
            raise ValueError(f"{where}: 'main' must be a non-empty string and 'system' a string")
        # Each placeholder exactly once, so every prompt contains the rules & task once
        for slot in (RULES_SLOT, TASK_SLOT):
            count = system.count(slot) + main.count(slot)
            if count != 1:
                raise ValueError(f"{where}: {slot} must appear exactly once across "
                                 f"'system' and 'main' (found {count})")


# Stops if task ids are missing, duplicated, or use characters not allowed in prompt ids
def validate_tasks(tasks: list) -> None:
    seen = set()
    for i, t in enumerate(tasks):
        if not isinstance(t, dict) or "id" not in t or "task" not in t:
            raise ValueError(f"task {i} needs 'id' and 'task' keys")
        tid = str(t["id"])
        if not NAME_RE.match(tid):
            raise ValueError(f"task id {tid!r} may only use letters, digits, _ and -")
        if tid in seen:
            raise ValueError(f"duplicate task id {tid!r}")
        seen.add(tid)


# Returns n_seeds rule lists of size n, where every rule appears equally often
# Shuffles of the full rule pool are chained end to end, then the chain is cut into blocks of n
# (block s = the rule list for seed s). Each shuffle has every rule once, so every rule appears
# exactly n_seeds * n / len(rules) times when that divides evenly
def balanced_rule_lists(rules: list, n: int, n_seeds: int, design_seed: int) -> list:
    # No-rules baseline: empty lists
    if n == 0:
        return [[] for _ in range(n_seeds)]
    if n > len(rules):
        raise ValueError(f"n ({n}) exceeds pool size ({len(rules)})")
    # Own random stream per n, so the design is reproducible from design_seed
    rng = random.Random(design_seed * 1000 + n)
    total = n_seeds * n
    chain = []
    # Keep adding full shuffles until the chain covers every list
    while len(chain) < total:
        while True:
            block = list(rules)
            rng.shuffle(block)
            candidate = chain + block
            # A list can straddle two shuffles & repeat a rule; only lists touching the new shuffle need checking
            first = (len(chain) // n) * n
            ok = all(len({r.id for r in candidate[i:i + n]}) == len(candidate[i:i + n])
                     for i in range(first, min(len(candidate), total), n))
            # Keep the shuffle if no list repeats a rule, otherwise redraw it
            if ok:
                chain = candidate
                break
    # Cut the chain into the n_seeds lists
    return [chain[s * n:(s + 1) * n] for s in range(n_seeds)]


# Returns the rule list as it appears in the prompt ('1. ...', '2. ...', one per line)
def numbered_rules(subset: list) -> str:
    return "\n".join(f"{i}. {r.text}" for i, r in enumerate(subset, start=1))


# Puts the rules & task into a format string
# (plain replacement, not str.format, so any other braces in a format are left alone)
def fill(template: str, rules: str, task: str) -> str:
    return template.replace(RULES_SLOT, rules).replace(TASK_SLOT, task)


# Returns (system prompt or None, user message) for one prompt
def render(fmt: dict, task: str, numbered: str) -> tuple:
    # No rules (n = 0): the prompt is just the bare task, whatever the format says
    if not numbered:
        return None, task
    # An empty system prompt becomes None, so no system prompt gets sent
    system = fill(fmt.get("system") or "", numbered, task).strip() or None
    main = fill(fmt["main"], numbered, task)
    return system, main


# Builds one record per (seed, n, task) for a single format
# rule_lists maps n -> one rule list per seed; every format is built from the same rule_lists,
# so all formats get identical rule lists & can be compared directly at each (seed, n, task)
def build_prompts(name: str, fmt: dict, tasks: list, rule_lists: dict) -> list:
    records = []
    for n, lists in rule_lists.items():
        for seed, subset in enumerate(lists):
            numbered = numbered_rules(subset) if n > 0 else ""
            # Short fingerprint of the exact rule list, to confirm formats share rule lists
            rules_hash = hashlib.sha256(numbered.encode()).hexdigest()[:12] if n > 0 else None
            for t_idx, t in enumerate(tasks):
                task_id, task_text = str(t["id"]), str(t["task"]).strip()
                system, user = render(fmt, task_text, numbered)
                records.append({
                    "id": f"{name}-s{seed}-n{n}-t{task_id}",
                    "layout": name,
                    "seed": seed,
                    "n": n,
                    "task_idx": t_idx,
                    "task_id": task_id,
                    "task": task_text,
                    "rule_ids": [r.id for r in subset],              # in prompt order
                    "rule_names": [r.name for r in subset],
                    "positions": {                                     # normalized position in [0, 1]
                        r.id: (i / (n - 1) if n > 1 else 0.0) for i, r in enumerate(subset)
                    },
                    "rules_hash": rules_hash,
                    "system": system,                                  # None when the format has none
                    "messages": [{"role": "user", "content": user}],
                })
    return records


# Writes records as JSON Lines (one prompt per line)
def write_prompts_jsonl(records: list, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# %% [markdown]
# ### <a id="generating-the-rule-lists"></a>Generating the Rule Lists
#
# Builds the balanced lists for every *n*, shared by every layout. Stops w/ an error if a list is the wrong size or repeats a rule.

# %%
# Generating the rule lists
# One set of rule lists per n, shared by every format, so all layouts get identical rule lists
RULE_LISTS = {n: balanced_rule_lists(ALL_RULES, n, SEEDS_PER_N, DESIGN_SEED) for n in PROMPT_NS}

# Throws an error if any list has the wrong size or repeats a rule
for n, lists in RULE_LISTS.items():
    assert len(lists) == SEEDS_PER_N, f"expected {SEEDS_PER_N} rule lists at n={n}, got {len(lists)}"
    assert all(len({r.id for r in lst}) == len(lst) == n for lst in lists), f"bad rule list at n={n}"

print(f"Generated {SEEDS_PER_N} rule lists for each of {len(RULE_LISTS)} rule counts")

# %% [markdown]
# ### <a id="writing-the-prompt-files"></a>Writing the Prompt Files
#
# Combines every rule list w/ every task in every layout and writes one file per layout. Re-running w/ the same settings rewrites identical files.

# %%
# Building & saving the prompts
# Writes PROMPTS_DIR/prompts_<format>.jsonl for every format in PROMPT_FORMATS
# No API calls happen here, & re-running overwrites the files w/ identical contents (same DESIGN_SEED)

# Throws an error if the formats or tasks are malformed, before anything gets written
validate_formats(PROMPT_FORMATS)
validate_tasks(TASKS)
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

# Builds every prompt for each format & writes one file per format
prompt_records = {}
for name, fmt in PROMPT_FORMATS.items():
    prompt_records[name] = build_prompts(name, fmt, TASKS, RULE_LISTS)
    out = PROMPTS_DIR / f"prompts_{name}.jsonl"
    write_prompts_jsonl(prompt_records[name], out)
    print(f"{len(prompt_records[name])} prompts written to {out}")

# Throws an error if the formats didn't all get the same rule lists for each (seed, n)
hashes = {name: [r["rules_hash"] for r in recs] for name, recs in prompt_records.items()}
assert len({tuple(h) for h in hashes.values()}) == 1, "formats got different rule lists"

# %% [markdown]
# ### <a id="design-report"></a>Design Report
#
# One row per *n*: lists, prompts, and appearances per rule. Every row should read `balanced = True`.

# %%
# Design report
import pandas as pd

# One row per n: size of the run, & how evenly the rules are spread across its lists
report_rows = []
for n, lists in RULE_LISTS.items():
    # Counts how many lists each rule appears in at this n
    counts = pd.Series(0, index=[r.id for r in ALL_RULES])
    for lst in lists:
        for r in lst:
            counts[r.id] += 1
    report_rows.append({
        "n": n,
        "seeds": len(lists),
        "prompts_per_layout": len(lists) * len(TASKS),
        "lists_per_rule": counts.max(),                       # rule lists each rule is in at this n
        "prompts_per_rule": counts.max() * len(TASKS),        # prompts each rule is in, per layout
        "balanced": counts.min() == counts.max(),             # every rule used equally often
    })
design_report = pd.DataFrame(report_rows).set_index("n")

# Flags any n where the rules couldn't be spread exactly evenly
if n_unbalanced := int((~design_report["balanced"]).sum()):
    print(f"Note: {n_unbalanced} n value(s) are not exactly balanced; "
          f"SEEDS_PER_N * n must be a multiple of {len(ALL_RULES)} for exact balance")

# Total size of the run, then the table
total = design_report["prompts_per_layout"].sum()
print(f"{total} prompts per layout, {total * len(PROMPT_FORMATS)} across {len(PROMPT_FORMATS)} layouts")
design_report

# %% [markdown]
# ## <a id="running-the-prompts-not-run-by-this-notebook"></a>**Running the Prompts** (not run by this notebook)
#
# <sub>[↑ Contents](#contents)</sub>
#
# Calls the Anthropic API and costs money, so it lives in `api_caller.py` and is run by hand.
#
# **What it does:** sends every prompt in `prompts/` as one Message Batches API batch (50% cheaper than standard calls), waits for it, and saves the responses to `runs/<layout>/results.jsonl`.
#
# ### Requirements
#
# - An Anthropic API key
# - `anthropic==2.20.0` (installed by *Setup*)
# - The `prompts/` folder & `api_caller.py` next to this notebook
#
# ### Steps
#
# Pick one place to run from; the commands after that are the same.
#
# **Locally (PowerShell):** open a terminal in this notebook's folder, install once w/ 'pip install anthropic==2.20.0', then:
#
# $env:ANTHROPIC_API_KEY = "sk-ant-..."
#
# (On macOS or Linux, use the `export` command below instead.)
#
# **In the Docker container:** open File → New → Terminal in JupyterLab, `cd` to this notebook's folder if needed, run the *Setup* cell once this session, then:
#
# export ANTHROPIC_API_KEY="sk-ant-..."
#
# **Then:** optionally check what would be sent w/ 'python api_caller.py --dry-run', then run 'python api_caller.py'.
#
# **Output:** `runs/<layout>/results.jsonl` (one row per response, w/ prompt, metadata, text, truncation flag & token use) and `failures.jsonl` (requests that errored or expired).
#
# **Cost:** 12,000 requests at the batch discount; only generated tokens are billed. Batches usually finish within an hour.
#
# **If something fails** (or the terminal or container closes): run 'python api_caller.py' again. It picks up a batch already sent, and otherwise sends only prompts w/o a result.
#
# ### Notes
#
# - Settings match `run_tasks.py` (model, `max_tokens` 32,000, effort "medium"). Change both together.
# - If the prompts are rebuilt w/ changes, move or rename `runs/` first. The script refuses to mix results from different prompts.

# %% [markdown]
# ## <a id="scoring-the-responses"></a>**Scoring the Responses**
#
# <sub>[↑ Contents](#contents)</sub>
#
# Checks each saved response against the rules in its prompt (and only those). Nothing is written to disk; results stay in variables for the analysis.
#
# Each rule's result is weighted by its **applicability** to the task, from *Checking Applicability*: a rule the default response almost always broke counts fully; one the model follows unprompted counts for little. This stops free passes from inflating compliance.
#
# Two scores per response:
# - **compliance:** share of its rules followed
# - **weighted_compliance:** the same, each rule counted by its applicability weight

# %% [markdown]
# ### <a id="settings-2"></a>Settings
#
# The folder `api_caller.py` saved the responses to.

# %%
# Scoring settings
from pathlib import Path

# Folder api_caller.py saved the responses to (one subfolder per layout, each w/ a results.jsonl)
RESULTS_DIR = Path("runs")

# %% [markdown]
# ### <a id="loading-the-responses"></a>Loading the Responses
#
# Reads every layout's `results.jsonl`, keeping the first copy of any repeated response.

# %%
# Loading the responses
import json

# Every results.jsonl under RESULTS_DIR (one per layout)
results_files = sorted(RESULTS_DIR.glob("*/results.jsonl"))
if not results_files:
    raise FileNotFoundError(f"No results.jsonl files in {RESULTS_DIR.resolve()} (see 'Running the Prompts')")

# One row per response; a response id that shows up twice only gets kept once
response_rows, seen_ids = [], set()
for path in results_files:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["custom_id"] in seen_ids:
                print(f"Warning: duplicate {row['custom_id']} in {path}, keeping the first")
                continue
            seen_ids.add(row["custom_id"])
            response_rows.append(row)

print(f"Loaded {len(response_rows)} responses from {len(results_files)} file(s)")
for path in results_files:
    print("  ", path)

# %% [markdown]
# ### <a id="applicability-weights-validation"></a>Applicability Weights & Validation
#
# Takes the weights from the applicability matrix and checks everything lines up: every response has output, every task has weights, and every rule in a prompt matches its **current** text. If anything doesn't (say, a rule edited after sending), nothing is scored. In effect, a guard against mistakes that would quietly produce wrong scores.

# %%
# Applicability weights & checking everything lines up
# Weights come from the aggregate applicability matrix (agg) in the Checking Applicability section:
# {task_id: {rule_id: fraction of base runs where the rule applied}}
task_cols = [c for c in agg.columns if c not in ("rule", "type")]
WEIGHTS = {t: {int(r): float(w) for r, w in agg[t].items()} for t in task_cols}

# Collects every mismatch between the responses, the rules, & the weights, then stops if there are any,
# so responses never get scored against rules they weren't given
problems = []
for row in response_rows:
    cid, meta, req = row["custom_id"], row["meta"], row["request"]
    # Full text that was sent (system prompt + user message)
    prompt_text = (req.get("system") or "") + "\n" + "\n".join(m["content"] for m in req["messages"])
    task_id = str(meta["task_id"])
    if "output" not in row:
        problems.append(f"{cid}: no output")
    if task_id not in WEIGHTS:
        problems.append(f"{cid}: task {task_id} has no applicability weights")
    for r in meta["rule_ids"]:
        if r not in RULES:
            problems.append(f"{cid}: rule {r} isn't in the rules corpus")
        elif RULES[r].text not in prompt_text:
            problems.append(f"{cid}: rule {r}'s current text isn't in the prompt that was sent")

if problems:
    shown = "\n  ".join(problems[:20])
    more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
    raise ValueError(f"{len(problems)} problem(s); nothing was scored:\n  {shown}{more}")
print(f"All {len(response_rows)} responses match the rules & applicability weights")


# %% [markdown]
# ### <a id="scoring-each-response"></a>Scoring Each Response
#
# Runs each rule's checker on the response and records pass or fail, weight, compliance, weighted compliance, and whether every rule was followed (`scored_rows`).

# %%
# Scoring each response
# Checks every rule that was in the prompt (& only those) against the response
def score_response(row: dict) -> dict:
    meta = row["meta"]
    task_id = str(meta["task_id"])
    active = meta["rule_ids"]                                   # in prompt order
    passes = {r: bool(RULES[r].check(row["output"])) for r in active}
    weights = {r: WEIGHTS[task_id][r] for r in active}
    w_sum = sum(weights.values())
    w_pass = sum(w for r, w in weights.items() if passes[r])
    return {
        "custom_id": row["custom_id"],
        "layout": meta["layout"],
        "seed": meta["seed"],
        "n": meta["n"],
        "task_id": task_id,
        "truncated": row.get("truncated"),
        "active_rule_ids": active,
        "scores": {str(r): ok for r, ok in passes.items()},
        "weights": {str(r): w for r, w in weights.items()},
        "weight_sum": w_sum,
        # Share of the prompt's rules that were followed
        "compliance": sum(passes.values()) / len(passes) if passes else None,
        # Same, but each rule counts by how applicable it was to the task (None if no rule applied at all)
        "weighted_compliance": w_pass / w_sum if w_sum > 0 else None,
        "all_followed": all(passes.values()) if passes else None,
    }

scored_rows = [score_response(row) for row in response_rows]
print(f"Scored {len(scored_rows)} responses")

# %% [markdown]
# ### <a id="summaries"></a>Summaries
#
# Two tables: `score_summary` (per layout & *n*) and `score_summary_by_rule` (also per rule). Weighted compliance is **pooled** (weight passed ÷ total weight), so a response whose rules barely applied counts for little. The unweighted mean sits beside it.

# %%
# Summaries
import pandas as pd

# One row per (response, rule), to build both summaries from
rule_checks = pd.DataFrame([
    {"layout": s["layout"], "n": s["n"], "rule_id": int(r),
     "weight": s["weights"][r], "passed": s["scores"][r]}
    for s in scored_rows for r in s["scores"]
])
rule_checks["w_pass"] = rule_checks["weight"] * rule_checks["passed"]
responses_df = pd.DataFrame(scored_rows)

# Per (layout, n): weighted compliance is pooled (all weight that passed / all weight), so responses
# whose rules barely applied count for little; the plain mean is beside it for comparison
pooled = rule_checks.groupby(["layout", "n"])[["w_pass", "weight"]].sum()
score_summary = pd.DataFrame({
    "responses": responses_df.groupby(["layout", "n"]).size(),
    "weighted_compliance": pooled["w_pass"] / pooled["weight"].where(pooled["weight"] > 0),
    "compliance": responses_df.groupby(["layout", "n"])["compliance"].mean(),
    "all_followed": responses_df.groupby(["layout", "n"])["all_followed"].mean(),
    "total_weight": pooled["weight"],
    "truncated": responses_df.groupby(["layout", "n"])["truncated"].apply(lambda t: int(t.fillna(False).astype(bool).sum())),
}).reset_index()

# Per (layout, n, rule): same idea, for each rule on its own
by_rule = rule_checks.groupby(["layout", "n", "rule_id"]).agg(
    responses=("passed", "size"), w_pass=("w_pass", "sum"),
    total_weight=("weight", "sum"), compliance=("passed", "mean")).reset_index()
by_rule["weighted_compliance"] = by_rule["w_pass"] / by_rule["total_weight"].where(by_rule["total_weight"] > 0)
by_rule.insert(3, "rule", by_rule["rule_id"].map(lambda r: RULES[r].name))
by_rule.insert(4, "type", by_rule["rule_id"].map(lambda r: RULES[r].rule_type))
score_summary_by_rule = by_rule[["layout", "n", "rule_id", "rule", "type", "responses",
                                 "weighted_compliance", "compliance", "total_weight"]]

# %% [markdown]
# ### <a id="compliance-by-layout-n"></a>Compliance by Layout & *n*
#
# A first look at `score_summary`; the analysis follows.

# %%
# Compliance by layout & n
score_summary.set_index(["layout", "n"]).round(3)

# %% [markdown]
# ## <a id="analyzing-compliance"></a>**Analyzing Compliance**
#
# <sub>[↑ Contents](#contents)</sub>
#
# The main subject is the **compliance curve** *C(n)*: how well the model follows its rules as the number of rules *n* grows. It can rise or fall, & everything below measures change in either direction, so the same workflow applies to any model.
#
# **Sections**
# 1. **Data checks:** counts, truncation & near-empty responses
# 2. **The compliance curve:** *C(n)* per layout, single-rule responses, the change from a single rule, a fitted curve & a test for a sudden change of slope (a "knee")
# 3. **Comparing layouts:** rules before the task, after it, or in the system prompt
# 4. **What drives non-compliance:** rule type, position, conflict w/ the model's habits, global vs local rules & word choice vs formatting
#
# **Measures**
# - *c_k*: 1 if rule *k* passed on a response, 0 if not
# - *C(n)*, **weighted** (main measure): checks weighted by applicability, pooled as weight passed ÷ total weight
# - *C(n)*, **unweighted:** share of a response's rules followed, averaged over responses
# - **All followed:** share of responses that followed every rule
# - **Change from a single rule:** *C(n) − C(1)*, positive = better than one rule alone (*directional isolation gap*)
#
# **Conventions**
# - Results that combine several *n* are worked out at each *n* & then averaged, so every *n* counts equally
# - Intervals are 95% bootstrap intervals that resample **whole rule lists**, since the 30 responses sharing a list aren't independent
#
# **Not covered:** whether a failed rule was overlooked or noticed & overridden, which would need follow-up prompts.

# %% [markdown]
# ### <a id="settings-3"></a>Settings
#
# The baseline layout for comparisons, the number of bootstrap resamples, and the word count below which a response counts as near-empty.

# %%
# Analysis settings
# Layout the others get compared against in sections 3 & 4
BASELINE = "rules_first"

# Bootstrap resamples for every 95% interval
N_BOOT = 2000

# Responses w/ fewer words than this count as degenerate (empty or near-empty)
DEGENERATE_WORDS = 10

# %% [markdown]
# ### <a id="chart-style"></a>Chart Style
#
# Shared colors & settings; each layout keeps the same color & marker in every chart.

# %%
# Chart style & shared imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from IPython.display import display, Markdown

# Fixed random generator, so the bootstrap intervals come out the same on every run
RNG = np.random.default_rng(0)

# Series colors, markers & line styles, handed out to layouts in order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINESTYLES = ["-", "--", "-.", ":", "-", "--"]

# Text, axis & background colors
INK, INK2, MUTED, GRID, SURFACE = "#1f1f1e", "#5c5b56", "#8a8984", "#e6e5e0", "#fcfcfb"

# Blue scale for heatmaps (light = low compliance, dark = high); blank cells show as background
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
SEQ.set_bad(SURFACE)

# Red-gray-blue scale for difference heatmaps (red = worse, blue = better)
DIVERGING = LinearSegmentedColormap.from_list(
    "red_gray_blue", ["#a32a2a", "#e34948", "#f2a3a2", "#f0efec", "#9ec5f4", "#2a78d6", "#184f95"])
DIVERGING.set_bad(SURFACE)

# Colors & markers for the two rule types
TYPE_STYLE = {"prohibitive": {"color": "#6250d6", "marker": "s", "ls": "-"},
              "prescriptive": {"color": "#eda100", "marker": "o", "ls": "--"}}

# General chart settings
plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
})

# %% [markdown]
# ### <a id="building-the-analysis-tables"></a>Building the Analysis Tables
#
# Two tables every chart draws from:
#
# - `resp`: one row per response (layout, seed, *n*, task, scores, word count)
# - `rl`: one row per rule check (rule, type, weight, pass or fail, position in the list)

# %%
# Building the analysis tables
# One row per response; wp & ws are the weight that passed & the total weight, used for pooling
resp = pd.DataFrame(scored_rows)
resp["task_id"] = resp["task_id"].astype(str)
resp["truncated"] = resp["truncated"].fillna(False).astype(bool)
resp["compliance"] = pd.to_numeric(resp["compliance"], errors="coerce")
resp["all_followed"] = pd.to_numeric(resp["all_followed"], errors="coerce")
resp["ws"] = resp["weight_sum"]
resp["wcomp"] = pd.to_numeric(resp["weighted_compliance"], errors="coerce")
resp["wp"] = (resp["wcomp"] * resp["ws"]).fillna(0)

# Word count of each response's output, from the loaded results
words = {r["custom_id"]: len(r["output"].split()) for r in response_rows}
resp["words"] = resp["custom_id"].map(words)

# One row per rule check, w/ the rule's position in its prompt's list
# (position: 0 = first rule, 1 = last; idx_start / idx_end: its number counted from the start / end)
check_rows = []
for s in scored_rows:
    ids = s["active_rule_ids"]
    k = len(ids)
    for i, rid in enumerate(ids):
        check_rows.append({
            "custom_id": s["custom_id"], "layout": s["layout"], "seed": s["seed"], "n": s["n"],
            "task_id": str(s["task_id"]), "rule_id": int(rid),
            "rule": RULES[rid].name, "type": RULES[rid].rule_type,
            "position": i / (k - 1) if k > 1 else 0.0, "idx_start": i + 1, "idx_end": k - i,
            "weight": s["weights"][str(rid)], "passed": bool(s["scores"][str(rid)]),
        })
rl = pd.DataFrame(check_rows)
rl["wpass"] = rl["weight"] * rl["passed"]
rl["label"] = rl["rule_id"].astype(str) + "  " + rl["rule"]

# Layout order (known layouts first, any others after) & a fixed style for each
preferred = ["rules_first", "task_first", "system"]
LAYOUTS = [l for l in preferred if l in set(resp.layout)] + sorted(set(resp.layout) - set(preferred))
if len(LAYOUTS) > len(SERIES):
    raise ValueError(f"{len(LAYOUTS)} layouts but only {len(SERIES)} colors; compare fewer layouts at once")
STYLE = {l: {"color": SERIES[i], "marker": MARKERS[i], "ls": LINESTYLES[i]} for i, l in enumerate(LAYOUTS)}
if BASELINE not in LAYOUTS:
    BASELINE = LAYOUTS[0]
OTHERS = [l for l in LAYOUTS if l != BASELINE]

# Rule counts & rule types present in the data
NS = sorted(resp["n"].unique())
TYPES = [t for t in ["prohibitive", "prescriptive"] if t in set(rl.type)]
display(Markdown(f"**{len(resp)} responses**, layouts: {', '.join(LAYOUTS)}; rule counts: {', '.join(map(str, NS))}; "
                 f"baseline for comparisons: `{BASELINE}`"))


# %% [markdown]
# ### <a id="helper-functions"></a>Helper Functions
#
# Bootstrap intervals, pooled compliance per group, the curve fits, and plotting helpers. Nothing is shown here.

# %%
# Helper functions
# Bootstrap draws across seeds: sums num & den within each rule list (seed), then resamples whole
# rule lists, so the responses that share a list stay together. Returns (point estimate, draws)
def seed_draws(df, num, den, n_boot=N_BOOT):
    by_seed = df.groupby("seed")[[num, den]].sum()
    nums, dens = by_seed[num].to_numpy(float), by_seed[den].to_numpy(float)
    if len(nums) == 0 or dens.sum() == 0:
        return np.nan, np.full(n_boot, np.nan)
    idx = RNG.integers(0, len(nums), (n_boot, len(nums)))
    num_b, den_b = nums[idx].sum(1), dens[idx].sum(1)
    draws = np.where(den_b > 0, num_b / np.where(den_b > 0, den_b, 1), np.nan)
    return nums.sum() / dens.sum(), draws


# 95% interval from bootstrap draws
def ci(draws):
    if np.all(np.isnan(draws)):
        return np.nan, np.nan
    return np.nanpercentile(draws, 2.5), np.nanpercentile(draws, 97.5)


# Pooled weighted compliance sum(wp) / sum(ws) at one n, w/ a 95% interval across seeds
def boot_pooled(df, num="wp", den="ws"):
    point, draws = seed_draws(df, num, den)
    return (point, *ci(draws))


# Mean of a column at one n (missing values dropped), w/ a 95% interval across seeds
def boot_mean(df, col):
    tmp = df.assign(_val=df[col].fillna(0), _count=df[col].notna().astype(float))
    point, draws = seed_draws(tmp, "_val", "_count")
    return (point, *ci(draws))


# Weighted compliance averaged over n (every n counts equally), w/ a 95% interval across seeds
# (rule lists are resampled within each n)
def boot_n_avg(df, num="wp", den="ws"):
    results = [seed_draws(g, num, den) for _, g in df.groupby("n")]
    results = [(p, d) for p, d in results if np.isfinite(p)]
    if not results:
        return np.nan, np.nan, np.nan
    point = float(np.mean([p for p, _ in results]))
    return (point, *ci(np.nanmean(np.vstack([d for _, d in results]), axis=0)))


# Mean of a column averaged over n (every n counts equally), w/ a 95% interval across seeds
def boot_mean_n_avg(df, col):
    tmp = df.assign(_val=df[col].fillna(0), _count=df[col].notna().astype(float))
    return boot_n_avg(tmp, "_val", "_count")


# Pooled weighted compliance sum(num) / sum(den) for each group (NaN where the weight is 0)
def pooled_by(df, keys, num="wpass", den="weight"):
    s = df.groupby(keys, observed=True)[[num, den]].sum()
    return s[num] / s[den].where(s[den] > 0)


# Same as pooled_by, but worked out at each n first & then averaged, so every n counts equally
def n_avg_by(df, keys, num="wpass", den="weight"):
    keys = [keys] if isinstance(keys, str) else list(keys)
    return pooled_by(df, keys + ["n"], num, den).groupby(level=keys, observed=True).mean()


# Plateau fit c(n) = A - B * e^(-k*n): a curve that levels off at A as rules are added, rising if B > 0
# & falling if B < 0. Least squares, w/ k found by a grid search (A & B are exact for each k).
# Returns the plateau A, B, the rate k per added rule, & the plain linear slope
def fit_plateau(n, c):
    n, c = np.asarray(n, float), np.asarray(c, float)
    best = None
    for k in np.geomspace(1e-3, 3, 600):
        X = np.column_stack([np.ones_like(n), -np.exp(-k * n)])
        coef, *_ = np.linalg.lstsq(X, c, rcond=None)
        sse = float(((X @ coef - c) ** 2).sum())
        if best is None or sse < best[3]:
            best = (coef[0], coef[1], k, sse)
    slope_lin = np.polyfit(n, c, 1)[0]
    return best[0], best[1], best[2], slope_lin


# True when the fit found a real plateau (k at the bottom of its grid means the best fit is a straight
# line that never levels off, so A isn't a meaningful plateau)
def has_plateau(k):
    return k > 1.5e-3


# Values of the plateau curve at n
def plateau_curve(n, A, B, k):
    return A - B * np.exp(-k * np.asarray(n, float))


# Broken-line fit: two straight segments joined at a breakpoint b, tried at every interior n
# (at least 3 points on each side). Returns (b, slope before, slope after, SSE), or None if too few points
def fit_knee(n, c):
    n, c = np.asarray(n, float), np.asarray(c, float)
    best = None
    for b in n[2:-2]:
        X = np.column_stack([np.ones_like(n), np.minimum(n - b, 0), np.maximum(n - b, 0)])
        coef, *_ = np.linalg.lstsq(X, c, rcond=None)
        sse = float(((X @ coef - c) ** 2).sum())
        if best is None or sse < best[3]:
            best = (b, coef[1], coef[2], sse)
    return best


# Akaike information criterion for a least-squares fit w/ k parameters (lower = better trade-off
# between fit & complexity; a difference of more than ~2 is meaningful)
def aic(sse, n_points, k):
    return n_points * np.log(max(sse, 1e-12) / n_points) + 2 * k


# One layout's table by n: weighted compliance w/ its interval, plus the unweighted & all-followed measures
def curve_table(df):
    out = []
    for n, g in df.groupby("n"):
        point, lo, hi = boot_pooled(g)
        out.append({"n": n, "responses": len(g), "weighted": point, "ci_low": lo, "ci_high": hi,
                    "unweighted": g.compliance.mean(), "all_followed": g.all_followed.mean(),
                    "truncated": int(g.truncated.sum())})
    return pd.DataFrame(out)


# Labels each line at its right end, nudging labels apart so they don't overlap
# ends: list of (text, x, y)
def direct_labels(ax, ends, min_gap=0.045):
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    placed = []
    for text, x, y in sorted(ends, key=lambda e: e[2]):
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(text, xy=(x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", ha="left", color=INK, fontsize=9)


# Labels a dot & its interval: the estimate above the dot, the interval's lower & upper bounds at its ends
def label_interval(ax, est, lo, hi, y, fmt="{:.1%}"):
    ax.annotate(fmt.format(est), (est, y), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                color=INK, fontsize=8)
    ax.annotate(fmt.format(lo), (lo, y), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                color=INK2, fontsize=7)
    ax.annotate(fmt.format(hi), (hi, y), xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                color=INK2, fontsize=7)


# Standard x axis (the rule counts) & a 0-100% y axis
def style_n_axis(ax, ylabel="Weighted compliance", pct=True, ylim=(0, 1.02)):
    ax.set_xticks(NS)
    ax.set_xlabel("Number of rules in the prompt (n)")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.margins(x=0.02)


# One line in a layout's style, w/ an optional shaded interval band
def plot_line(ax, x, y, layout, label=None, band=None, ls=None, alpha=1.0):
    st = STYLE[layout]
    ax.plot(x, y, color=st["color"], marker=st["marker"], ls=ls or st["ls"], lw=2,
            mec=SURFACE, mew=1.5, label=label or layout, alpha=alpha, zorder=3)
    if band is not None:
        ax.fill_between(x, band[0], band[1], color=st["color"], alpha=0.14, lw=0, zorder=1)


# Side-by-side heatmaps on one shared color scale; mats: list of DataFrames (rows x columns)
def heat_panels(mats, titles, cmap, vmin, vmax, cbar_label, xlabel, ylabel=None, suptitle=None,
                annotate=True, fmt="{:.2f}", diverging=False, panel_w=4.2, row_h=0.42):
    n_rows = max(len(m) for m in mats)
    fig, axes = plt.subplots(1, len(mats), figsize=(panel_w * len(mats) + 1.2, row_h * n_rows + 1.8),
                             squeeze=False, sharey=True)
    im = None
    for ax, m, title in zip(axes[0], mats, titles):
        im = ax.imshow(np.ma.masked_invalid(m.values.astype(float)), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(m.shape[1]), [str(c) for c in m.columns], fontsize=8)
        ax.set_yticks(range(m.shape[0]), [str(r) for r in m.index], fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        # Writes each cell's value, in white on dark cells
        if annotate:
            for (i, j), v in np.ndenumerate(m.values.astype(float)):
                if np.isfinite(v):
                    dark = abs(v) > 0.55 * max(abs(vmin), abs(vmax)) if diverging else v > vmin + 0.6 * (vmax - vmin)
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                            color="white" if dark else INK)
    if ylabel:
        axes[0][0].set_ylabel(ylabel)
    for ax in axes[0][1:]:
        ax.tick_params(left=False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label(cbar_label, color=INK2)
    cb.outline.set_visible(False)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, y=1.0, ha="left", va="bottom", fontweight="bold", fontsize=12)
    plt.show()


# Compliance-by-n table for every layout, used throughout
curves = {l: curve_table(resp[resp.layout == l]) for l in LAYOUTS}

# %% [markdown]
# ### <a id="1-data-checks"></a>1. Data Checks
#
# Per layout & *n*: response counts, responses cut off at the output limit, responses w/ no applicable rule (zero weight), and **near-empty** responses, which would pass most bans by saying nothing.

# %%
# Data checks per layout & n
checks = (resp.assign(degenerate=resp.words < DEGENERATE_WORDS)
              .groupby(["layout", "n"])
              .agg(responses=("custom_id", "size"), truncated=("truncated", "sum"),
                   zero_weight=("ws", lambda s: int((s == 0).sum())),
                   degenerate=("degenerate", "sum"), median_words=("words", "median")))
display(checks.unstack("layout").reindex(columns=LAYOUTS, level=1))

n_degenerate = int((resp.words < DEGENERATE_WORDS).sum())
display(Markdown(f"**{n_degenerate} degenerate responses** (under {DEGENERATE_WORDS} words) out of {len(resp)}"))

# %% [markdown]
# ### <a id="2-the-compliance-curve"></a>2. The Compliance Curve
#
# Three charts: *C(n)* per layout; the share of responses that followed **every** rule; and *C(n)* divided by its value at *n* = 1, to compare shapes even where starting points differ.
#
# Per-rule compliance & following **every** rule can move differently: more rules means more chances to miss at least one, even if each rule is followed more reliably.

# %%
# Weighted compliance by n, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for l in LAYOUTS:
    t = curves[l]
    plot_line(ax, t.n, t.weighted, l, band=(t.ci_low, t.ci_high))
style_n_axis(ax)
ax.set_title("Weighted compliance by number of rules, per layout (95% intervals)")
ax.legend(loc="lower right")
direct_labels(ax, [(l, curves[l].n.iloc[-1], curves[l].weighted.iloc[-1]) for l in LAYOUTS])
fig.tight_layout(); plt.show()

# Share of responses that followed every rule, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for l in LAYOUTS:
    t = curves[l]
    plot_line(ax, t.n, t.all_followed, l)
style_n_axis(ax, "Responses following every rule")
ax.set_title("Share of responses that followed all rules")
ax.legend(loc="lower right")
direct_labels(ax, [(l, curves[l].n.iloc[-1], curves[l].all_followed.iloc[-1]) for l in LAYOUTS])
fig.tight_layout(); plt.show()

# Curve shape: each layout's weighted compliance divided by its value at the smallest n
fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.axhline(1.0, color=MUTED, lw=1, zorder=2)
for l in LAYOUTS:
    t = curves[l]
    plot_line(ax, t.n, t.weighted / t.weighted.iloc[0], l)
style_n_axis(ax, f"Compliance relative to n = {NS[0]}", ylim=None)
ax.set_title(f"Curve shape: weighted compliance indexed to n = {NS[0]}")
ax.legend(loc="lower right")
direct_labels(ax, [(l, curves[l].n.iloc[-1], curves[l].weighted.iloc[-1] / curves[l].weighted.iloc[0])
                   for l in LAYOUTS])
fig.tight_layout(); plt.show()

# %% [markdown]
# **A closer look at single-rule responses.** *C(1)* is the baseline every other *n* is compared against, so it's worth checking directly: are single-rule failures real misses, or does something about single-rule responses trip the checkers? This check shows:
#
# 1. Each rule's pass rate alone (*n* = 1) vs in long lists (*n* ≥ 8)
# 2. How single-rule responses differ: length & markdown (headers, bold, bullets)
# 3. A re-check of every single-rule failure

# %%
# Single-rule (n = 1) check: which rules fail on their own, & are the failures real misses?
n1 = NS[0]
outputs = {r["custom_id"]: r["output"] for r in response_rows}
app = rl[rl["weight"] > 0]
one, many = app[app["n"] == n1], app[app["n"] >= 8]

# 1. Each rule's pass rate at n = 1 vs in long lists (applicable checks, all layouts together)
by_rule = pd.DataFrame({
    "checks at n=1": one.groupby("label").size(),
    "failed at n=1": one.groupby("label")["passed"].apply(lambda s: int((~s).sum())),
    "followed at n=1": one.groupby("label")["passed"].mean(),
    "followed at n≥8": many.groupby("label")["passed"].mean(),
}).dropna(subset=["checks at n=1"])
by_rule["difference (points)"] = 100 * (by_rule["followed at n=1"] - by_rule["followed at n≥8"])
by_rule = by_rule.sort_values("failed at n=1", ascending=False)
total_fails = int(by_rule["failed at n=1"].sum())
top5 = by_rule["failed at n=1"].head(5).sum() / max(total_fails, 1)
display(Markdown(f"**{total_fails} failed checks at n = {n1}** out of {len(one)}. The 5 rules w/ the most failures "
                 f"account for **{top5:.0%}** of them; {int((by_rule['failed at n=1'] == 0).sum())} of "
                 f"{len(by_rule)} rules never failed at n = {n1}."))
show = by_rule.head(15).copy()
for c in ["followed at n=1", "followed at n≥8"]:
    show[c] = show[c].map("{:.0%}".format)
show["difference (points)"] = show["difference (points)"].map("{:+.0f}".format)
display(show)

# 2. Length & markdown formatting of the responses at n = 1 vs n >= 8
MARKDOWN_RE = {"headers": re.compile(r"(?m)^\s*#{1,6}\s"), "bold or italic": re.compile(r"\*\*|__|(?<![\w*])\*\w"),
               "bullet points": re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s")}
def response_profile(ids):
    texts = [outputs[c] for c in ids]
    out = {"responses": len(texts), "median words": float(np.median([len(t.split()) for t in texts]))}
    out.update({f"uses {k}": np.mean([bool(p.search(t)) for t in texts]) for k, p in MARKDOWN_RE.items()})
    return out
profile = pd.DataFrame({f"n = {n1}": response_profile(one["custom_id"].unique()),
                        "n ≥ 8": response_profile(many["custom_id"].unique())}).T
for c in [c for c in profile.columns if c.startswith("uses")]:
    profile[c] = profile[c].map("{:.0%}".format)
display(Markdown("**Single-rule responses vs long-list responses**"))
display(profile)
w1 = one.assign(words=one["custom_id"].map(words)).groupby("passed")["words"].median()
display(Markdown(f"At n = {n1}, responses that **failed** their rule have a median of **{w1.get(False, np.nan):.0f} words**; "
                 f"responses that **passed** have **{w1.get(True, np.nan):.0f}**."))

# 3. Re-running every n = 1 failure through its verifier
fails = one[~one["passed"]]
still_fail = sum(not RULES[r].check(outputs[c]) for c, r in zip(fails["custom_id"], fails["rule_id"]))
display(Markdown(f"Re-checking: **{still_fail} of {len(fails)}** n = {n1} failures fail their verifier again"
                 + (" (the scores are consistent)." if still_fail == len(fails) else " (**mismatch: check the scoring**).")))


# %% [markdown]
# **Change from a single rule.** *C(n) − C(1)* per layout, w/ 95% intervals. Above zero means better than one rule on its own.

# %%
# Change from a single rule per layout: C(n) - C(1), weighted & unweighted (the brief's gap(n) w/ the sign flipped)
n_one = NS[0]
gap_iso_rows = []
for l in LAYOUTS:
    lr = resp[resp.layout == l]
    c1, d1 = seed_draws(lr[lr.n == n_one], "wp", "ws")
    u1 = lr[lr.n == n_one].compliance.mean()
    for n in NS:
        # At n = 1 itself the change is 0 by definition, so it reuses the same draws
        cn, dn = (c1, d1) if n == n_one else seed_draws(lr[lr.n == n], "wp", "ws")
        lo, hi = ci(dn - d1)
        gap_iso_rows.append({"layout": l, "n": n, "change_weighted": cn - c1, "ci_low": lo, "ci_high": hi,
                             "change_unweighted": lr[lr.n == n].compliance.mean() - u1})
gap_iso = pd.DataFrame(gap_iso_rows)
if n_one != 1:
    display(Markdown(f"Note: the smallest n in the data is {n_one}, not 1, so this is the change from n = {n_one}."))

# Change from a single rule by n, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.axhline(0, color=MUTED, lw=1, zorder=2)
for l in LAYOUTS:
    t = gap_iso[gap_iso.layout == l]
    plot_line(ax, t.n, t.change_weighted, l, band=(t.ci_low, t.ci_high))
style_n_axis(ax, f"C(n) − C({n_one})", ylim=None)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_title(f"Change in compliance from a single rule (n = {n_one}), 95% intervals")
ax.legend(loc="lower right")
direct_labels(ax, [(l, NS[-1], gap_iso[(gap_iso.layout == l) & (gap_iso.n == NS[-1])].change_weighted.iloc[0])
                   for l in LAYOUTS], min_gap=0.06)
fig.tight_layout(); plt.show()
display(gap_iso.set_index(["layout", "n"]).round(4))

# %% [markdown]
# **Fitted curve.** *C(n)* is fitted as *C(n) = A − B · e^(−k·n)*: a curve that approaches a **plateau** *A* and levels off. It can rise or fall, so it doesn't assume a direction, unlike a plain exponential decay, which can only fall.
#
# - *plateau*: where the curve settles; *fitted at n = 1*: where it starts
# - *rules to 90% of the way*: added rules needed to close 90% of the distance from start to plateau
# - *R²*: how well the curve fits (1 = perfectly)

# %%
# Fitted plateau curve, per layout
fits = []
for l in LAYOUTS:
    t = curves[l].dropna(subset=["weighted"])
    A, B, k, slope_lin = fit_plateau(t.n, t.weighted)
    pred = plateau_curve(t.n, A, B, k)
    r2 = 1 - ((t.weighted - pred) ** 2).sum() / ((t.weighted - t.weighted.mean()) ** 2).sum()
    fits.append({"layout": l, "plateau": A if has_plateau(k) else np.nan, "fitted at n=1": plateau_curve(1, A, B, k),
                 "A": A, "B": B, "k per rule": k,
                 "rules to 90% of the way": np.log(10) / k if has_plateau(k) else np.nan,
                 "linear slope per rule": slope_lin, "R²": r2})
fits = pd.DataFrame(fits).set_index("layout")
display(fits.drop(columns=["A", "B"]).round(4))
if fits["plateau"].isna().any():
    display(Markdown("A blank plateau means the best-fitting curve is a straight line that doesn't level off within "
                     "any reasonable number of rules, so there's no plateau to report for that layout."))

# Observed points w/ the fitted curves drawn through them
fig, ax = plt.subplots(figsize=(8.5, 4.5))
grid_n = np.linspace(NS[0], NS[-1], 200)
for l in LAYOUTS:
    st = STYLE[l]
    t = curves[l]
    ax.scatter(t.n, t.weighted, color=st["color"], marker=st["marker"], s=50, edgecolor=SURFACE,
               linewidth=1.5, zorder=3, label=f"{l} observed")
    r = fits.loc[l]
    ax.plot(grid_n, plateau_curve(grid_n, r["A"], r["B"], r["k per rule"]), color=st["color"], ls=st["ls"],
            lw=1.5, zorder=2)
style_n_axis(ax)
ax.set_title("Observed weighted compliance and fitted plateau curves")
ax.legend(loc="lower right")
fig.tight_layout(); plt.show()

# %% [markdown]
# **Is there a knee?** A knee is a sudden change of slope. Each curve is also fitted as two straight lines joined at a breakpoint. The broken line wins only if it fits clearly better after paying for its extra parameter (**AIC** lower by more than 2; AIC rewards fit but penalizes extra parameters).

# %%
# Smooth (plateau) vs broken-line fit of weighted C(n), per layout
knees = []
for l in LAYOUTS:
    t = curves[l].dropna(subset=["weighted"])
    A, B, k, _ = fit_plateau(t.n, t.weighted)
    sse_smooth = float(((plateau_curve(t.n, A, B, k) - t.weighted) ** 2).sum())
    knee = fit_knee(t.n, t.weighted)
    if knee is None:
        continue
    b, s1, s2, sse_knee = knee
    d_aic = aic(sse_smooth, len(t), 3) - aic(sse_knee, len(t), 4)
    knees.append({"layout": l, "breakpoint n": b, "slope before": s1, "slope after": s2,
                  "SSE plateau curve": sse_smooth, "SSE broken line": sse_knee,
                  "AIC advantage of broken line": d_aic, "knee?": "yes" if d_aic > 2 else "no"})
knees = pd.DataFrame(knees).set_index("layout")
display(knees.round(5))

# Observed points w/ the best broken-line fit, one panel per layout
fig, axes = plt.subplots(1, len(LAYOUTS), figsize=(4.6 * len(LAYOUTS), 4.0), sharey=True, squeeze=False)
for ax, l in zip(axes[0], LAYOUTS):
    st, t = STYLE[l], curves[l]
    ax.scatter(t.n, t.weighted, color=st["color"], marker=st["marker"], s=45, edgecolor=SURFACE, zorder=3)
    if l in knees.index:
        r = knees.loc[l]
        X = np.column_stack([np.ones(len(t)), np.minimum(t.n - r["breakpoint n"], 0), np.maximum(t.n - r["breakpoint n"], 0)])
        coef, *_ = np.linalg.lstsq(X, t.weighted.to_numpy(float), rcond=None)
        ax.plot(t.n, X @ coef, color=st["color"], ls=st["ls"], lw=1.5, zorder=2)
        ax.axvline(r["breakpoint n"], color=MUTED, lw=1, ls=":")
        ax.set_title(f"{l}: break at n = {r['breakpoint n']:.0f} ({r['knee?']})", fontsize=11)
    style_n_axis(ax, "Weighted compliance" if l == LAYOUTS[0] else "")
fig.tight_layout(); plt.show()

# %% [markdown]
# ### <a id="3-comparing-layouts"></a>3. Comparing Layouts
#
# Same rules, same tasks; only the placement differs. First each layout on its own, then side by side: overall, as matched pairs, per rule, and at every *n*.

# %% [markdown]
# #### <a id="3a-each-layout-on-its-own"></a>3a. Each Layout on Its Own
#
# Per layout: the three measures by *n*, the curve, a heatmap of each rule at each *n* (worst at the top), and compliance per task. A blank heatmap cell means that rule never applied to the tasks it was paired w/.

# %%
# Each layout on its own
for layout in LAYOUTS:
    display(Markdown(f"#### Layout: `{layout}`"))
    t = curves[layout]
    display(t.set_index("n").round(3))

    # Curve: the three measures on one 0-100% axis
    fig, ax = plt.subplots(figsize=(8, 4.2))
    plot_line(ax, t.n, t.weighted, layout, label="weighted", band=(t.ci_low, t.ci_high), ls="-")
    plot_line(ax, t.n, t.unweighted, layout, label="unweighted", ls="--", alpha=0.85)
    plot_line(ax, t.n, t.all_followed, layout, label="all rules followed", ls=":", alpha=0.85)
    style_n_axis(ax, "Compliance")
    ax.set_title(f"{layout}: compliance by number of rules")
    ax.legend(loc="lower left")
    direct_labels(ax, [("weighted", t.n.iloc[-1], t.weighted.iloc[-1]),
                       ("unweighted", t.n.iloc[-1], t.unweighted.iloc[-1]),
                       ("all followed", t.n.iloc[-1], t.all_followed.iloc[-1])])
    fig.tight_layout(); plt.show()

    # Heatmap: rule x n, sorted so the worst rules overall are at the top
    sub = rl[rl.layout == layout]
    cell = pooled_by(sub, ["label", "n"]).unstack("n").reindex(columns=NS)
    cell = cell.reindex(n_avg_by(sub, "label").sort_values().index)
    heat_panels([cell], [f"{layout}: weighted compliance per rule (worst at top)"], SEQ, 0, 1,
                "Weighted compliance", xlabel="Number of rules in the prompt (n)", panel_w=7.3, row_h=0.3)

    # Table: weighted compliance by task & n
    lr = resp[resp.layout == layout]
    by_task = pooled_by(lr, ["task_id", "n"], "wp", "ws").unstack("n").reindex(columns=NS)
    by_task["avg over n"] = by_task[NS].mean(axis=1)
    display(Markdown(f"**{layout}: weighted compliance by task and n**"))
    display(by_task.round(3))

# %% [markdown]
# #### <a id="3b-overall"></a>3b. Overall
#
# Each layout averaged over *n*, w/ 95% intervals. Charts show each estimate above its dot & the interval's lower & upper bounds at the ends of its line.

# %%
# Overall weighted compliance per layout, averaged over n
overall = []
for l in LAYOUTS:
    g = resp[resp.layout == l]
    p, lo, hi = boot_n_avg(g)
    overall.append({"layout": l, "weighted": p, "ci_low": lo, "ci_high": hi,
                    "unweighted": g.groupby("n").compliance.mean().mean(),
                    "all_followed": g.groupby("n").all_followed.mean().mean(), "responses": len(g)})
overall = pd.DataFrame(overall).set_index("layout")
display(overall.round(4))

# Dot & interval per layout
fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(LAYOUTS) + 1.2))
for i, l in enumerate(LAYOUTS):
    st = STYLE[l]
    r = overall.loc[l]
    ax.plot([r.ci_low, r.ci_high], [i, i], color=st["color"], lw=2, solid_capstyle="round")
    ax.scatter([r.weighted], [i], color=st["color"], marker=st["marker"], s=80, edgecolor=SURFACE,
               linewidth=1.5, zorder=3)
    label_interval(ax, r.weighted, r.ci_low, r.ci_high, i)
ax.margins(x=0.15, y=0.25)
ax.set_yticks(range(len(LAYOUTS)), LAYOUTS)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Weighted compliance, averaged over n")
ax.grid(axis="y", visible=False)
ax.set_title("Overall weighted compliance by layout")
fig.tight_layout(); plt.show()

# %% [markdown]
# **Does weighting by applicability matter?** Weighting keeps rules the model would follow anyway from padding compliance. If most rules are broken by default, nearly every check gets full weight & the two measures land close together. The cell below shows how far apart they are here, & whether the best layout changes between them.

# %%
# Weighted minus unweighted compliance, per layout & n
wdiff = pd.DataFrame({l: curves[l].set_index("n").weighted - curves[l].set_index("n").unweighted for l in LAYOUTS})
best_w = pd.DataFrame({l: curves[l].set_index("n").weighted for l in LAYOUTS}).idxmax(axis=1)
best_u = pd.DataFrame({l: curves[l].set_index("n").unweighted for l in LAYOUTS}).idxmax(axis=1)
flips = int((best_w != best_u).sum())
display(Markdown(
    f"Weighting changes compliance by **{100 * wdiff.abs().mean().mean():.1f} points** on average, and by at most "
    f"**{100 * wdiff.abs().max().max():.1f} points** at any layout & n. The best layout at each n is the same under both "
    f"measures at {len(best_w) - flips} of {len(best_w)} values of n"
    + (f" (at the other {flips}, the top layouts are within a fraction of a point of each other)." if flips else ".")))
display((100 * wdiff).round(2).rename_axis(columns="weighted − unweighted (points)"))

# %% [markdown]
# #### <a id="3c-paired-differences-against-the-baseline"></a>3c. Paired Differences Against the Baseline
#
# Every prompt has a twin in each other layout w/ the same rules, order & task. Comparing twins cancels out everything they share, so the difference (layout − baseline) reflects placement alone. Above zero = the layout did better. An interval that excludes zero is a real difference.

# %%
# Paired differences vs the baseline layout
PAIR_KEY = ["seed", "n", "task_id"]
base = resp[resp.layout == BASELINE].set_index(PAIR_KEY)["wcomp"]
diff_rows, paired_overall = [], []
for l in OTHERS:
    # Each twin pair's difference, then the mean difference per n & over all pairs
    d = (resp[resp.layout == l].set_index(PAIR_KEY)["wcomp"] - base).dropna().rename("diff").reset_index()
    for n, g in d.groupby("n"):
        m, lo, hi = boot_mean(g, "diff")
        diff_rows.append({"layout": l, "n": n, "mean_diff": m, "ci_low": lo, "ci_high": hi, "pairs": len(g),
                          "better": int((g["diff"] > 0).sum()), "worse": int((g["diff"] < 0).sum())})
    m, lo, hi = boot_mean_n_avg(d, "diff")
    paired_overall.append({"layout": l, "pairs": len(d), "mean_diff": m, "ci_low": lo, "ci_high": hi})
diffs = pd.DataFrame(diff_rows)
display(Markdown(f"**Averaged over n, each layout minus `{BASELINE}`**"))
display(pd.DataFrame(paired_overall).set_index("layout").round(4))

# Mean paired difference by n
if OTHERS:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.axhline(0, color=MUTED, lw=1, zorder=2)
    ends = []
    for l in OTHERS:
        t = diffs[diffs.layout == l]
        plot_line(ax, t.n, t.mean_diff, l, label=f"{l} − {BASELINE}", band=(t.ci_low, t.ci_high))
        ends.append((l, t.n.iloc[-1], t.mean_diff.iloc[-1]))
    style_n_axis(ax, f"Difference from {BASELINE} (points)", ylim=None)
    ax.set_title(f"Paired difference in weighted compliance vs {BASELINE} (95% intervals)")
    ax.legend(loc="best")
    direct_labels(ax, ends, min_gap=0.06)
    fig.tight_layout(); plt.show()
    display(diffs.set_index(["layout", "n"]).round(4))

# %% [markdown]
# #### <a id="3d-per-rule"></a>3d. Per Rule
#
# Each rule's compliance per layout (averaged over *n*), worst at the top, then the rules that depend most on placement.

# %%
# Per-rule weighted compliance by layout
rule_by_layout = n_avg_by(rl, ["label", "layout"]).unstack("layout").reindex(columns=LAYOUTS).sort_values(BASELINE)
spread = (rule_by_layout.max(axis=1) - rule_by_layout.min(axis=1)).rename("spread")

# Dot plot: a gray bar spanning the layouts, w/ a marker per layout
fig, ax = plt.subplots(figsize=(8.5, 0.28 * len(rule_by_layout) + 1.4))
y = np.arange(len(rule_by_layout))
ax.hlines(y, rule_by_layout.min(axis=1), rule_by_layout.max(axis=1), color=GRID, lw=2, zorder=1)
for l in LAYOUTS:
    st = STYLE[l]
    ax.scatter(rule_by_layout[l], y, color=st["color"], marker=st["marker"], s=45, edgecolor=SURFACE,
               linewidth=1.2, zorder=3, label=l)
ax.set_yticks(y, rule_by_layout.index, fontsize=8)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlim(-0.02, 1.02)
ax.set_xlabel("Weighted compliance, averaged over n")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", ncol=len(LAYOUTS))
ax.set_title(f"Per-rule weighted compliance by layout (sorted by {BASELINE})")
fig.tight_layout(); plt.show()

display(Markdown("**Rules where the layouts differ most**"))
display(rule_by_layout.join(spread).sort_values("spread", ascending=False).head(10).round(3))

# %% [markdown]
# #### <a id="3e-layout-n-at-a-glance"></a>3e. Layout × *n* at a Glance
#
# Every layout at every *n*, the best layout, and the best–worst gap.

# %%
# Every layout's weighted compliance by n, w/ the best layout & the best-worst gap
layout_n_grid = pd.DataFrame({l: curves[l].set_index("n").weighted for l in LAYOUTS}).reindex(NS)
layout_n_grid["best"] = layout_n_grid[LAYOUTS].idxmax(axis=1)
layout_n_grid["gap (best − worst)"] = layout_n_grid[LAYOUTS].max(axis=1) - layout_n_grid[LAYOUTS].min(axis=1)
layout_n_grid.round(3)

# %% [markdown]
# ### <a id="4-what-drives-non-compliance"></a>4. What Drives Non-Compliance
#
# #### <a id="4a-prohibition-vs-prescription"></a>4a. Prohibition vs Prescription
#
# *Prohibitive* rules forbid something ("don't use slashes"); *prescriptive* rules require something ("begin w/ 'Tldr:'"). Do they differ in how often, or how quickly, they're followed?
#
# 1. Overall by type & layout
# 2. Curves by type
# 3. The gap between types by *n*
# 4. Fitted curves by type
# 5. Layout differences within each type
# 6. Per rule, split by type
# 7. Whether the mix of types in a prompt matters

# %%
# Per response & rule type: weight that passed, total weight, rules given & rules passed
rt = (rl.groupby(["custom_id", "layout", "seed", "n", "task_id", "type"], observed=True)
        .agg(wp=("wpass", "sum"), ws=("weight", "sum"), k=("rule_id", "size"), passed=("passed", "sum"))
        .reset_index())
rt["wcomp"] = rt.wp / rt.ws.where(rt.ws > 0)

# Overall compliance by type & layout, averaged over n
type_summary = []
for l in LAYOUTS:
    for t in TYPES:
        g = rt[(rt.layout == l) & (rt.type == t)]
        p, lo, hi = boot_n_avg(g)
        per_n = g.groupby("n")[["passed", "k"]].sum()
        type_summary.append({"layout": l, "type": t, "weighted": p, "ci_low": lo, "ci_high": hi,
                             "unweighted": (per_n.passed / per_n.k).mean() if len(per_n) else np.nan,
                             "rule_checks": int(g.k.sum()),
                             "distinct_rules": rl[(rl.layout == l) & (rl.type == t)].rule_id.nunique()})
type_summary = pd.DataFrame(type_summary)
display(Markdown("**Compliance by rule type and layout, averaged over n**"))
display(type_summary.set_index(["layout", "type"]).round(4))

# Dot & interval per layout, one per type
fig, ax = plt.subplots(figsize=(8, 0.75 * len(LAYOUTS) + 1.4))
offsets = np.linspace(-0.15, 0.15, len(TYPES))
for i, l in enumerate(LAYOUTS):
    for off, t in zip(offsets, TYPES):
        r = type_summary[(type_summary.layout == l) & (type_summary.type == t)].iloc[0]
        st = TYPE_STYLE[t]
        ax.plot([r.ci_low, r.ci_high], [i + off] * 2, color=st["color"], lw=2, solid_capstyle="round")
        ax.scatter([r.weighted], [i + off], color=st["color"], marker=st["marker"], s=70, edgecolor=SURFACE,
                   linewidth=1.5, zorder=3, label=t if i == 0 else None)
        label_interval(ax, r.weighted, r.ci_low, r.ci_high, i + off)
ax.margins(x=0.15, y=0.25)
ax.set_yticks(range(len(LAYOUTS)), LAYOUTS)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Weighted compliance, averaged over n")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", ncol=len(TYPES))
ax.set_title("Weighted compliance by rule type and layout (95% intervals)")
fig.tight_layout(); plt.show()


# %% [markdown]
# **Curves by type.** Per type w/ a line per layout, then per layout w/ a line per type.

# %%
# Weighted compliance by n (w/ interval) for one layout & rule type
def type_curve(layout, rule_type):
    g = rt[(rt.layout == layout) & (rt.type == rule_type)]
    return pd.DataFrame([dict(zip(["n", "p", "lo", "hi"], (n, *boot_pooled(h)))) for n, h in g.groupby("n")])

type_curves = {(l, t): type_curve(l, t) for l in LAYOUTS for t in TYPES}

# One panel per type, a line per layout
fig, axes = plt.subplots(1, len(TYPES), figsize=(5.2 * len(TYPES), 4.3), sharey=True, squeeze=False)
for ax, t in zip(axes[0], TYPES):
    ends = []
    for l in LAYOUTS:
        cur = type_curves[(l, t)]
        plot_line(ax, cur.n, cur.p, l, band=(cur.lo, cur.hi))
        ends.append((l, cur.n.iloc[-1], cur.p.iloc[-1]))
    style_n_axis(ax, "Weighted compliance" if t == TYPES[0] else "")
    ax.set_title(f"{t} rules: by layout")
    direct_labels(ax, ends)
axes[0][0].legend(loc="lower left")
fig.tight_layout(); plt.show()
display(pd.concat({k: v.set_index("n").p for k, v in type_curves.items()}, axis=1)
          .reindex(NS).rename_axis(columns=["layout", "type"]).round(3))

# One panel per layout, a line per type
fig, axes = plt.subplots(1, len(LAYOUTS), figsize=(4.6 * len(LAYOUTS), 4.3), sharey=True, squeeze=False)
for ax, l in zip(axes[0], LAYOUTS):
    ends = []
    for t in TYPES:
        cur, st = type_curves[(l, t)], TYPE_STYLE[t]
        ax.plot(cur.n, cur.p, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, mec=SURFACE, mew=1.5,
                label=t, zorder=3)
        ax.fill_between(cur.n, cur.lo, cur.hi, color=st["color"], alpha=0.14, lw=0)
        ends.append((t, cur.n.iloc[-1], cur.p.iloc[-1]))
    style_n_axis(ax, "Weighted compliance" if l == LAYOUTS[0] else "")
    ax.set_title(f"{l}: by rule type")
    direct_labels(ax, ends)
axes[0][0].legend(loc="lower left")
fig.tight_layout(); plt.show()

# %% [markdown]
# **The gap between types.** Prescriptive minus prohibitive compliance per layout & *n*, w/ 95% intervals. Prompts w/ only one type are left out at that *n*.

# %%
# Prescriptive minus prohibitive compliance, per layout & n
# Weight that passed & total weight per response, split by type
wide = rt.pivot_table(index=["custom_id", "layout", "seed", "n"], columns="type", values=["wp", "ws"],
                      aggfunc="sum").fillna(0)
wide.columns = [f"{v}_{t}" for v, t in wide.columns]
wide = wide.reset_index()
# Only responses w/ weight in both types
wide = wide[(wide.ws_prescriptive > 0) & (wide.ws_prohibitive > 0)]
gap_rows = []
for (l, n), g in wide.groupby(["layout", "n"]):
    # Sums per rule list (seed), then resamples whole rule lists
    s = g.groupby("seed")[["wp_prescriptive", "ws_prescriptive", "wp_prohibitive", "ws_prohibitive"]].sum().to_numpy()
    idx = RNG.integers(0, len(s), (N_BOOT, len(s)))
    b = s[idx].sum(1)
    est = b[:, 0] / b[:, 1] - b[:, 2] / b[:, 3]
    pre, pro = s[:, 0].sum() / s[:, 1].sum(), s[:, 2].sum() / s[:, 3].sum()
    gap_rows.append({"layout": l, "n": n, "responses": len(g), "prescriptive": pre, "prohibitive": pro,
                     "gap": pre - pro, "ci_low": np.percentile(est, 2.5), "ci_high": np.percentile(est, 97.5)})
gaps = pd.DataFrame(gap_rows)

# Gap by n, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.axhline(0, color=MUTED, lw=1, zorder=2)
ends = []
for l in LAYOUTS:
    g = gaps[gaps.layout == l]
    if len(g):
        plot_line(ax, g.n, g.gap, l, band=(g.ci_low, g.ci_high))
        ends.append((l, g.n.iloc[-1], g.gap.iloc[-1]))
style_n_axis(ax, "prescriptive − prohibitive (points)", ylim=None)
ax.set_title("Gap between rule types: prescriptive minus prohibitive (95% intervals)")
ax.legend(loc="best")
direct_labels(ax, ends, min_gap=0.06)
fig.tight_layout(); plt.show()
display(gaps.set_index(["layout", "n"]).round(4))

# %% [markdown]
# **Fitted curves by type.** The section 2 curve, fitted separately for each type & layout. The chart keeps two numbers from each fit: where the curve starts (its fitted value w/ one rule) and where it levels off for large *n* (the plateau). The line between them shows how far, & in which direction, each type moves as rules are added; lines that cross mean the types swap order.

# %%
# Fitted plateau curve, per layout & rule type
type_fits = []
for l in LAYOUTS:
    for t in TYPES:
        cur = pooled_by(rt[(rt.layout == l) & (rt.type == t)], "n", "wp", "ws").dropna()
        if len(cur) < 4:
            continue
        A, B, k, slope_lin = fit_plateau(cur.index, cur.values)
        type_fits.append({"layout": l, "type": t, "fitted at n=1": plateau_curve(1, A, B, k),
                          "plateau": A if has_plateau(k) else np.nan, "k per rule": k,
                          "rules to 90% of the way": np.log(10) / k if has_plateau(k) else np.nan,
                          "linear slope per rule": slope_lin})
type_fits = pd.DataFrame(type_fits)
display(type_fits.set_index(["layout", "type"]).round(4))

# Start (fitted at n = 1) & plateau per layout, one line per type
if len(type_fits):
    fig, axes = plt.subplots(1, len(LAYOUTS), figsize=(4.0 * len(LAYOUTS), 3.8), sharey=True, squeeze=False)
    for ax, l in zip(axes[0], LAYOUTS):
        for t in TYPES:
            r = type_fits[(type_fits.layout == l) & (type_fits.type == t)]
            if len(r) and np.isfinite(r["plateau"].iloc[0]):
                st = TYPE_STYLE[t]
                ys = [r["fitted at n=1"].iloc[0], r["plateau"].iloc[0]]
                ax.plot([0, 1], ys, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, mec=SURFACE,
                        mew=1.5, label=t)
        ax.set_xticks([0, 1], ["start (n = 1)", "plateau"])
        ax.set_xlim(-0.3, 1.3)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(l, fontsize=11)
    axes[0][0].set_ylabel("Fitted weighted compliance")
    axes[0][0].legend(loc="lower right")
    fig.suptitle("Fitted start & plateau by rule type", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(); plt.show()

# %% [markdown]
# **Layout effect within each type.** The paired differences from 3c, split by type: does moving the rules affect one type more?

# %%
# Paired differences vs the baseline layout, within each rule type
PAIR_KEY_TYPE = PAIR_KEY + ["type"]
base_t = rt[rt.layout == BASELINE].set_index(PAIR_KEY_TYPE)["wcomp"]
td_rows, type_paired_overall = [], []
for l in OTHERS:
    d = (rt[rt.layout == l].set_index(PAIR_KEY_TYPE)["wcomp"] - base_t).dropna().rename("diff").reset_index()
    for (t, n), g in d.groupby(["type", "n"]):
        m, lo, hi = boot_mean(g, "diff")
        td_rows.append({"layout": l, "type": t, "n": n, "mean_diff": m, "ci_low": lo, "ci_high": hi, "pairs": len(g)})
    for t, g in d.groupby("type"):
        m, lo, hi = boot_mean_n_avg(g, "diff")
        type_paired_overall.append({"layout": l, "type": t, "pairs": len(g), "mean_diff": m, "ci_low": lo, "ci_high": hi})
tdiffs = pd.DataFrame(td_rows)

if OTHERS:
    display(Markdown(f"**Averaged over n, each layout minus `{BASELINE}`, by rule type**"))
    display(pd.DataFrame(type_paired_overall).set_index(["layout", "type"]).round(4))

    # One panel per type, a line per (layout − baseline)
    fig, axes = plt.subplots(1, len(TYPES), figsize=(5.2 * len(TYPES), 4.3), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], TYPES):
        ax.axhline(0, color=MUTED, lw=1, zorder=2)
        ends = []
        for l in OTHERS:
            g = tdiffs[(tdiffs.layout == l) & (tdiffs.type == t)]
            if len(g):
                plot_line(ax, g.n, g.mean_diff, l, label=f"{l} − {BASELINE}", band=(g.ci_low, g.ci_high))
                ends.append((l, g.n.iloc[-1], g.mean_diff.iloc[-1]))
        style_n_axis(ax, f"Difference from {BASELINE}" if t == TYPES[0] else "", ylim=None)
        ax.set_title(f"{t} rules: layout vs {BASELINE}")
        direct_labels(ax, ends, min_gap=0.06)
    axes[0][0].legend(loc="lower left")
    fig.tight_layout(); plt.show()

# %% [markdown]
# **Per rule, split by type.** Each rule per layout, worst at the top within each type.

# %%
# Per-rule weighted compliance by layout, one panel per type
rule_by_type = {t: n_avg_by(rl[rl.type == t], ["label", "layout"]).unstack("layout").reindex(columns=LAYOUTS)
                   .sort_values(BASELINE) for t in TYPES}
tallest = max(len(v) for v in rule_by_type.values())
fig, axes = plt.subplots(1, len(TYPES), figsize=(6.2 * len(TYPES), 0.3 * tallest + 1.6), squeeze=False)
for ax, t in zip(axes[0], TYPES):
    pr = rule_by_type[t]
    y = np.arange(len(pr))
    ax.hlines(y, pr.min(axis=1), pr.max(axis=1), color=GRID, lw=2, zorder=1)
    for l in LAYOUTS:
        st = STYLE[l]
        ax.scatter(pr[l], y, color=st["color"], marker=st["marker"], s=45, edgecolor=SURFACE,
                   linewidth=1.2, zorder=3, label=l)
    ax.set_yticks(y, pr.index, fontsize=8)
    ax.set_ylim(tallest - 0.5, -0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Weighted compliance, averaged over n")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{t} rules ({len(pr)})")
axes[0][-1].legend(loc="lower right", ncol=len(LAYOUTS))
fig.tight_layout(); plt.show()
for t in TYPES:
    display(Markdown(f"**{t} rules**"))
    display(rule_by_type[t].round(3))

# %% [markdown]
# **Mix of types in the prompt** (*n* ≥ 8): does compliance on each type change w/ the share of prescriptive rules in the prompt? The design doesn't control the mix, so the bins also differ in which rules they hold: a hint, not a result.

# %%
# Compliance on each type by the prompt's share of prescriptive rules (n >= 8)
mix = rl[rl.n >= 8].copy()
share = mix.groupby("custom_id")["type"].apply(lambda s: (s == "prescriptive").mean()).rename("share_prescriptive")
mix = mix.join(share, on="custom_id")
mix_bins = [0, 0.35, 0.5, 0.65, 1.0001]
mix_labels = ["< 35%", "35-50%", "50-65%", "≥ 65%"]
mix["mix"] = pd.cut(mix.share_prescriptive, bins=mix_bins, labels=mix_labels, right=False, include_lowest=True)
mix_tab = n_avg_by(mix, ["type", "mix", "layout"]).unstack("layout").reindex(columns=LAYOUTS)
mix_counts = mix.drop_duplicates("custom_id").groupby(["mix", "layout"], observed=True).size().unstack("layout")

# One panel per type, a line per layout across the mix bins
fig, axes = plt.subplots(1, len(TYPES), figsize=(5.2 * len(TYPES), 4.2), sharey=True, squeeze=False)
for ax, t in zip(axes[0], TYPES):
    if t not in mix_tab.index.get_level_values(0):
        continue
    tab = mix_tab.loc[t].reindex(mix_labels)
    x = np.arange(len(tab))
    for l in LAYOUTS:
        plot_line(ax, x, tab[l].values, l)
    ax.set_xticks(x, mix_labels)
    ax.set_xlabel("Share of the prompt's rules that are prescriptive")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.02)
    if t == TYPES[0]:
        ax.set_ylabel("Weighted compliance")
    ax.set_title(f"{t} rules by prompt mix (n ≥ 8)")
axes[0][0].legend(loc="lower left")
fig.tight_layout(); plt.show()
display(mix_tab.round(3))
display(Markdown("**Prompts per mix bin**"))
display(mix_counts)

# %% [markdown]
# #### <a id="4b-position-in-the-list"></a>4b. Position in the List
#
# Does a rule's place in the list matter (a dip in the middle, or an advantage at the start or end)?
#
# - **Relative position:** 0 = first, 1 = last, in five bins (comparable across *n*)
# - **Absolute position:** 1st, 2nd, … counted from each end
#
# Order within each list is random, so position isn't tied to any particular rule. A line chart (*n* ≥ 8) comes first, then heatmaps.

# %%
# Weighted compliance by relative position in the list (n >= 8)
pos_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
pos_labels = ["first 20%", "20-40%", "40-60%", "60-80%", "last 20%"]
rl["pos_bin"] = pd.cut(rl.position, bins=pos_bins, labels=pos_labels, right=False, include_lowest=True)
pos_tab = n_avg_by(rl[rl.n >= 8], ["pos_bin", "layout"]).unstack("layout").reindex(index=pos_labels, columns=LAYOUTS)

fig, ax = plt.subplots(figsize=(8.5, 4.3))
x = np.arange(len(pos_tab))
for l in LAYOUTS:
    plot_line(ax, x, pos_tab[l].values, l)
ax.set_xticks(x, pos_labels)
ax.set_xlabel("Relative position of the rule in its prompt's list")
ax.set_ylabel("Weighted compliance")
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylim(0, 1.02)
ax.set_title("Weighted compliance by rule position (n ≥ 8)")
ax.legend(loc="lower left")
direct_labels(ax, [(l, x[-1], pos_tab[l].iloc[-1]) for l in LAYOUTS])
fig.tight_layout(); plt.show()
display(pos_tab.round(3))

# %% [markdown]
# **Heatmap: relative position × *n*, per layout.** Small *n* only fills some bins.

# %%
# Relative position x n, one panel per layout
pos_mats = {l: pooled_by(rl[rl.layout == l], ["pos_bin", "n"]).unstack("n").reindex(index=pos_labels, columns=NS)
            for l in LAYOUTS}
heat_panels([pos_mats[l] for l in LAYOUTS], LAYOUTS, SEQ, 0, 1, "Weighted compliance",
            xlabel="Number of rules (n)", ylabel="Relative position in list",
            suptitle="Weighted compliance by relative position and n")
for l in LAYOUTS:
    display(Markdown(f"**{l}**")); display(pos_mats[l].round(3))

# %% [markdown]
# **Heatmap: difference from the baseline layout.** Blue = better than the baseline, red = worse, gray = about the same.

# %%
# Each layout's position x n heatmap minus the baseline's
if OTHERS:
    diff_mats = [pos_mats[l] - pos_mats[BASELINE] for l in OTHERS]
    # Symmetric color scale, rounded up to the next 5 points (at least ±10)
    lim = max(0.1, np.nanmax([np.nanmax(np.abs(m.values)) for m in diff_mats]))
    lim = float(np.ceil(lim * 20) / 20)
    heat_panels(diff_mats, [f"{l} − {BASELINE}" for l in OTHERS], DIVERGING, -lim, lim,
                f"Difference from {BASELINE}", xlabel="Number of rules (n)", ylabel="Relative position in list",
                suptitle=f"Position × n: difference in weighted compliance vs {BASELINE}",
                fmt="{:+.2f}", diverging=True)

# %% [markdown]
# **Heatmap: absolute position,** counted from the start and from the end. An advantage for early or late rules would show as a strong top row. The table compares the first three, the middle, & the last three.

# %%
# Absolute position x n, counted from each end, one panel per layout
for direction, col, label in [("start", "idx_start", "Position from the start (1 = first rule)"),
                              ("end", "idx_end", "Position from the end (1 = last rule)")]:
    mats = [pooled_by(rl[rl.layout == l], [col, "n"]).unstack("n").reindex(index=range(1, max(NS) + 1), columns=NS)
            for l in LAYOUTS]
    heat_panels(mats, LAYOUTS, SEQ, 0, 1, "Weighted compliance", xlabel="Number of rules (n)", ylabel=label,
                suptitle=f"Weighted compliance by absolute position, counted from the {direction}",
                annotate=False, row_h=0.2)

# First three rules vs the middle vs the last three (n >= 8)
edge = []
for l in LAYOUTS:
    sub = rl[(rl.layout == l) & (rl.n >= 8)]
    edge.append({"layout": l,
                 "first 3 rules": n_avg_by(sub[sub.idx_start <= 3], "layout").iloc[0],
                 "middle": n_avg_by(sub[(sub.idx_start > 3) & (sub.idx_end > 3)], "layout").iloc[0],
                 "last 3 rules": n_avg_by(sub[sub.idx_end <= 3], "layout").iloc[0]})
display(Markdown("**First three, middle and last three rules (n ≥ 8, averaged over n)**"))
display(pd.DataFrame(edge).set_index("layout").round(3))

# %% [markdown]
# **Heatmap: position × type, per layout** (*n* ≥ 8): does placement matter more for one type?

# %%
# Relative position x rule type, one panel per layout (n >= 8)
pt_mats = [n_avg_by(rl[(rl.layout == l) & (rl.n >= 8)], ["type", "pos_bin"]).unstack("pos_bin")
             .reindex(index=TYPES, columns=pos_labels) for l in LAYOUTS]
heat_panels(pt_mats, LAYOUTS, SEQ, 0, 1, "Weighted compliance", xlabel="Relative position in list",
            ylabel="Rule type", suptitle="Weighted compliance by position and rule type (n ≥ 8)",
            panel_w=5.0, row_h=0.6)
for l, m in zip(LAYOUTS, pt_mats):
    display(Markdown(f"**{l}**")); display(m.round(3))

# %% [markdown]
# #### <a id="4c-conflict-w-the-model-s-habits"></a>4c. Conflict w/ the Model's Habits
#
# A rule that fights the model's default behavior should be harder to follow. Each rule's **base applicability rate** measures that conflict: the share of rule-less responses that broke it, averaged over tasks. A negative **Spearman** correlation (a correlation of ranks, so no straight line is assumed & a few extreme rules can't dominate) means rules in more conflict are followed less.

# %%
# Base applicability rate per rule: share of task-only responses that broke it, averaged over tasks
prior_conflict = agg[task_cols].mean(axis=1).rename("applicability_rate")
prior_conflict.index = prior_conflict.index.astype(int)

# Each rule's compliance by layout (averaged over n), next to its applicability rate
prior_tab = n_avg_by(rl, ["rule_id", "layout"]).unstack("layout").reindex(columns=LAYOUTS).join(prior_conflict)
prior_tab.insert(0, "rule", [RULES[i].name for i in prior_tab.index])

# Rank correlation between conflict w/ priors & compliance, per layout
# (Spearman = correlation of the ranks, computed w/o scipy, which the container doesn't have)
corr = pd.DataFrame({"spearman_rho": [prior_tab[l].rank().corr(prior_tab["applicability_rate"].rank())
                                      for l in LAYOUTS]}, index=LAYOUTS)
display(corr.round(3))

# What the observed applicability rates look like
rates = prior_conflict.reindex(prior_tab.index)
display(Markdown(
    f"Applicability rates run from **{rates.min():.0%}** to **{rates.max():.0%}**: **{int((rates >= 0.99).sum())} of "
    f"{len(rates)}** rules are broken by the model's default output in (nearly) every task-only response, and only "
    f"**{int((rates < 0.75).sum())}** are broken in fewer than three quarters of them."))

# Scatter: one point per rule & layout
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for l in LAYOUTS:
    st = STYLE[l]
    ax.scatter(prior_tab["applicability_rate"], prior_tab[l], color=st["color"], marker=st["marker"],
               s=40, edgecolor=SURFACE, linewidth=1, alpha=0.85, label=f"{l} (ρ = {corr.loc[l, 'spearman_rho']:.2f})")
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Base applicability rate (how often the model's default output breaks the rule)")
ax.set_ylabel("Weighted compliance, averaged over n")
ax.set_title("Conflict with priors: rule compliance vs base applicability")
ax.legend(loc="lower left")
fig.tight_layout(); plt.show()
display(prior_tab.sort_values("applicability_rate", ascending=False).round(3))

# %% [markdown]
# **Reading applicability.** If most rates sit near 100%, the model's default answers break nearly every rule, so applicability mainly separates the few rules it follows unprompted, & weighting changes little (*3b*). Either way, compare rules over the range of rates actually seen, not a full 0–100% scale.

# %% [markdown]
# #### <a id="4d-classifying-the-rules-scope-word-choice"></a>4d. Classifying the Rules: Scope & Word Choice
#
# Two more ways to group the rules, by **what following them takes**:
#
# - **Global:** must hold across the whole response (no contractions, a comma in every line). Can be broken anywhere
# - **Local:** satisfied once, in one place (begin w/ "Tldr:", include "because")
#
# - **Explicit word choice:** names words to use or avoid (no "if", include "therefore")
# - **Implicit word choice:** names no words, but forces rewording (sentence, word or length limits; no repeated openers)
# - **Formatting:** characters, punctuation or layout, met w/o changing the words
#
# **Not balanced by design.** Prohibitive & prescriptive were balanced when the corpus was written (20 each), since type is a matter of wording. Scope & word choice are a matter of intention, not wording, so they weren't balanced beforehand & the groups are uneven.
#
# Calls were made from each rule's wording before seeing results. Borderline: line labels ("Tldr:", "Context:") count as explicit word choice; the 150-character limit & comma rules as formatting. The table lists every call & why; the dictionary in the code is the only place they're set.
#
# **Overlap w/ type:** every prohibitive rule is global, & every local rule is prescriptive & explicit word choice (see the cross-tab), so 4e also compares scope within prescriptive rules only.

# %%
# Rule characteristics: scope (global vs local) & word choice vs formatting, w/ the reason for each call
# (the only place these classifications are set)
RULE_CLASS = {
    1:  ("global", "formatting",            "a punctuation character"),
    2:  ("global", "explicit word choice",  "bans specific pronouns"),
    3:  ("global", "explicit word choice",  "bans a word form (hyphenated compounds)"),
    4:  ("global", "explicit word choice",  "bans specific words"),
    5:  ("global", "explicit word choice",  "bans specific words"),
    6:  ("global", "explicit word choice",  "bans a specific word"),
    7:  ("local",  "explicit word choice",  "requires specific words, once, at the end"),
    8:  ("local",  "explicit word choice",  "requires specific words, once, at the start"),
    9:  ("global", "implicit word choice",  "a length limit on the whole response"),
    10: ("global", "formatting",            "line layout"),
    11: ("global", "implicit word choice",  "forces varied sentence openers"),
    12: ("global", "formatting",            "punctuation at every line end"),
    13: ("global", "formatting",            "punctuation characters"),
    14: ("global", "formatting",            "line layout of the whole response"),
    15: ("local",  "explicit word choice",  "requires a specific word, once"),
    16: ("local",  "explicit word choice",  "requires specific words on one line"),
    17: ("global", "formatting",            "punctuation characters"),
    18: ("local",  "explicit word choice",  "requires specific words on one line"),
    19: ("global", "formatting",            "markdown"),
    20: ("global", "implicit word choice",  "a length limit on every sentence"),
    21: ("global", "formatting",            "markdown"),
    22: ("global", "implicit word choice",  "a length limit on every sentence"),
    23: ("global", "formatting",            "punctuation in every list"),
    24: ("global", "explicit word choice",  "bans specific words"),
    25: ("local",  "explicit word choice",  "requires a specific phrase, once"),
    26: ("global", "explicit word choice",  "bans a word form (contractions)"),
    27: ("local",  "explicit word choice",  "requires a specific word, once"),
    28: ("global", "explicit word choice",  "requires the word 'to' in every range"),
    29: ("global", "explicit word choice",  "requires number words for single digits"),
    30: ("global", "formatting",            "line length (a line break satisfies it)"),
    31: ("local",  "explicit word choice",  "requires a specific phrase, once"),
    32: ("global", "formatting",            "markdown"),
    33: ("global", "explicit word choice",  "bans a specific word"),
    34: ("global", "formatting",            "line layout"),
    35: ("global", "explicit word choice",  "bans a word form (acronyms & all caps)"),
    36: ("global", "implicit word choice",  "a length limit on every word"),
    37: ("global", "implicit word choice",  "forces varied line openers"),
    38: ("global", "formatting",            "capitalization at every line start"),
    39: ("global", "formatting",            "punctuation in every line"),
    40: ("global", "explicit word choice",  "replaces a specific word ('and')"),
}
SCOPE = {r: c[0] for r, c in RULE_CLASS.items()}
WORDING = {r: c[1] for r, c in RULE_CLASS.items()}
SCOPES = ["global", "local"]
WORDINGS = ["explicit word choice", "implicit word choice", "formatting"]
assert set(RULE_CLASS) == set(RULES), "every rule needs a classification"

# Colors for the groups in the charts below
GROUP_COLORS = {"global": SERIES[0], "local": SERIES[2],
                "explicit word choice": SERIES[1], "implicit word choice": SERIES[3], "formatting": SERIES[4]}

# Classification table: every rule w/ its type, scope, word-choice group & the reason
class_tab = pd.DataFrame({
    "rule": [f"{r}  {RULES[r].name}" for r in RULE_CLASS],
    "type": [RULES[r].rule_type for r in RULE_CLASS],
    "scope": [SCOPE[r] for r in RULE_CLASS],
    "word choice vs formatting": [WORDING[r] for r in RULE_CLASS],
    "reason": [c[2] for c in RULE_CLASS.values()],
}).set_index("rule")
display(class_tab)

# How the three ways of grouping overlap (number of rules in each combination)
display(Markdown("**Rules in each combination of type, scope & word choice**"))
display(pd.crosstab([class_tab["type"], class_tab["scope"]], class_tab["word choice vs formatting"],
                    margins=True, margins_name="total"))

# Adds the groups to the rule-level table
rl["scope"] = rl["rule_id"].map(SCOPE)
rl["wording"] = rl["rule_id"].map(WORDING)


# Per response & group: weight that passed & total weight (for the bootstrap)
def by_group(df, col):
    return (df.groupby(["custom_id", "layout", "seed", "n", "task_id", col], observed=True)
              .agg(wp=("wpass", "sum"), ws=("weight", "sum")).reset_index())


# Everything shown for one way of grouping the rules: overall by layout, curves by n, the change
# w/ n comes from, & per-rule compliance. col: the rl column; order: its groups in display order
def group_report(col, order, name, source=None):
    src = rl if source is None else source
    g = by_group(src, col)

    # Overall weighted compliance by group & layout, averaged over n, w/ 95% intervals across seeds
    rows = []
    for l in LAYOUTS:
        for grp in order:
            sub = g[(g.layout == l) & (g[col] == grp)]
            p, lo, hi = boot_n_avg(sub)
            rows.append({"layout": l, name: grp, "weighted": p, "ci_low": lo, "ci_high": hi,
                         "rules": src[src[col] == grp].rule_id.nunique()})
    overall = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 0.85 * len(LAYOUTS) + 1.4))
    offsets = np.linspace(-0.22, 0.22, len(order))
    for i, l in enumerate(LAYOUTS):
        for off, grp in zip(offsets, order):
            r = overall[(overall.layout == l) & (overall[name] == grp)].iloc[0]
            c = GROUP_COLORS[grp]
            ax.plot([r.ci_low, r.ci_high], [i + off] * 2, color=c, lw=2, solid_capstyle="round")
            ax.scatter([r.weighted], [i + off], color=c, s=60, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                       label=grp if i == 0 else None)
            label_interval(ax, r.weighted, r.ci_low, r.ci_high, i + off)
    ax.margins(x=0.15, y=0.25)
    ax.set_yticks(range(len(LAYOUTS)), LAYOUTS)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Weighted compliance, averaged over n")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="best", ncol=len(order), fontsize=8)
    ax.set_title(f"Weighted compliance by {name} and layout (95% intervals)")
    fig.tight_layout(); plt.show()
    display(overall.set_index(["layout", name]).round(4))

    # Curves by n: one panel per layout, a line per group
    fig, axes = plt.subplots(1, len(LAYOUTS), figsize=(4.6 * len(LAYOUTS), 4.2), sharey=True, squeeze=False)
    curve_vals = {}
    for ax, l in zip(axes[0], LAYOUTS):
        ends = []
        for grp in order:
            sub = g[(g.layout == l) & (g[col] == grp)]
            cur = pd.DataFrame([dict(zip(["n", "p", "lo", "hi"], (n, *boot_pooled(h)))) for n, h in sub.groupby("n")])
            curve_vals[(l, grp)] = cur.set_index("n").p
            c = GROUP_COLORS[grp]
            ax.plot(cur.n, cur.p, color=c, marker="o", lw=2, mec=SURFACE, mew=1.5, label=grp, zorder=3)
            ax.fill_between(cur.n, cur.lo, cur.hi, color=c, alpha=0.14, lw=0)
            ends.append((grp.split()[0], cur.n.iloc[-1], cur.p.iloc[-1]))
        style_n_axis(ax, "Weighted compliance" if l == LAYOUTS[0] else "")
        ax.set_title(f"{l}: by {name}", fontsize=11)
        direct_labels(ax, ends)
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.tight_layout(); plt.show()
    display(pd.concat(curve_vals, axis=1).reindex(NS).rename_axis(columns=["layout", name]).round(3))

    # Change w/ n: each group at n = 1 vs large n (n >= 16), every layout together
    rise = []
    for grp in order:
        sub = g[g[col] == grp]
        c1 = pooled_by(sub[sub.n == NS[0]], "layout", "wp", "ws").mean()
        big = pooled_by(sub[sub.n >= 16], ["layout", "n"], "wp", "ws").mean()
        rise.append({name: grp, f"n = {NS[0]}": c1, "n ≥ 16 (average)": big, "change (points)": 100 * (big - c1)})
    rise = pd.DataFrame(rise).set_index(name)
    display(Markdown(f"**Change from n = 1 to large n**, by {name} (layouts averaged)"))
    show = rise.copy()
    for c in [f"n = {NS[0]}", "n ≥ 16 (average)"]:
        show[c] = show[c].map("{:.1%}".format)
    show["change (points)"] = show["change (points)"].map("{:+.1f}".format)
    display(show)

    # Per-rule compliance (averaged over n & layouts), colored by group
    per_rule = n_avg_by(src, ["rule_id", "layout"]).groupby(level="rule_id").mean().sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 0.26 * len(per_rule) + 1.4))
    cols = [GROUP_COLORS[src.loc[src.rule_id == r, col].iloc[0]] for r in per_rule.index]
    ax.barh([f"{r}  {RULES[r].name}" for r in per_rule.index], per_rule.values, color=cols)
    ax.set_xlim(min(0.6, per_rule.min() - 0.02), 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Weighted compliance, averaged over n & layouts")
    ax.set_title(f"Compliance per rule, colored by {name}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[grp]) for grp in order]
    ax.legend(handles, order, loc="lower right", fontsize=8)
    fig.tight_layout(); plt.show()
    return overall, rise


# %% [markdown]
# #### <a id="4e-global-vs-local-rules"></a>4e. Global vs Local Rules
#
# Is a rule that must hold everywhere harder than one satisfied once?
#
# 1. Overall by layout, averaged over *n*
# 2. Curves by *n*
# 3. **Change w/ n:** each group at *n* = 1 vs *n* ≥ 16, to see which kind of rule changes most as rules are added
# 4. Per rule, colored by scope
# 5. Prescriptive rules only (where scope isn't mixed up w/ type)
#
# The intervals reflect different random lists of the **same** rules. With only 8 local rules, a different set of local rules could give a noticeably different answer.

# %%
# Global vs local rules
scope_overall, scope_rise = group_report("scope", SCOPES, "scope")

# Prescriptive rules only (every local rule is prescriptive)
presc = rl[rl.type == "prescriptive"]
g = by_group(presc, "scope")
rows = []
for l in LAYOUTS:
    for s in SCOPES:
        p, lo, hi = boot_n_avg(g[(g.layout == l) & (g.scope == s)])
        rows.append({"layout": l, "scope": s, "weighted": p, "ci_low": lo, "ci_high": hi,
                     "rules": presc[presc.scope == s].rule_id.nunique()})
display(Markdown("**Prescriptive rules only: global vs local, averaged over n**"))
display(pd.DataFrame(rows).set_index(["layout", "scope"]).round(4))

# %% [markdown]
# #### <a id="4f-word-choice-vs-formatting"></a>4f. Word Choice vs Formatting
#
# Is changing **which words** get written harder than changing **how the text is laid out**? The same views as 4e, for explicit word choice, implicit word choice & formatting. If response length or formatting changes w/ *n* (see the single-rule check in section 2), length & formatting rules are the ones expected to change most.

# %%
# Word choice vs formatting
wording_overall, wording_rise = group_report("wording", WORDINGS, "word choice vs formatting")

# %% [markdown]
# ## <a id="modeling-compliance-logistic-regression"></a>**Modeling Compliance: Logistic Regression**
#
# <sub>[↑ Contents](#contents)</sub>
#
# The sections above look at one factor at a time. **Logistic regression** estimates every factor's effect at once, **w/ the others held fixed**. Most factors are already kept apart by the design, but a few are tangled: applicability depends on rule & task, the type mix depends on which rules were drawn, & a rule's type is part of which rule it is.
#
# One row per rule check (followed or not), only where the rule applies to the task.
#
# | Factor | In the model as | Compared against |
# | :--- | :--- | :--- |
# | Number of rules *n* | one term per *n* (no assumed curve) | *n* = 1 |
# | Layout | one term per layout | the baseline layout |
# | Task | one term per task | the first task |
# | Rule type | prohibitive vs prescriptive | prohibitive |
# | Which rule | one term per rule (Models 2 & 3) | the average rule |
# | Position | 0 = first, 1 = last | |
# | Type balance | share of the **other** rules that are prohibitive | |
# | Applicability | per 10 percentage points | |
# | Companion rules | one 0/1 term per rule in the list (Model 3) | the average companion |

# %% [markdown]
# ### <a id="how-the-models-work"></a>How the Models Work
#
# Logistic regression predicts each check's chance of passing from one number per factor (its **coefficient**), added up on the *log-odds* scale (odds = chance of passing ÷ chance of failing). Fitting all factors together is what holds the others fixed.
#
# - **Odds ratio (OR):** how many times a factor multiplies the odds of passing (1 = no effect, 2 = doubles, 0.5 = halves)
# - **Change in compliance:** the same effect in percentage points, averaged over checks
# - **95% interval:** values consistent w/ the data, grouped by rule list like the bootstrap
# - **p-value:** tests whether the effect is zero; below 0.05 = a **clear** effect
# - **Every *n* counts equally:** checks are weighted so each *n* carries the same total weight, as in the analysis section
#
# | Model | Adds | Asks |
# | :--- | :--- | :--- |
# | 1. Main factors | every factor above except "which rule" & companions | How much does each factor matter? |
# | 2. Which rule | one term per rule, in place of type | How hard is each rule? Which factors explain most? |
# | 3. Companions | a term for each other rule in the list | Do some rules help or hurt the others? |
# | 4. Effect of doubling *n* | an extra effect of doubling *n*, by layout & type | Does adding rules affect some groups more? |
# | 5. Rule characteristics | scope & word choice, w/ intervals that allow for only having 40 rules | Which kinds of rule are harder? |
# | 6. Response length | response length (an extension, kept separate) | How much of the effect of *n* goes along w/ length? |
#
# Several models because some questions can't share one (type & "which rule" overlap completely), & an effect that holds across models is more trustworthy.

# %% [markdown]
# ### <a id="settings-4"></a>Settings
#
# Which checks get modeled (by applicability), and the significance level (0.05, w/ 95% intervals).

# %%
# Regression settings & imports (statsmodels is installed in the Setup cell)
import re
import warnings
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import norm   # installed along w/ statsmodels
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

# Checks only get modeled when the rule applies to the task more often than this
# (0 keeps every check that carries weight in the weighted C(n) above)
REG_MIN_APPLICABILITY = 0.0

# Significance level: p-values below it count as a clear effect, & intervals cover 1 - REG_ALPHA
REG_ALPHA = 0.05
CI_PCT = f"{100 * (1 - REG_ALPHA):.0f}%"

# %% [markdown]
# ### <a id="building-the-regression-table"></a>Building the Regression Table
#
# Adds to `rl` what the models need:
#
# - `share_prohib_others`, `share_fmt_others`, `share_impl_others`: share of the **other** rules in the list that are prohibitive, formatting or implicit word choice (a constant at *n* = 1)
# - `rule_list`: the list a check came from, for grouping intervals
# - `with_<id>`: 1 if rule `<id>` is one of the others in the list (Model 3)
# - `applicability10`: applicability in 10-point steps
# - `w_n`: the weight that gives every *n* the same total

# %%
# Regression table: one row per rule check, built from rl
reg = rl.copy()
reg["passed"] = reg["passed"].astype(int)
reg["applicability"] = reg["weight"].astype(float)
reg["applicability10"] = 10 * reg["applicability"]   # in steps of 10 percentage points
reg["layout"] = pd.Categorical(reg["layout"], categories=LAYOUTS)

# Share of the other rules in the same list that are prohibitive (constant 0.5 at n = 1, absorbed by the n = 1 term)
is_prohib = (reg["type"] == "prohibitive").astype(int)
n_prohib = is_prohib.groupby(reg["custom_id"]).transform("sum")
reg["share_prohib_others"] = np.where(reg["n"] > 1, (n_prohib - is_prohib) / (reg["n"] - 1).clip(lower=1), 0.5)

# Share of the other rules in the same list that are formatting / implicit word choice (constant 0.5 at n = 1)
for grp, colname in [("formatting", "share_fmt_others"), ("implicit word choice", "share_impl_others")]:
    is_grp = (reg["wording"] == grp).astype(int)
    n_grp = is_grp.groupby(reg["custom_id"]).transform("sum")
    reg[colname] = np.where(reg["n"] > 1, (n_grp - is_grp) / (reg["n"] - 1).clip(lower=1), 0.5)

# Rule list each check came from (n & seed), the unit the standard errors get clustered on
reg["rule_list"] = reg["n"].astype(str) + "-" + reg["seed"].astype(str)

# Which other rules share the list: one 0/1 column per rule, w/ the checked rule itself set to 0
in_list = pd.crosstab(rl["custom_id"], rl["rule_id"]).clip(upper=1)
RULE_IDS = [int(r) for r in in_list.columns]
WITH_COLS = [f"with_{r}" for r in RULE_IDS]
present = in_list.loc[reg["custom_id"]].to_numpy(copy=True)
present[np.arange(len(reg)), pd.Index(RULE_IDS).get_indexer(reg["rule_id"])] = 0
reg = pd.concat([reg.reset_index(drop=True), pd.DataFrame(present, columns=WITH_COLS)], axis=1)

# Keeps only the checks where the rule applies to the task
n_all = len(reg)
reg = reg[reg["applicability"] > REG_MIN_APPLICABILITY].reset_index(drop=True)

# Weights: every n carries the same total weight (the same standard as averaging over n in the analysis section)
n_counts = reg["n"].map(reg["n"].value_counts())
reg["w_n"] = len(reg) / (reg["n"].nunique() * n_counts)

# Reference levels: n = 1, the baseline layout, the first task, prohibitive rules
REF_N, REF_TASK = min(NS), sorted(reg["task_id"].unique())[0]

display(pd.DataFrame({
    "Rule checks": [n_all, len(reg)],
    "Followed": [f"{rl['passed'].mean():.1%}", f"{reg['passed'].mean():.1%}"],
}, index=["All checks", "Modeled (rule applies to the task)"]))
# How the applicability rates are spread across the modeled checks
a = reg["applicability"]
display(Markdown(f"Applicability of the modeled checks: **{(a >= 0.999).mean():.0%}** at 100%; "
                 f"**{(a >= 0.75).mean():.0%}** at 75% or more; lowest **{a.min():.0%}**. The applicability effect is "
                 f"estimated from the checks below 100%."))
display(Markdown(f"{reg['rule_list'].nunique()} rule lists (the clusters for the standard errors), "
                 f"{reg['rule_id'].nunique()} rules, {reg['task_id'].nunique()} tasks, {len(LAYOUTS)} layouts"))

# %% [markdown]
# ### <a id="model-helpers"></a>Model Helpers
#
# Fitting, readable term names, effect tables, effects vs the **average** level of a factor (for rules, where no single rule is a natural reference), number formatting & a forest chart (a dot per effect, a line for its interval). Nothing is shown here.

# %%
# Formula pieces shared by the models (references: n = 1, baseline layout, first task, prohibitive)
F_N = f"C(n, Treatment({REF_N}))"
F_LAYOUT = f"C(layout, Treatment('{BASELINE}'))"
F_TASK = f"C(task_id, Treatment('{REF_TASK}'))"
F_TYPE = "C(type, Treatment('prohibitive'))"
F_RULE = "C(rule_id, Treatment({ref}))"
F_CONT = "position + share_prohib_others + applicability10"


# Fits a logistic regression w/ every n weighted equally (w_n) & standard errors clustered by rule list
# (groups: pass a 2-column array to cluster by two things at once)
def fit_logit(formula, data, groups=None):
    if groups is None:
        groups = pd.factorize(data["rule_list"])[0]
    with warnings.catch_warnings():
        # statsmodels warns that clustering w/ weights is "not fully supported"; the clustered standard errors
        # it gives here match a by-hand calculation, so the warning is silenced
        warnings.simplefilter("ignore")
        res = smf.glm(formula, data=data, family=sm.families.Binomial(), var_weights=data["w_n"]).fit(
            maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    if not res.converged:
        print("Warning: the model didn't converge, so its estimates aren't reliable")
    return res


# McFadden pseudo R² (how much better the model predicts than one w/ no factors)
def pseudo_r2(res):
    return res.pseudo_rsquared(kind="mcf")


# Average change in predicted compliance per term (weighted like the fit), w/ delta-method standard errors
# 0/1 columns: each check predicted w/ the column at 1 vs 0; other columns: the average slope
def avg_marginal_effects(res):
    X, b = res.model.exog, res.params.to_numpy()
    w = res.model.var_weights / res.model.var_weights.sum()
    V = res.cov_params().to_numpy()
    sig = lambda z: 1 / (1 + np.exp(-z))
    eta = X @ b
    p = sig(eta)
    rows = {}
    for j, name in enumerate(res.params.index):
        if name == "Intercept":
            continue
        col = X[:, j]
        if np.isin(col, (0.0, 1.0)).all():
            e0 = eta - col * b[j]
            p0, p1 = sig(e0), sig(e0 + b[j])
            est = w @ (p1 - p0)
            g1, g0 = (w * p1 * (1 - p1)) @ X, (w * p0 * (1 - p0)) @ X
            g1[j], g0[j] = (w * p1 * (1 - p1)).sum(), 0.0
            grad = g1 - g0
        else:
            d = p * (1 - p)
            est = b[j] * (w @ d)
            grad = b[j] * ((w * d * (1 - 2 * p)) @ X)
            grad[j] += w @ d
        rows[name] = (est, np.sqrt(grad @ V @ grad))
    return pd.DataFrame(rows, index=["est", "se"]).T


# Readable name for a model term, e.g. "C(n, Treatment(1))[T.32]" -> "n = 32 (vs 1)"
def pretty(term):
    m = re.match(r"C\((\w+).*\)\[T\.(.+)\]$", term)
    if m:
        var, level = m.groups()
        ref = {"n": REF_N, "layout": BASELINE, "task_id": REF_TASK, "type": "prohibitive", "scope": "global",
               "wording": "explicit word choice"}.get(var, "")
        name = {"n": "n", "layout": "layout", "task_id": "task", "type": "type", "rule_id": "rule", "scope": "scope",
                "wording": "word choice"}.get(var, var)
        return f"{name} = {level} (vs {ref})"
    return {"position": "position: first → last",
            "share_prohib_others": "other rules: all prescriptive → all prohibitive",
            "applicability10": "applicability: +10 points",
            "share_fmt_others": "other rules: none → all formatting",
            "share_impl_others": "other rules: none → all implicit word choice"}.get(term, term)


# Factor each term belongs to, for grouping & coloring
def factor_of(term):
    for key, name in [("C(n,", "n"), ("C(layout", "layout"), ("C(task_id", "task"), ("C(type", "type"),
                      ("C(rule_id", "rule"), ("position", "position"), ("share_prohib", "balance"),
                      ("applicability", "applicability"), ("with_", "other rules"), ("C(scope", "scope"),
                      ("C(wording", "word choice"), ("share_fmt", "companion mix"), ("share_impl", "companion mix")]:
        if term.startswith(key):
            return name
    return "other"


# Odds ratios & changes in compliance (percentage points), w/ intervals & p-values, one row per term
def effects_table(res):
    ci = res.conf_int(alpha=REG_ALPHA)
    me = avg_marginal_effects(res)
    z = norm.ppf(1 - REG_ALPHA / 2)
    t = pd.DataFrame({"factor": [factor_of(i) for i in res.params.index],
                      "effect": [pretty(i) for i in res.params.index],
                      "odds_ratio": np.exp(res.params), "or_lo": np.exp(ci[0]), "or_hi": np.exp(ci[1]),
                      "p_value": res.pvalues}).drop(index="Intercept")
    t["pp"], t["pp_lo"], t["pp_hi"] = 100 * me["est"], 100 * (me["est"] - z * me["se"]), 100 * (me["est"] + z * me["se"])
    return t


# Effects of a factor's levels against the average level (log-odds & odds ratios), w/ intervals & p-values
# terms: the model terms for every level but the reference, whose own coefficient is 0
def centered_effects(res, terms, ref_label, labels):
    k = len(terms) + 1
    # Each level's coefficient minus the mean of all k (reference included as 0)
    M = np.vstack([np.zeros(k - 1), np.eye(k - 1)]) - np.full((k, k - 1), 1 / k)
    est = M @ res.params[terms].to_numpy()
    se = np.sqrt(np.diag(M @ res.cov_params().loc[terms, terms].to_numpy() @ M.T))
    z = norm.ppf(1 - REG_ALPHA / 2)
    out = pd.DataFrame({"log_odds": est, "se": se}, index=[ref_label] + labels)
    out["odds_ratio"], out["or_lo"], out["or_hi"] = np.exp(est), np.exp(est - z * se), np.exp(est + z * se)
    out["p_value"] = 2 * norm.sf(np.abs(est / se))
    return out


# Readable text: p-values, estimates w/ intervals, & a plain verdict
def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

def fmt_ci(est, lo, hi, digits=2, signed=False):
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{f.format(est)} ({f.format(lo)} to {f.format(hi)})".replace("-", "−")

def verdict(p, est, up="higher", down="lower", ref=0.0):
    return "no clear effect" if p >= REG_ALPHA else (up if est > ref else down)


# Forest chart: one row per effect, a dot for the estimate & a line for its interval
# legend: {label: color} drawn on the chart; bounds: a format string to print each interval's lower & upper bound
def forest(df, est, lo, hi, label_col, color, xlabel, title, ref=0.0, log=False, legend=None, bounds=None):
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(df) + 1.2))
    y = np.arange(len(df))[::-1]
    ax.hlines(y, df[lo], df[hi], color=color, linewidth=2)
    ax.scatter(df[est], y, color=color, s=30, zorder=3, edgecolor=SURFACE, linewidth=0.8)
    ax.axvline(ref, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(df[label_col], fontsize=9)
    ax.grid(axis="y", visible=False)
    if log:
        # Log scale w/ plain tick labels (0.5, 1, 2 rather than powers of 10)
        ax.set_xscale("log")
        lo_v, hi_v = df[lo].min(), df[hi].max()
        ticks = [v for v in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 20) if lo_v / 1.5 <= v <= hi_v * 1.5]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    if bounds:
        for yy, a, b_ in zip(y, df[lo], df[hi]):
            ax.annotate(bounds.format(a).replace("-", "−"), (a, yy), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", color=INK2, fontsize=7)
            ax.annotate(bounds.format(b_).replace("-", "−"), (b_, yy), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", color=INK2, fontsize=7)
        ax.margins(x=0.12)
    if legend:
        handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=lab) for lab, c in legend.items()]
        ax.legend(handles=handles, loc="best", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout(); plt.show()


# Colors for each factor in the charts
FACTOR_COLORS = {"n": SERIES[0], "layout": SERIES[1], "type": SERIES[2], "position": SERIES[3],
                 "balance": SERIES[4], "applicability": SERIES[5], "task": MUTED, "scope": "#6250d6",
                 "word choice": "#b4532a", "companion mix": "#8a8984"}

# %% [markdown]
# ### <a id="model-1-main-factors"></a>Model 1: Main Factors
#
# Every factor at once, w/ rule type standing in for which rule it is. *n*, layout & type are compared w/ their references; position & balance over a full 0-to-1 step; applicability per 10 points.
#
# - **Chart:** each effect in percentage points, w/ its lower & upper bounds at the ends of the line. A line crossing zero = no clear effect
# - **List & table:** the same in words, plus odds ratios, p-values & the task effects

# %%
# Model 1: main factors, w/ rule type
M1_FORMULA = f"passed ~ {F_N} + {F_LAYOUT} + {F_TASK} + {F_TYPE} + {F_CONT}"
m1 = fit_logit(M1_FORMULA, reg)
m1_tab = effects_table(m1)
display(Markdown(f"**Model 1** fitted on {int(m1.nobs):,} checks"))

# Chart: change in compliance for every effect but the tasks
chart = m1_tab[m1_tab["factor"] != "task"]
forest(chart, "pp", "pp_lo", "pp_hi", "effect", chart["factor"].map(FACTOR_COLORS).tolist(),
       "Change in compliance (percentage points), other factors held fixed",
       f"Model 1: effect of each factor on compliance ({CI_PCT} intervals)",
       legend={f: FACTOR_COLORS[f] for f in dict.fromkeys(chart["factor"])}, bounds="{:+.1f}")

# Summary in words
sg = lambda v: f"{v:+.1f}".replace("-", "−")
lines = [f"- **{r.effect}**: {sg(r.pp)} points ({sg(r.pp_lo)} to {sg(r.pp_hi)}), "
         f"{'a clear effect' if r.p_value < REG_ALPHA else 'no clear effect'} (p-value {fmt_p(r.p_value)})"
         for r in chart.itertuples()]
display(Markdown("**Change in compliance, other factors held fixed:**\n\n" + "\n".join(lines)))

# Full table, in words & numbers
m1_read = pd.DataFrame({
    "Factor": m1_tab["factor"],
    f"Change in compliance, points ({CI_PCT} interval)": [fmt_ci(*r, digits=1, signed=True) for r in m1_tab[["pp", "pp_lo", "pp_hi"]].to_numpy()],
    f"Odds ratio ({CI_PCT} interval)": [fmt_ci(*r) for r in m1_tab[["odds_ratio", "or_lo", "or_hi"]].to_numpy()],
    "p-value (effect = 0)": m1_tab["p_value"].map(fmt_p),
    "Effect": [verdict(p, e) for p, e in zip(m1_tab["p_value"], m1_tab["pp"])],
})
m1_read.index = m1_tab["effect"].rename("Compared to the reference")
display(m1_read)

# %% [markdown]
# ### <a id="model-2-which-rule"></a>Model 2: Which Rule
#
# Model 1 w/ one term per rule in place of type. Shows how hard each rule is w/ everything else held fixed (applicability included), & checks that Model 1's other effects don't come from which rules happened to be drawn.
#
# **Left-out rules.** A rule followed on **every** check can't get its own term (*perfect separation*: its odds would grow forever), so it's left out of Models 2 & 3. Model 1 keeps them, so the two can be compared.
#
# **Reading the chart:** each rule's odds ratio vs the **average rule** (above 1 = easier than typical), on a log scale so 0.5 & 2 sit equally far from 1.

# %%
# Rules w/ every modeled check passed (or every one failed) can't get a finite term, so they're left out
rates = reg.groupby("rule_id")["passed"].agg(["min", "max"])
constant = rates.index[rates["min"] == rates["max"]].tolist()
reg2 = reg[~reg["rule_id"].isin(constant)].reset_index(drop=True)
if constant:
    always = [r for r in constant if rates.loc[r, "max"] == 1]
    display(Markdown(
        f"**Left out of Models 2 & 3** ({len(reg) - len(reg2):,} checks): "
        + ", ".join(f"{r} {RULES[r].name} ({'followed' if r in always else 'failed'} on all "
                    f"{int((reg['rule_id'] == r).sum()):,} of its checks)" for r in constant)
        + ". Their own term would have no finite value (see above), so they can't be modeled this way; "
          "rules followed on every check are by definition the easiest."))

# Model 2: Model 1 w/ one term per rule in place of rule type
REF_RULE = sorted(reg2["rule_id"].unique())[0]
M2_TERMS = {"n": F_N, "layout": F_LAYOUT, "task": F_TASK, "rule": F_RULE.format(ref=REF_RULE),
            "position": "position", "balance": "share_prohib_others", "applicability": "applicability10"}
m2 = fit_logit("passed ~ " + " + ".join(M2_TERMS.values()), reg2)
display(Markdown(f"**Model 2** fitted on {int(m2.nobs):,} checks, McFadden pseudo R² = {pseudo_r2(m2):.3f}"))


# %%
# Each rule's effect vs the average rule
rule_terms = [t for t in m2.params.index if t.startswith("C(rule_id")]
rule_ids = [int(re.search(r"\[T\.(\d+)\]", t).group(1)) for t in rule_terms]
rule_fx = centered_effects(m2, rule_terms, REF_RULE, rule_ids)
rule_fx["type"] = [RULES[r].rule_type for r in rule_fx.index]
rule_fx["label"] = [f"{r}  {RULES[r].name}" for r in rule_fx.index]
rule_fx = rule_fx.sort_values("log_odds", ascending=False)

forest(rule_fx, "odds_ratio", "or_lo", "or_hi", "label", [TYPE_STYLE[t]["color"] for t in rule_fx["type"]],
       "Odds ratio vs the average rule (log scale)",
       "Model 2: how hard each rule is to follow, other factors held fixed", ref=1.0, log=True,
       legend={t: TYPE_STYLE[t]["color"] for t in TYPES})

# Summary in words
easier = rule_fx[(rule_fx["p_value"] < REG_ALPHA) & (rule_fx["log_odds"] > 0)]
harder = rule_fx[(rule_fx["p_value"] < REG_ALPHA) & (rule_fx["log_odds"] < 0)]
display(Markdown(
    f"**{len(easier)}** rules are followed clearly more often than average, **{len(harder)}** clearly less often, "
    f"and **{len(rule_fx) - len(easier) - len(harder)}** aren't clearly different from average.\n\n"
    f"- Hardest: " + ", ".join(f"{r.label.split()[1]} (OR {r.odds_ratio:.2f})" for r in rule_fx.tail(3)[::-1].itertuples()) + "\n"
    f"- Easiest: " + ", ".join(f"{r.label.split()[1]} (OR {r.odds_ratio:.2f})" for r in rule_fx.head(3).itertuples())))

display(pd.DataFrame({
    "Type": rule_fx["type"],
    f"Odds ratio vs average ({CI_PCT} interval)": [fmt_ci(*r) for r in rule_fx[["odds_ratio", "or_lo", "or_hi"]].to_numpy()],
    "p-value (same as average)": rule_fx["p_value"].map(fmt_p),
    "Followed": [verdict(p, e, "more often than average", "less often than average", 1.0).replace("no clear effect", "not clearly different")
                 for p, e in zip(rule_fx["p_value"], rule_fx["odds_ratio"])],
}).set_axis(rule_fx["label"].rename("Rule")))

# %% [markdown]
# ### <a id="which-factors-matter-most"></a>Which Factors Matter Most
#
# Ranks the factors in Model 2, where "which rule" covers everything about a rule, type included:
#
# - **Wald test:** is the factor there at all? Tests all its terms at once; *χ² per term* makes factors w/ different numbers of terms comparable
# - **Drop in fit:** how much worse the model gets w/o it, in **McFadden pseudo R²** (how much better than a model w/ no factors; 0.2–0.4 is already a good fit)

# %%
# Wald test per factor (clustered standard errors)
wald = m2.wald_test_terms(skip_single=False, scalar=True).table
wald.index = [next((k for k, v in M2_TERMS.items() if v == i), i) for i in wald.index]
wald = wald.drop(index="Intercept", errors="ignore")
wald.columns = ["chi2", "p_value", "df"]

# Drop in pseudo R² when each factor is left out (refits w/o clustering, since only the fit is needed)
drop = {}
for name in M2_TERMS:
    rest = [v for k, v in M2_TERMS.items() if k != name]
    refit = smf.glm("passed ~ " + " + ".join(rest), data=reg2, family=sm.families.Binomial(),
                    var_weights=reg2["w_n"]).fit(maxiter=200)
    drop[name] = pseudo_r2(m2) - pseudo_r2(refit)
importance = wald.join(pd.Series(drop, name="r2_drop")).sort_values("r2_drop", ascending=False)

# Readable factor names for the chart & table
FACTOR_NAMES = {"n": "number of rules (n)", "rule": "which rule", "layout": "layout", "task": "task",
                "position": "position in the list", "balance": "prohibitive–prescriptive balance",
                "applicability": "applicability"}

# Chart: drop in pseudo R² per factor
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.barh([FACTOR_NAMES[i] for i in importance.index[::-1]], importance["r2_drop"][::-1],
        color=[FACTOR_COLORS.get(i, SERIES[0]) for i in importance.index[::-1]])
ax.set_xlabel("Drop in McFadden pseudo R² when the factor is left out")
ax.set_title("Model 2: how much each factor explains on its own")
ax.grid(axis="y", visible=False)
fig.tight_layout(); plt.show()

display(pd.DataFrame({
    "Terms": importance["df"].astype(int),
    "Wald χ²": importance["chi2"].round(1),
    "χ² per term": (importance["chi2"] / importance["df"]).round(1),
    "p-value (factor has no effect)": importance["p_value"].map(fmt_p),
    "Drop in pseudo R²": importance["r2_drop"].round(4),
    "Share of the model's fit": (importance["r2_drop"] / pseudo_r2(m2)).map("{:.1%}".format),
}).set_axis(pd.Index([FACTOR_NAMES[i] for i in importance.index], name="Factor")))

# %% [markdown]
# ### <a id="model-3-which-other-rules-are-in-the-list"></a>Model 3: Which Other Rules Are in the List
#
# Model 2 plus a term for each other rule in the list: when rule *j* is a companion, are the **others** followed more or less often than w/ a typical companion? Type balance is dropped, since the companions already set it.
#
# - Effects are vs the **average companion** (there are always *n* − 1 companions, so they can't be measured alone, & *n* isn't shown here for the same reason)
# - A **joint test** first: do companions matter at all?
# - **Holm correction:** testing ~40 companions one by one, about 2 would look significant by luck at 0.05. Holm ranks the p-values & multiplies each by the number of tests left (40, then 39, …), so a companion only counts as clear if it beats a stricter bar. That keeps the chance of even one false alarm at 5%. Clear ones are marked *

# %%
# Model 3: Model 2 plus which other rules share the list
# (the with_ columns always add up to n - 1, so one is left out as the reference & the effects get centered)
ref_with = f"with_{REF_RULE}"
with_terms = [c for c in WITH_COLS if c != ref_with and reg2[c].nunique() > 1]
# (balance is left out: the share of prohibitive companions is already set by which companions are present)
M3_BASE = [v for k, v in M2_TERMS.items() if k != "balance"]
m3 = fit_logit("passed ~ " + " + ".join(M3_BASE) + " + " + " + ".join(with_terms), reg2)
display(Markdown(f"**Model 3** fitted on {int(m3.nobs):,} checks"))

# Joint Wald test: do the other rules in the list matter at all?
joint = m3.wald_test(", ".join(f"{c} = 0" for c in with_terms), scalar=True)
jp = float(joint.pvalue)
display(Markdown(f"**Joint Wald test** (all {len(with_terms)} companion terms are zero): χ² = {float(joint.statistic):.1f}, "
                 f"p-value {fmt_p(jp)}. " + ("Which other rules are in the list **clearly matters**."
                 if jp < REG_ALPHA else "There's **no clear evidence** that which other rules are in the list matters.")))

# Each companion's effect vs the average companion, w/ Holm-adjusted p-values (for testing every companion)
with_ids = [int(c.split("_")[1]) for c in with_terms]
comp = centered_effects(m3, with_terms, REF_RULE, with_ids)
comp["p_holm"] = multipletests(comp["p_value"], method="holm")[1]
comp["label"] = [f"{r}  {RULES[r].name}" + ("  *" if p < REG_ALPHA else "") for r, p in zip(comp.index, comp["p_holm"])]
comp = comp.sort_values("log_odds")

forest(comp, "odds_ratio", "or_lo", "or_hi", "label",
       [SERIES[1] if p < REG_ALPHA else MUTED for p in comp["p_holm"]],
       "Odds ratio for the other rules when this one is in the list (log scale)",
       "Model 3: effect of sharing the list w/ each rule (* = clear after Holm)", ref=1.0, log=True,
       legend={"clear after Holm": SERIES[1], "not clear": MUTED})

flagged = comp[comp["p_holm"] < REG_ALPHA]
display(Markdown(
    "Clear after the Holm adjustment: " + (", ".join(
        f"{r.label.split()[1]} (OR {r.odds_ratio:.2f}, the rest followed {'less' if r.odds_ratio < 1 else 'more'} often)"
        for r in flagged.itertuples()) if len(flagged) else "none")))

display(pd.DataFrame({
    f"Odds ratio for the others ({CI_PCT} interval)": [fmt_ci(*r) for r in comp[["odds_ratio", "or_lo", "or_hi"]].to_numpy()],
    "p-value (same as average)": comp["p_value"].map(fmt_p),
    "Holm-adjusted p-value": comp["p_holm"].map(fmt_p),
    "Others followed": [verdict(p, e, "more often", "less often", 1.0).replace("no clear effect", "no clear difference")
                        for p, e in zip(comp["p_holm"], comp["odds_ratio"])],
}).set_axis(comp["label"].str.replace("  *", "", regex=False).rename("Rule in the list")))

# %% [markdown]
# ### <a id="model-4-effect-of-doubling-n-by-layout-type"></a>Model 4: Effect of Doubling *n* by Layout & Type
#
# Model 1 plus an extra **effect of doubling *n*** (1 → 2 → 4 → 8 …) for each non-baseline layout & for prescriptive rules. The per-*n* terms still carry the overall effect of *n*, so these only measure how a group's response to doubling **differs** from its reference's.
#
# - **Above 1:** each doubling moves this group's compliance **more upward** (or less downward) than the reference's
# - **Below 1:** **more downward** (or less upward)
# - **1:** the same as the reference

# %%
# Model 4: Model 1 plus extra slopes per doubling of n (log2 n), for each layout & for prescriptive rules
# (built as columns: log2 n for checks in that group, 0 for the reference group)
reg["log2n"] = np.log2(reg["n"])
SLOPES = {}
for i, l in enumerate(OTHERS):
    reg[f"slope_{i}"] = (reg["layout"] == l).astype(float) * reg["log2n"]
    SLOPES[f"slope_{i}"] = f"layout = {l} (vs {BASELINE})"
reg["slope_type"] = (reg["type"] == "prescriptive").astype(float) * reg["log2n"]
SLOPES["slope_type"] = "type = prescriptive (vs prohibitive)"

m4 = fit_logit(M1_FORMULA + " + " + " + ".join(SLOPES), reg)
display(Markdown(f"**Model 4** fitted on {int(m4.nobs):,} checks"))

# Extra effect of each doubling of n, vs the reference group (odds ratio; 1 = same effect)
ci = m4.conf_int(alpha=REG_ALPHA)
terms = list(SLOPES)
or_, lo, hi, p = np.exp(m4.params[terms]), np.exp(ci.loc[terms, 0]), np.exp(ci.loc[terms, 1]), m4.pvalues[terms]
display(pd.DataFrame({
    f"Extra effect of doubling n, odds ratio ({CI_PCT} interval)": [fmt_ci(a, b, c) for a, b, c in zip(or_, lo, hi)],
    "p-value (same effect as reference)": p.map(fmt_p).to_numpy(),
    "Effect of doubling n vs reference": [verdict(pv, e, "more upward", "more downward", 1.0)
                                          .replace("no clear effect", "no clear difference")
              for pv, e in zip(p, or_)],
}, index=pd.Index(SLOPES.values(), name="Group (vs reference)")))

# %% [markdown]
# ### <a id="model-5-rule-characteristics-scope-word-choice"></a>Model 5: Rule Characteristics (Scope & Word Choice)
#
# Model 1 plus scope & word choice next to type, & the companion mix (share of other rules that are formatting or implicit word choice) in place of type balance. Only a model w/ all three can separate them, since they overlap.
#
# **Different intervals.** Characteristics belong to rules, & there are only 40. So Model 5 groups intervals **by rule list & by rule** (two-way clustering), allowing for a different set of rules. Its intervals are usually wider; the last table shows the difference for type.
#
# - **Rule-level chart:** each rule's difficulty from Model 2, grouped by characteristic; the black bar is each group's average. Sideways spread is only to avoid overlap
# - **R² table:** how much of the difference between rules each grouping explains (*adjusted R²* discounts groupings w/ more categories)
# - **Model 5 chart & table:** like Model 1, vs prohibitive, global & explicit word choice
# - **Model 5b:** like Model 4, the extra effect of doubling *n* for each characteristic

# %%
# Rule-level view: Model 2's per-rule effects, grouped by each characteristic
rule_view = rule_fx.copy()
rule_view["scope"] = [SCOPE[r] for r in rule_view.index]
rule_view["word choice"] = [WORDING[r] for r in rule_view.index]
panels = [("type", TYPES, lambda g: TYPE_STYLE[g]["color"]), ("scope", SCOPES, GROUP_COLORS.get),
          ("word choice", WORDINGS, GROUP_COLORS.get)]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, gridspec_kw={"width_ratios": [2, 2, 3]})
for ax, (col, order, color) in zip(axes, panels):
    for i, grp in enumerate(order):
        vals = rule_view.loc[rule_view[col] == grp, "odds_ratio"]
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(vals))
        ax.scatter(i + jitter, vals, color=color(grp), s=36, edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.hlines(np.exp(np.log(vals).mean()), i - 0.3, i + 0.3, color=INK, lw=2, zorder=4)
    ax.set_xticks(range(len(order)), [g.replace(" word choice", "\nword choice") for g in order], fontsize=9)
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.set_title(col, fontsize=11)
    ax.grid(axis="x", visible=False)
axes[0].yaxis.set_major_locator(FixedLocator([v for v in (0.03, 0.1, 0.3, 1, 3, 10, 30, 100)]))
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].set_ylabel("Odds ratio vs the average rule (Model 2)")
fig.suptitle("How rules differ, grouped by characteristic (one dot per rule)", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
fig.text(0.01, 0.01, "Dots are spread sideways only so they don't overlap: horizontal position within a group means nothing.",
         ha="left", va="bottom", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()

# Share of the differences between rules that each set of characteristics explains
rv = rule_view.rename(columns={"word choice": "wording"})
sets = {"type": "C(type)", "scope": "C(scope)", "word choice": "C(wording)",
        "type + scope": "C(type) + C(scope)", "type + word choice": "C(type) + C(wording)",
        "type + scope + word choice": "C(type) + C(scope) + C(wording)"}
r2 = pd.DataFrame([{"characteristics": k, "groups": len(f.split("+")),
                    "R²": (fit := smf.ols(f"log_odds ~ {f}", data=rv).fit()).rsquared, "adjusted R²": fit.rsquared_adj}
                   for k, f in sets.items()]).set_index("characteristics")
display(Markdown(f"**Share of the differences between the {len(rv)} rules explained** (Model 2's log-odds)"))
display(r2.drop(columns="groups").round(3))

# %%
# Model 5: rule characteristics, w/ standard errors clustered by rule list AND by rule
M5_FORMULA = (f"passed ~ {F_N} + {F_LAYOUT} + {F_TASK} + {F_TYPE} + C(scope, Treatment('global')) + "
              f"C(wording, Treatment('explicit word choice')) + position + applicability10 + "
              f"share_fmt_others + share_impl_others")
groups2 = np.column_stack([pd.factorize(reg["rule_list"])[0], pd.factorize(reg["rule_id"])[0]])
m5 = fit_logit(M5_FORMULA, reg, groups2)
m5_tab = effects_table(m5)
display(Markdown(f"**Model 5** fitted on {int(m5.nobs):,} checks, standard errors clustered by rule list & by rule "
                 f"({reg['rule_id'].nunique()} rules)"))

# Chart: change in compliance for the rule characteristics & the companion mix
keep = ["type", "scope", "word choice", "companion mix"]
chart = m5_tab[m5_tab["factor"].isin(keep)]
forest(chart, "pp", "pp_lo", "pp_hi", "effect", chart["factor"].map(FACTOR_COLORS).tolist(),
       "Change in compliance (percentage points), other factors held fixed",
       f"Model 5: rule characteristics ({CI_PCT} intervals, clustered by rule list & rule)",
       legend={f: FACTOR_COLORS[f] for f in dict.fromkeys(chart["factor"])}, bounds="{:+.1f}")

# Summary in words
sg = lambda v: f"{v:+.1f}".replace("-", "−")
display(Markdown("**Rule characteristics, w/ everything else held fixed:**\n\n" + "\n".join(
    f"- **{r.effect}**: {sg(r.pp)} points ({sg(r.pp_lo)} to {sg(r.pp_hi)}), "
    f"{'a clear effect' if r.p_value < REG_ALPHA else 'no clear effect'} (p-value {fmt_p(r.p_value)})"
    for r in chart.itertuples())))

# Table: the characteristics in words & numbers
display(pd.DataFrame({
    f"Change in compliance, points ({CI_PCT} interval)": [fmt_ci(*r, digits=1, signed=True) for r in chart[["pp", "pp_lo", "pp_hi"]].to_numpy()],
    f"Odds ratio ({CI_PCT} interval)": [fmt_ci(*r) for r in chart[["odds_ratio", "or_lo", "or_hi"]].to_numpy()],
    "p-value (effect = 0)": chart["p_value"].map(fmt_p),
    "Effect": [verdict(p, e) for p, e in zip(chart["p_value"], chart["pp"])],
}).set_axis(chart["effect"].rename("Compared to the reference")))

# Wald tests: does each characteristic matter at all (all its terms zero)?
w5 = m5.wald_test_terms(skip_single=False, scalar=True).table
w5 = w5[[factor_of(i) in keep for i in w5.index]]
display(pd.DataFrame({"Terms": w5["df_constraint"].astype(int).to_numpy(), "Wald χ²": w5["statistic"].round(1).to_numpy(),
                      "p-value (no effect)": w5["pvalue"].map(fmt_p).to_numpy()},
                     index=pd.Index([pretty(i) if not i.startswith("C(") else factor_of(i) for i in w5.index],
                                    name="Characteristic")))

# Type in Model 1 vs Model 5: how much the intervals widen once the 40 rules are treated as the evidence
t_type = [t for t in m5.params.index if t.startswith("C(type")][0]
display(Markdown("**Type in Model 1 vs Model 5** (Model 1 clusters by rule list only; Model 5 also by rule, & holds scope & word choice fixed)"))
display(pd.DataFrame({f"Odds ratio ({CI_PCT} interval)": [fmt_ci(np.exp(m.params[t_type]), *np.exp(m.conf_int(alpha=REG_ALPHA).loc[t_type]))
                                                         for m in (m1, m5)],
                      "p-value": [fmt_p(m.pvalues[t_type]) for m in (m1, m5)]},
                     index=["Model 1", "Model 5"]))

# %%
# Model 5b: Model 5 plus an extra effect of doubling n for each characteristic
# (columns: log2 n for rules in that group, 0 for the reference group)
reg["log2n"] = np.log2(reg["n"])
SLOPES5 = {"slope5_presc": ("type", "prescriptive"), "slope5_local": ("scope", "local"),
           "slope5_impl": ("wording", "implicit word choice"), "slope5_fmt": ("wording", "formatting")}
for c, (col, grp) in SLOPES5.items():
    reg[c] = (reg[col] == grp).astype(float) * reg["log2n"]
m5b = fit_logit(M5_FORMULA + " + " + " + ".join(SLOPES5), reg, groups2)
ci5b = m5b.conf_int(alpha=REG_ALPHA)
refs = {"type": "prohibitive", "scope": "global", "wording": "explicit word choice"}
display(Markdown("**Model 5b: extra effect of doubling n, vs each characteristic's reference** (odds ratio; above 1 = more upward, below 1 = more downward)"))
display(pd.DataFrame({
    f"Extra effect of doubling n, odds ratio ({CI_PCT} interval)": [fmt_ci(np.exp(m5b.params[c]), np.exp(ci5b.loc[c, 0]), np.exp(ci5b.loc[c, 1]))
                                                        for c in SLOPES5],
    "p-value (same effect as reference)": [fmt_p(m5b.pvalues[c]) for c in SLOPES5],
    "Effect of doubling n vs reference": [verdict(m5b.pvalues[c], np.exp(m5b.params[c]), "more upward",
                                                  "more downward", 1.0).replace("no clear effect", "no clear difference")
                                 for c in SLOPES5],
}, index=pd.Index([f"{grp} (vs {refs[col]})" for col, grp in SLOPES5.values()], name="Group")))

# %% [markdown]
# ### <a id="comparing-the-models"></a>Comparing the Models
#
# Shared effects as odds ratios across Models 1–3: an effect that stays about the same doesn't depend on which rules were drawn (*n* & type aren't shown; balance is "—" in Model 3, which drops it).
#
# Fit: *pseudo R²* (higher = better) & *AIC* (lower = better, penalizes extra terms; only differences matter). Models 2 & 3 use slightly fewer checks, so their AIC isn't directly comparable.

# %%
# Shared effects across Models 1-3 (odds ratios), "—" where a model doesn't include the term
shared = [t for t in m1.params.index if t != "Intercept" and t in m2.params.index and factor_of(t) not in ("task", "n")]
compare = pd.DataFrame({name: [f"{np.exp(m.params[t]):.3f}" if t in m.params.index else "—" for t in shared]
                        for name, m in [("Model 1 (main)", m1), ("Model 2 (+ which rule)", m2),
                                        ("Model 3 (+ companions)", m3)]},
                       index=pd.Index([pretty(t) for t in shared], name="Odds ratio for"))
display(compare)

# Fit of each model
display(pd.DataFrame({"Checks": [f"{int(m.nobs):,}" for m in (m1, m2, m3, m4, m5)],
                      "Terms": [len(m.params) - 1 for m in (m1, m2, m3, m4, m5)],
                      "McFadden pseudo R²": [round(pseudo_r2(m), 4) for m in (m1, m2, m3, m4, m5)],
                      "AIC (lower = better)": [round(m.aic, 1) for m in (m1, m2, m3, m4, m5)]},
                     index=["Model 1: main factors", "Model 2: + which rule", "Model 3: + companions",
                            "Model 4: + effect of doubling n", "Model 5: rule characteristics"]))

# %% [markdown]
# ### <a id="extension-response-length"></a>Extension: Response Length
#
# Most rules can be broken anywhere in the text, so longer responses give them more chances to be broken. If length changes w/ *n*, part of the effect of *n* may run **through** length.
#
# Kept separate from Models 1–5 because length is chosen by the model in response to the prompt, not set beforehand: adding it to the main models would hide part of their effects. Here it's added on purpose, to ask **how much of the effect of *n* is left w/ length held fixed?**
#
# 1. **How length changed w/ *n*:** median & middle half of responses per layout, the change from *n* = 1, & the average change per doubling of *n*
# 2. **Model 6:** Model 2 plus log₂(words), so its effect reads per doubling of length
# 3. Each *n*, layout & applicability effect w/ & w/o length, & the **share explained by length** (100% = gone, 0% = unchanged, negative = it grows)
# 4. A chart of the *n* effects from both models
#
# This splits the effect into a part that goes along w/ length & a part that doesn't; it can't prove length is the cause.

# %%
# Response length (words) for every modeled check, as log2 so effects read per doubling
reg2["words"] = reg2["custom_id"].map(words)
reg2["log2_words"] = np.log2(reg2["words"].clip(lower=1))

# How response length changed w/ the rule count: median & middle half (25th-75th percentile) per layout
q = resp.groupby(["layout", "n"])["words"].quantile([0.25, 0.5, 0.75]).unstack()
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for l in LAYOUTS:
    t = q.loc[l]
    plot_line(ax, t.index, t[0.5], l, band=(t[0.25], t[0.75]))
style_n_axis(ax, "Response length (words)", pct=False, ylim=(0, None))
ax.set_title("Response length by number of rules (median; shading = middle half of responses)")
ax.legend(loc="best")
fig.tight_layout(); plt.show()

# Table: median length & its change from n = 1
med_words = q[0.5].unstack("layout").reindex(columns=LAYOUTS)
length_tab = pd.concat({"median words": med_words.round(0).astype(int),
                        f"change from n = {NS[0]}": (100 * (med_words / med_words.iloc[0] - 1)).round(0).astype(int).astype(str) + "%"},
                       axis=1)
display(length_tab)

# Average change in length per doubling of n: log2(words) on log2(n), per layout, clustered by rule list
dbl = []
for l in LAYOUTS:
    d = resp[resp.layout == l].copy()
    d["log2w"], d["log2n"] = np.log2(d["words"].clip(lower=1)), np.log2(d["n"])
    groups_l = pd.factorize(d["n"].astype(str) + "-" + d["seed"].astype(str))[0]
    f = smf.ols("log2w ~ log2n", data=d).fit(cov_type="cluster", cov_kwds={"groups": groups_l})
    lo_, hi_ = f.conf_int(alpha=REG_ALPHA).loc["log2n"]
    pct = lambda v: f"{100 * (2 ** v - 1):+.0f}%".replace("-", "−")
    dbl.append({"layout": l, f"change in length per doubling of n ({CI_PCT} interval)":
                f"{pct(f.params['log2n'])} ({pct(lo_)} to {pct(hi_)})"})
display(Markdown("**Average change in response length each time the number of rules doubles**"))
display(pd.DataFrame(dbl).set_index("layout"))

# Model 6: Model 2 plus response length
m6 = fit_logit("passed ~ " + " + ".join(M2_TERMS.values()) + " + log2_words", reg2)
display(Markdown(f"**Model 6** fitted on {int(m6.nobs):,} checks (the same as Model 2), McFadden pseudo R² = "
                 f"{pseudo_r2(m6):.3f} (Model 2: {pseudo_r2(m2):.3f})"))

# Effect of response length itself
ci6 = m6.conf_int(alpha=REG_ALPHA)
len_or = np.exp(m6.params["log2_words"])
display(Markdown(
    f"**Response length:** each doubling of a response's length multiplies the odds of a rule being followed by "
    f"**{fmt_ci(len_or, np.exp(ci6.loc['log2_words', 0]), np.exp(ci6.loc['log2_words', 1]), digits=3)}**, p-value "
    f"{fmt_p(m6.pvalues['log2_words'])}, w/ everything in Model 2 held fixed: "
    + ("longer responses follow their rules **less** often." if len_or < 1 and m6.pvalues["log2_words"] < REG_ALPHA
       else "longer responses follow their rules **more** often." if m6.pvalues["log2_words"] < REG_ALPHA
       else "no clear effect.")))

# n, layout & applicability effects w/ & w/o length held fixed
terms = [t for t in m2.params.index if factor_of(t) in ("n", "layout", "applicability")]
ci2 = m2.conf_int(alpha=REG_ALPHA)
share = 1 - m6.params[terms] / m2.params[terms]
display(pd.DataFrame({
    f"Odds ratio, Model 2 ({CI_PCT} interval)": [fmt_ci(np.exp(m2.params[t]), np.exp(ci2.loc[t, 0]), np.exp(ci2.loc[t, 1])) for t in terms],
    f"Odds ratio, Model 6: + length ({CI_PCT} interval)": [fmt_ci(np.exp(m6.params[t]), np.exp(ci6.loc[t, 0]), np.exp(ci6.loc[t, 1])) for t in terms],
    "Share explained by length": [f"{share[t]:.0%}" if m2.pvalues[t] < REG_ALPHA else "— (no clear effect in Model 2)" for t in terms],
}, index=pd.Index([pretty(t) for t in terms], name="Effect")))

# Chart: n effects (odds ratio vs n = 1) w/ & w/o length held fixed
n_terms = [t for t in terms if factor_of(t) == "n"]
n_vals = [int(re.search(r"\[T\.(\d+)\]", t).group(1)) for t in n_terms]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for m, name, color, ls in [(m2, "Model 2 (length not held fixed)", SERIES[0], "-"),
                           (m6, "Model 6 (length held fixed)", SERIES[1], "--")]:
    c = m.conf_int(alpha=REG_ALPHA).loc[n_terms]
    ax.plot([REF_N] + n_vals, [1] + list(np.exp(m.params[n_terms])), color=color, ls=ls, marker="o", mec=SURFACE,
            mew=1.5, label=name, zorder=3)
    ax.fill_between(n_vals, np.exp(c[0]), np.exp(c[1]), color=color, alpha=0.14, lw=0)
ax.set_yscale("log")
lo_v, hi_v = ax.get_ylim()
ax.yaxis.set_major_locator(FixedLocator([v for v in (0.5, 1, 1.5, 2, 3, 5, 10, 20, 30, 50, 100, 200)
                                         if lo_v <= v <= hi_v]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.axhline(1, color=MUTED, lw=1, ls=":")
ax.set_xticks(NS)
ax.set_xlabel("Number of rules in the prompt (n)")
ax.set_ylabel(f"Odds ratio vs n = {REF_N} (log scale)")
ax.set_title("Effect of the number of rules, w/ & w/o response length held fixed")
ax.legend(loc="upper left")
fig.tight_layout(); plt.show()

# Summary in words for the largest n
top = n_terms[-1]
display(Markdown(
    f"At **{pretty(top)}**, holding response length fixed changes the odds ratio from **{np.exp(m2.params[top]):.1f}** "
    f"to **{np.exp(m6.params[top]):.1f}**: "
    + (f"length accounts for about **{share[top]:.0%}** of the effect of n (in log-odds)." if share[top] >= 0 else
       f"the effect of n gets **stronger** w/ length held fixed (by about {-share[top]:.0%} in log-odds), so length "
       f"doesn't explain the effect of n here.")))
