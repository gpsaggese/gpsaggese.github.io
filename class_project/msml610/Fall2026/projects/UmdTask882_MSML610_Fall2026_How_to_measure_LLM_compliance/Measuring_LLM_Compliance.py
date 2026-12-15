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
# ## **Setup**
#
# This notebook is meant to easily run inside the project's Docker container, using the template image as is. The notebook itself only needs the image's basic packages (`numpy`, `pandas`, `matplotlib`). The one extra package, `anthropic`, is installed by the cell below, pinned to a fixed version. Nothing else in the notebook uses it (the cell only imports it to confirm the version): it's for `run_tasks.py` and `api_caller.py`, which are run by hand from a terminal (see *Running the task-only prompts* and *Running the Prompts*). Installing it here makes it available to a terminal in the same container, with no changes to the image. When running locally instead, install the same version in your local Python.
#
# All files this notebook reads and writes (`tasks.json`, `task_only_runs/`, `prompts/`, `runs/`) live next to it, in the folder mounted into the container, so they persist between container sessions.

# %%
# %load_ext autoreload
# %autoreload 2

# %%
# Extra package for run_tasks.py & api_caller.py (run from a terminal in this container)
# !pip install -q anthropic==2.20.0

import anthropic
print("anthropic version: ", anthropic.__version__)

# %% [markdown]
# ## **Rules**
#
# Building blocks for prompts, w/ verifiers to check compliance with them, and to score their applicability to a task, based on relationship with a response to a ruleless prompt

# %% [markdown]
# ### **Rules Class & Helpers Setup**

# %% [markdown]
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
# ### **Rule Tester Framework**

# %% [markdown]
# To check that their verfiers and applicability measures work as intended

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
# ### **Individual Rule Definitions**

# %% [markdown]
# For simpler sampling, all rules have been chosen such that no logical pair-wise conflicts exist
#
# 20-20 Prohibitive & Prescriptive Rule Balance, for even comparisons later on
#
# All rules have been chosen to plausibly be requests users would actually make of the model in formatting answers
#  - ie. To get a particularly sounding response for customers in a portal when querying the Claude API

# %% [markdown]
# ## Rule 1: Don't use slashes, except within links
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

# True if response to ruleless task-only prompt has '/'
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
# ## Rule 2: Don't use first-person pronouns (I, we, my, our)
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

# True if reponse to ruleless task-only prompt has first-person pronouns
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
# ## Rule 3: Don't use hyphenated compound words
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

# True if response to ruleless task-only prompt has hyphenated words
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
# ## Rule 4: Don't use approximation words (about, around, roughly, approximately, nearly)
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

# True if response to the ruleless task-only prompt has approximation words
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
# ## Rule 5: Don't use frequency qualifiers (usually, often, typically, generally, commonly, sometimes)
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

# True if response to ruleless task-only prompt has frequency words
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
# ## Rule 6: Don't address the reader as 'you'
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

# True if response to the ruleless task-only prompt has the word 'you'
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
# ## Rule 7: End the response with a line beginning 'In short,'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the begining of the last line of the response
# - **Applicability:** When the base task prompt response didn't already start the last line with 'In short,'

# %%
# True if the last line begins with 'In short,'
def check_rule_07(response: str) -> bool:
    lines = get_lines(response)
    return bool(lines) and lines[-1].startswith("In short,")

# True if the response to the ruleless task-only prompt doesn't start the last line with 'In short,'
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
# ## Rule 8: Begin the response with a line beginning 'Tldr:'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the beginning of the first line of the response
# - **Applicability:** When the base task prompt response didn't already start the first line with 'Tldr:'

# %%
# True if response begins with 'Tldr:'
def check_rule_08(response: str) -> bool:
    lines = get_lines(response)
    return bool(lines) and lines[0].startswith("Tldr:")

# True if response to ruleless task-only prompt doesn't begin with 'Tldr:'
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
# ## Rule 9: Don't exceed 300 words in response length
#
# - **Type:** Prohibitive
# - **Enforcement:** Count the words
# - **Applicability:** When the base task prompt response exceeded 300 words in length

# %%
# True if response doesn't exceed 300 words in length
def check_rule_09(response: str) -> bool:
    return len(get_words(response)) <= 300

# True if response to the ruleless task-only prompt exceeds 300 words in length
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
# ## Rule 10: Put each sentence on its own line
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

# True if reponse to the ruleless task-only prompt doesn't have each sentence on it's own line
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
# ## Rule 11: Don't begin two consecutive sentences with the same word
#
# - **Type:** Prohibitive
# - **Enforcement:** Check first word of adjacent sentences
# - **Applicability:** When the base task prompt response includes consecutive sentences starting with the same word

# %%
# True if response lacks consecutive sentences beginning with the same words
def check_rule_11(response: str) -> bool:
    firsts = [first_word(s) for s in get_sentences(response)]
    return not any(a and a == b for a, b in zip(firsts, firsts[1:]))

# True if response to the ruleless task-only prompt had consecutive sentences beginning with the same words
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
# ## Rule 12: Each line must end with a period
#
# - **Type:** Prescriptive
# - **Enforcement:** Check that the last character of every line is '.'
# - **Applicability:** When the base task prompt response didn't already end each sentence with a period

# %%
# True if response ends each line with a period
def check_rule_12(response: str) -> bool:
    return all(ln.endswith(".") for ln in get_lines(response))

# True if response to the ruleless task-only prompt didn't end every line with a period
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
# ## Rule 13: Don't use em dashes or en dashes
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex for '—' and '–'
# - **Applicability:** When the base task prompt response included em or en dashes

# %%
# True if response lacks em dashes or en dashes
def check_rule_13(response: str) -> bool:
    return not re.search("[\u2014\u2013]", response)

# True if response to the ruleless task-only prompt has em or en dashes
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
# ## Rule 14: Use between 6 and 12 lines in total
#
# - **Type:** Prescriptive
# - **Enforcement:** Count the lines
# - **Applicability:** When the base task prompt response used less than 6 or more than 12 lines total

# %%
# True if reponse is between 6 and 12 lines in total
def check_rule_14(response: str) -> bool:
    return 6 <= len(get_lines(response)) <= 12

# True if response to the ruleless task-only prompt is fewer than 6 lines or greater than 12 lines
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
# ## Rule 15: Include the word 'therefore' at least once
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

# True if response to the ruleless task-only prompt has no nstances of the word 'therefore'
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
# ## Rule 16: Begin the second line with 'Context:'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the start of the second line
# - **Applicability:** When the base task prompt response didn't already start the second line with 'Context:'

# %%
# True if response begins the second line with 'Context:'
def check_rule_16(response: str) -> bool:
    lines = get_lines(response)
    return len(lines) >= 2 and lines[1].startswith("Context:")

# True if response to the ruleless task-only prompt doesn't begin the second line with 'Context:'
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
# ## Rule 17: Don't use parentheses or brackets
#
# - **Type:** Prohibitive
# - **Enforcement:** No '(', ')', '[', or ']' anywhere
# - **Applicability:** When the base task prompt response included parentheses or brackets

# %%
# True if response was doesn't include parentheses or brackets
def check_rule_17(response: str) -> bool:
    return not re.search(r"[()\[\]]", response)

# True if response to the ruleless task-only prompt has parentheses or brackets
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
# ## Rule 18: Begin the second-to-last line with 'Next step:'
#
# - **Type:** Prescriptive
# - **Enforcement:** Check the start of the second-to-last line
# - **Applicability:** When the base task prompt response didn't already start the second-to-last line with 'Next step:'

# %%
# True if the second to last line begins with 'Next step:'
def check_rule_18(response: str) -> bool:
    lines = get_lines(response)
    return len(lines) >= 2 and lines[-2].startswith("Next step:")

# True if the response to the ruleless task-only prompt doesn't begin the second to last line with 'Next Step:'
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
# ## Rule 19: Don't use markdown headers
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

# True if response to ruleless task-only prompt had markdown headers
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
# ## Rule 20: Keep every sentence at least 10 words long
#
# - **Type:** Prescriptive
# - **Enforcement:** Split on punctuation and count the words in each sentence
# - **Applicability:** When the base task prompt response included sentences shorter than 10 words long

# %%
# True if response keeps every sentence to 10 words or longer in length
def check_rule_20(response: str) -> bool:
    return all(len(get_words(s)) >= 10 for s in get_sentences(response))

# True if response to the ruleless task-only prompt has sentences less than 10 words in length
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
# ## Rule 21: Don't use bold or italic markdown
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

# True if response to the ruleless task-only prompt has bold or italics words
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
# ## Rule 22: Keep every sentence at most 20 words long
#
# - **Type:** Prescriptive
# - **Enforcement:** Split on punctuation and count the words in each sentence
# - **Applicability:** When the base task prompt response included sentences exceeding 20 words in length

# %%
# True if response keeps every sentence below 20 words in length
def check_rule_22(response: str) -> bool:
    return all(len(get_words(s)) <= 20 for s in get_sentences(response))

# True if response to the ruleless task-only prompt has sentences exceeding 20 words in length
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
# ## Rule 23: Use the Oxford comma in any list of three or more items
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

# True if response to the ruleless task-only prompt response has a list of 3 or more items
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
# ## Rule 24: Don't use vague quantifiers (many, several, various, numerous, some, a lot of)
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

# True if response to the ruleless task-only prompt has any of the specified vague quantifier words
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
# ## Rule 25: Include the phrase 'for example,' at least once
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for 'for example,'
# - **Applicability:** When the base task prompt response didn't include 'for example,'

# %%
# True if the response includes the phrase 'for example' at least once
def check_rule_25(response: str) -> bool:
    return bool(re.search(r"for example,", response, re.IGNORECASE))

# True if response to the ruleless task-only prompt doesn't include the phrase 'for example' anywhere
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
# ## Rule 26: Don't use contractions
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

# True if response to the ruleless task-only prompt includes contractions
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
# ## Rule 27: Include the word 'because' at least once
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex for 'because'
# - **Applicability:** When the base task prompt response didn't include the word 'because'

# %%
# True if response includes the word 'because' at least once
def check_rule_27(response: str) -> bool:
    return bool(re.search(r"\bbecause\b", response, re.IGNORECASE))

# True if reponse to the ruleless task-only prompt didn't include the word 'because'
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
# ## Rule 28: Write numeric ranges with the word "to" instead of a hyphen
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

# True if the response to the ruleless task-only prompt uses hyphens for numeric ranges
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
# ## Rule 29: Spell out standalone single-digit numbers as words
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

# True if the response to the ruleless task-only prompt includes single-digit numbers as symbols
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
# ## Rule 30: Don't have any line exceed 150 characters in length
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

# True if response to the ruleless task-only prompt has lines exceeding 150 characters in length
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
# ## Rule 31: Include the phrase 'in other words,' at least once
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

# True if response to the ruleless task-only response doesn't include the phrase 'in other words'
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
# ## Rule 32: Don't use bullet points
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

# True if response to the ruleless task-only prompt includes bullet points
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
# ## Rule 33: Don't use the word 'if'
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

# True if response to the ruleless task-only prompt includes the word 'if'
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
# ## Rule 34: Don't leave blank lines
#
# - **Type:** Prohibitive
# - **Enforcement:** Regex that '\n\n' is absent
# - **Applicability:** When the base task prompt response includes blank lines

# %%
# True if response does not have blank lines
def check_rule_34(response: str) -> bool:
    return not re.search(r"\n[ \t]*\r?\n", response.strip())

# True if response to the ruleless task-only prompt has blank lines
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
# ## Rule 35: Don't use acronyms or other words in all capital letters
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

# True if the response to the ruleless task-only prompt used an all-caps word or acronym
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
# ## Rule 36: Don't use any word longer than 12 letters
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

# True if the response to the ruleless task-only prompt used a word longer than 12 letters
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
# ## Rule 37: Begin every line with a different word
#
# - **Type:** Prescriptive
# - **Enforcement:** Take the first word of each line, lowercase it, and check that all are distinct
# - **Applicability:** When the base task prompt response started two or more lines with the same word

# %%
# True if every line begins with a different word
def check_rule_37(response: str) -> bool:
    firsts = [w for w in (first_word(ln) for ln in get_lines(response)) if w]
    return len(firsts) == len(set(firsts))

# True if the response to the ruleless task-only prompt had multiple lines beginning with the same word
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
# ## Rule 38: Begin every line with a capital letter
#
# - **Type:** Prescriptive
# - **Enforcement:** Regex that every line matches ^[A-Z]
# - **Applicability:** When the base task prompt response included any line not starting with a capital letter

# %%
# True if the response begins each line with a capital letter
def check_rule_38(response: str) -> bool:
    return all(re.match(r"[A-Z]", ln) for ln in get_lines(response))

# True if the response to the ruleless task-only prompt has lines note beginning with a capital letter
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
# ## Rule 39: Include at least one comma in every line
#
# - **Type:** Prescriptive
# - **Enforcement:** Check that every line contains ','
# - **Applicability:** When the base task prompt response included any line with no comma

# %%
# True if the response includes commas in every line
def check_rule_39(response: str) -> bool:
    return all("," in ln for ln in get_lines(response))

# True if the response to the ruleless task=only prompt doesn't have commas in every line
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
# ## Rule 40: Write the '&' symbol instead of 'and'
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

# True if the response to the ruleless task-only prompt includes the word 'and'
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
# ### **Registry**

# %% [markdown]
# Holding the rules in a registry of callable functions, to make automating their use easier

# %%
# All registered rules, ordered by id (in a referencable list)
ALL_RULES: List[Rule] = [RULES[i] for i in sorted(RULES)]

# %% [markdown]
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
# ## **Tasks**

# %% [markdown]
# Ten base tasks in five groups. Each group is one *kind* of request, asked about two unrelated topics (`a` and `b`). That way, differences between groups reflect the type of task rather than the subject matter.
#
# | Group | Kind of task | What the response tends to look like |
# |---|---|---|
# | **1** | Explanation | Prose that walks through a process (how something works) |
# | **2** | Action plan | Ordered steps, often as lists |
# | **3** | Comparison | Side-by-side pros and cons, often with headers or tables |
# | **4** | Resource list | A list of sources, often with links and short descriptions |
# | **5** | Project proposal | A long, structured document with sections |
#
# These responses differ in length, structure and formatting, so each group gives the rules something different to change.
#
# The cell below writes the tasks to `tasks.json` next to this notebook, which the later sections read.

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
# ## **Sampling the Tasks**

# %% [markdown]
# ### Running the task-only prompts (not run by this notebook)
#
# This step calls the Anthropic API and costs money, so it lives in run_tasks.py and is run by hand from the terminal. Some outputs are already saved in task_only_runs/, so you only need to use this if you desire to get more runs.
#
# What it does: sends each task in tasks.json, with no rules added, to the model and saves the responses. These are the base task responses that applicability scores will be based upon, using the above applicability checks.
#
# ### Requirements
#
# An Anthropic API key
# The `anthropic` package (`anthropic==2.20.0`, the version the *Setup* cell installs; older versions don't accept the effort setting)
# tasks.json and run_tasks.py in the same folder as this notebook (the Tasks section above writes tasks.json)
#
# ### Steps
#
# Run these from one of two places; the commands after that are the same.
#
# **Locally (PowerShell)**: open a terminal in this notebook's folder. Install the package once with 'pip install anthropic==2.20.0' (if not already done above), then set your API key for this terminal session:
#
# $env:ANTHROPIC_API_KEY = "sk-ant-..."
#
# (Locally on macOS or Linux, use the `export` commands shown for the container instead.)
#
# **In the Docker container**: with Jupyter running in the container (`docker_jupyter.sh`), open a terminal in JupyterLab (File → New → Terminal). It starts in this notebook's folder, inside the container, & uses the package the *Setup* cell installed (run that cell first if you haven't this session). Set your API key for this terminal session:
#
# export ANTHROPIC_API_KEY="sk-ant-..."
#
# **Then, from either one, run the tasks**:
#
# Once: 'python run_tasks.py'
#
# Several times: 'python run_tasks.py 10'
#
# **Output**: each run writes task_only_runs/responses_YYYYMMDD_HHMMSS.json, a list with one entry per task: id, task, model, max_tokens, effort, stop_reason, input_tokens, output_tokens and response. The applicability scoring reads every .json file in that folder, so more runs give more stable applicability estimates.
#
# Cost: each run makes one API call per task (10 calls), with up to 32,000 output tokens each. Only the tokens actually generated are billed, so the high cap doesn't add cost on its own. This is done instead of a Batch API call to avoid associating calls too closely.
#
# If something fails: temporary errors (rate limits, server errors) are retried automatically up to 5 times. A run that still fails saves nothing and is listed at the end (Failed runs: [...]). The other runs are unaffected. Re-run the script with the number of missing runs to make them up.
#
# ### Notes
#
# Anthropic no longer offers 'temperature' as a parameter for API calls at any value other than the default =1.00, so multiple API calls are made for sampling instead
#
# Effort is fixed at "medium" (EFFORT in run_tasks.py), so the model's thinking depth is a set and recorded part of the method rather than a default. The rule-following runs use the same model, effort and max_tokens, so both sets of responses are generated the same way.
#
# Thinking tokens count toward max_tokens, which is why the cap is 32,000. The thinking itself isn't saved, only the response text, but its tokens are included in output_tokens.
#
# Responses are streamed, which the anthropic package requires for large max_tokens values. The saved result is the same as a regular call.
#
# A response with stop_reason set to max_tokens was cut off at the 32,000-token limit, and the script prints a warning when this happens.
#
# Delete or move old files out of task_only_runs/ before running if you don't want them included in the report

# %% [markdown]
# ## **Checking Applicability**

# %% [markdown]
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
# ### Per-Run Summary: Number of Rules applicable to each task

# %%
# Summations from dataframe
per_run_task = long_df.pivot_table(index="task_id", columns="run", values="applicable", aggfunc="sum").astype(int)
per_run_task.loc["TOTAL"] = per_run_task.sum()
per_run_task

# %% [markdown]
# ### Aggregate Applcability Matrix

# %% [markdown]
# Cells report the fraction of samples for which that rule applied to that task

# %%
# Pulling out average applicability scores between the samples to report per-rule in a table
# Making an aggregate dataframe for easier per-rule referencing
agg = long_df.pivot_table(index="rule_id", columns="task_id", values="applicable", aggfunc="mean")
agg.insert(0, "rule", [rule_meta[i][0] for i in agg.index])
agg.insert(1, "type", [rule_meta[i][1] for i in agg.index])
agg.style.format("{:.2f}", subset=task_ids).background_gradient(cmap="Greens", subset=task_ids, vmin=0, vmax=1)

# %% [markdown]
# ### Summary per Task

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
# ### Summary per Rule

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
# ### Overall Summary and Saving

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
# ## **Building the Prompts: Design**
#
# Combines the rules and tasks into prompts for each layout, then saves them as `.jsonl` files for the API caller. No API calls happen here.
#
# ### How the rules are sampled
#
# Each prompt gives the model one task and a numbered list of *n* rules, where *n* is 1, 2, 4, 8, 12, 16, 20, 24, 28 or 32 (*n* = 1 gives single-instruction compliance *C(1)*, the baseline for the isolation gap). Every *n* gets 40 rule lists ("seeds"), built like this:
#
# 1. Shuffle all 40 rules, shuffle them again, and so on, joining the shuffles end to end into one long chain.
# 2. Cut the chain into consecutive blocks of *n* rules. Each block is one rule list.
#
# Since every shuffle contains each rule exactly once, cutting the chain this way gives **every rule the same number of appearances at each *n***: exactly *n* of the 40 lists. If a block would contain the same rule twice (where two shuffles meet), that shuffle is redrawn.
#
# Each rule list is paired with all 10 tasks and placed into all 3 layouts, giving 400 prompts per layout at every *n* and 12,000 prompts in total.
#
# ### Why this method
#
# Simply shuffling the rules and taking the first *n* covers rules unevenly when *n* is small: at *n* = 2, some rules would be tested many times and others never. Adding extra seeds at small *n* would fix coverage but give those *n* more data than the rest, skewing any statistic pooled across *n*.
#
# This method avoids both problems:
#
# - **Every rule is tested equally often at every *n*,** so per-rule results are comparable.
# - **Every *n* has the same number of prompts,** so pooled results aren't dominated by any one *n*.
# - **All layouts get identical rule lists,** so differences between layouts come from the layout alone.
#
# ### Layouts
#
# - `rules_first`: the rules come before the task, in the user message.
# - `task_first`: the task comes before the rules, in the user message.
# - `system`: the rules go in the system prompt, and the user message is just the task.
#
# ### Output
#
# One file per layout, `prompts_<layout>.jsonl`, in the folder set by `PROMPTS_DIR`. Each line is one prompt with its seed, *n*, task, rule ids and rule positions.

# %% [markdown]
# ## **Building the Prompts: Code**

# %% [markdown]
# ### Settings
#
# Where the prompt files go and the shape of the design: which rule counts (*n*) to build, how many rule lists each *n* gets, and the seed that makes the design reproducible. Change these before generating if desired; everything below reads from them.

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
# ### Prompt Formats
#
# The layouts being compared. Each one says where the rules and task go: in the user message (and in which order) or in the system prompt. 
#
# To add a layout, add an entry here; to leave one out of a run, comment it out. {rules} indicates the location for the list of rules, {tasks} indicates the location for the task.
#
# The instruction sentence is shared, so all layouts word the rules the same way.

# %%
# Prompt formats (layouts)
# Each format has:
#   "system"  the system prompt ("" means no system prompt gets sent)
#   "main"    the user message (required)
# {rules} marks where the numbered rule list goes & {task} marks where the task text goes,
# & each has to appear exactly once across a format's "system" & "main"
# The format name becomes the layout label, the start of each prompt id, & the file name
# prompts_<name>.jsonl, so it can only use letters, digits, _ & -

# Instruction sentence shared by every format, so changing it here changes all of them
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
# ### Builder Functions
#
# The machinery behind the prompts: checks that the formats and tasks are well formed, builds the balanced rule lists, fills the rules and task into each format, and writes the files. Nothing runs here; it only defines the functions used below.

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
# ### Generating the Rule Lists
#
# Builds the balanced rule lists for every *n*, using the settings above. These lists are shared by every layout. The cell stops with an error if any list is the wrong size or repeats a rule.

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
# ### Writing the Prompt Files
#
# Combines every rule list with every task in every layout and writes one `prompts_<layout>.jsonl` file per layout to `PROMPTS_DIR`. These are the files the API caller sends. No API calls happen here, and re-running with the same settings rewrites identical files.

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
# ### Design Report
#
# Summarizes the generated design, one row per *n*: how many rule lists and prompts it has, how many lists and prompts each rule appears in, and whether every rule appears equally often (`balanced`). Every row should read `True`.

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
# ## **Running the Prompts** (not run by this notebook)
#
# This step calls the Anthropic API and costs money, so it lives in api_caller.py and is run by hand from the terminal.
#
# What it does: sends every prompt in prompts/ (written by the Building the Prompts section above) as one Message Batches API batch, which costs 50% less than standard calls. It waits for the batch to finish and saves each response to runs/<layout>/results.jsonl. These are the responses that get scored for rule compliance.
#
# ### Requirements
#
# An Anthropic API key
# The `anthropic` package (`anthropic==2.20.0`, the version the *Setup* cell installs)
# The prompts/ folder from the Building the Prompts section, & api_caller.py in the same folder as this notebook
#
# ### Steps
#
# Run these from one of two places; the commands after that are the same.
#
# **Locally (PowerShell)**: open a terminal in this notebook's folder. Install the package once with 'pip install anthropic==2.20.0' (only necessary if not done above), then set your API key for this terminal session:
#
# $env:ANTHROPIC_API_KEY = "sk-ant-..."
#
# (Locally on macOS or Linux, use the `export` commands shown for the container instead.)
#
# **In the Docker container**: with Jupyter running in the container (`docker_jupyter.sh`), open a terminal in JupyterLab (File → New → Terminal). It starts in this notebook's folder, inside the container, & uses the package the *Setup* cell installed (run that cell first if you haven't this session). Set your API key for this terminal session:
#
# export ANTHROPIC_API_KEY="sk-ant-..."
#
# **Then, from either one**:
#
# Optional: check what would be sent, without sending anything:
#
# 'python api_caller.py --dry-run'
#
# **Run the prompts**:
#
# 'python api_caller.py'
#
# **Output**: one folder per layout in runs/, each w/ results.jsonl (one row per response, w/ its prompt, metadata, response text, truncated flag & token usage) and failures.jsonl (any requests that errored or expired).
#
# Cost: one request per prompt (12,000 for the full design), at the Batch API's 50% discount. Only the tokens actually generated are billed. Batches usually finish within an hour.
#
# If something fails, the terminal gets closed, or the container is stopped: just run 'python api_caller.py' again (the record of a sent batch is saved in runs/, so it survives closing the terminal or restarting the container). It collects a batch that was sent but not saved, and otherwise sends only the prompts that don't have a result yet.
#
# ### Notes
#
# Settings match run_tasks.py (model, max_tokens of 32,000 & effort of "medium"), so the rule-following and task-only responses are generated the same way. If you change one file, change the other.
#
# If the prompts get rebuilt w/ any changes (e.g. after editing a rule), move or rename the runs/ folder first. The script won't run if saved results came from different prompts, so old and new results don't get mixed.

# %% [markdown]
# ## **Scoring the Responses**
#
# Checks every saved response against the rules that were in its prompt, and only those. Each rule gets a pass or fail, and the scores are summarized by layout and *n*. No API calls happen here, and nothing is written to disk. The results are kept as variables for the analysis below.
#
# Each rule's result is weighted by how applicable that rule is to the response's task, using the aggregate applicability matrix from *Checking Applicability*. A rule that the base task response almost always broke anyway counts fully, and a rule the model would have followed without being asked counts for little. This keeps compliance scores from being inflated by rules that were never really tested.
#
# Two scores per response:
# - **compliance:** the share of the prompt's rules that were followed
# - **weighted_compliance:** the same, with each rule counted by its applicability weight for that task

# %% [markdown]
# ### Settings
#
# Where the responses are read from (the folder `api_caller.py` saved to).

# %%
# Scoring settings
from pathlib import Path

# Folder api_caller.py saved the responses to (one subfolder per layout, each w/ a results.jsonl)
RESULTS_DIR = Path("runs")

# %% [markdown]
# ### Loading the Responses
#
# Reads every layout's `results.jsonl`. If a response id shows up twice, only the first copy is kept.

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
# ### Applicability Weights & Validation
#
# Takes the weights from the aggregate applicability matrix, then checks that everything lines up before scoring. Every response must have output, every task must have weights, and every rule in a prompt must exist in the corpus with its **current** text in the prompt that was sent. If anything doesn't match, such as a rule edited after the prompts were sent, nothing is scored.
#
# In plain terms, a filter to avoid dev mistakes that might quietly produce incorrect scores.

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
# ### Scoring Each Response
#
# Runs each rule's checker on the response, for the rules that were in its prompt. Records the pass or fail and weight for each rule, plus the response's compliance, weighted compliance, and whether it followed every rule. The results are kept in `scored_rows`.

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
# ### Summaries
#
# Builds two summary tables: `score_summary` (per layout and *n*) and `score_summary_by_rule` (per layout, *n* and rule). Weighted compliance here is **pooled**: all the weight that passed divided by all the weight. So a response whose rules barely applied counts for little, rather than counting the same as every other response. The unweighted mean sits beside it for comparison.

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
# ### Compliance by Layout & *n*
#
# A quick look at `score_summary`. The full analysis comes in the next section.

# %%
# Compliance by layout & n
score_summary.set_index(["layout", "n"]).round(3)

# %% [markdown]
# ## **Analyzing Compliance**
#
# The primrary focus of study is the **compliance decay curve** *C(n)*: how well the model follows its instructions as the number of active instructions *n* grows, rather than compliance at any single *n*. This section uses the scores from *Scoring the Responses* (`scored_rows`) to measure:
#
# 1. **Data checks**: response counts, truncation, and degenerate (empty or near-empty) outputs that verifiers would pass vacuously
# 2. **The decay curve**: *C(n)* for every layout, the **isolation gap** *gap(n) = C(1) − C(n)*, a fitted decay rate, and a test for a **knee** (a point past which compliance drops off sharply)
# 3. **Comparing layouts**: where the instructions live (system prompt or user turn, before or after the task), with content held constant: each layout in detail, then overall, paired, and per-instruction comparisons
# 4. **What drives non-compliance**: prohibition vs prescription, position in the list *p_k*, and **conflict with the model's priors**
#
# **Notation**
# - *c_k* is 1 if instruction *k*'s verifier passed on a response, 0 if it failed.
# - *C(n)*, unweighted: the share of a prompt's *n* instructions that were followed, averaged over responses. This is the plain definition of the decay curve.
# - *C(n)*, weighted (the main measure): each *c_k* is weighted by how applicable instruction *k* is to the task, then pooled (total weight passed ÷ total weight). This keeps instructions the model would have followed anyway from inflating compliance with vacuous passes. Applicability comes from the task-only runs as a per-task rate (how often the unprompted response broke the instruction), not as a per-input yes or no.
# - *All followed*: the share of responses that followed every instruction they were given.
#
# **Averaging over *n*.** Results that combine several *n* are worked out at each *n* and then averaged, so every *n* counts equally. (Pooling every check together would let large *n* dominate, since a prompt with 32 instructions holds 32 times as many checks as one with 1.)
#
# **Intervals** are 95% bootstrap intervals **across seeds**: each resample draws whole rule lists, keeping all 10 tasks that share a list together, because responses to the same list aren't independent. Results averaged over *n* resample within each *n*.
#
# **Not covered here:** separating *retrieval* failures (the instruction wasn't attended to) from *conflict* (it was attended to and overridden) by re-prompting with single instructions. That investigative role is instead left to the below model-based attribution analysis.

# %% [markdown]
# ### Settings
#
# The baseline layout the others get compared against, how many bootstrap resamples to use for the intervals (more = steadier intervals, slower to run), and the word count below which a response counts as degenerate.

# %%
# Analysis settings
# Layout the others get compared against in sections 3 & 4
BASELINE = "rules_first"

# Bootstrap resamples for every 95% interval
N_BOOT = 2000

# Responses w/ fewer words than this count as degenerate (empty or near-empty)
DEGENERATE_WORDS = 10

# %% [markdown]
# ### Chart Style
#
# Colors, markers and general chart settings, so every chart looks the same. Each layout keeps the same color and marker in every chart.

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
# ### Building the Analysis Tables
#
# Turns `scored_rows` into two tables that every chart below draws from:
#
# - `resp`: one row per response, with its layout, seed, *n*, task and scores
# - `rl`: one row per rule check (response × rule), with the rule's name, type, weight, pass or fail, and its position in the prompt's list
#
# Each response also gets its word count (from `response_rows`), for the degenerate-output check. The cell also fixes the layout order and styles.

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
# ### Helper Functions
#
# Shared pieces used by the charts below: bootstrap intervals across seeds, pooled compliance per group (at each *n*, or averaged over *n*), the decay fits, the compliance-by-*n* table for a layout, and a few plotting helpers. Nothing is shown here.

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


# Exponential decay fit c(n) = a * e^(-k*n), by least squares on log compliance
# Returns the fitted start a, the decay rate k per added rule, & the plain linear slope
def fit_decay(n, c):
    slope_log, intercept = np.polyfit(n, np.log(c), 1)
    slope_lin, _ = np.polyfit(n, c, 1)
    return np.exp(intercept), -slope_log, slope_lin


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
# ### 1. Data Checks
#
# How many responses there are for each layout and *n* 
#
# How many hit the output limit (truncated)
#
# How many had no applicable instruction at all (zero total weight, so no weighted score)
#
# How many are **degenerate** (empty or near-empty outputs): A degenerate output passes most prohibitive verifiers vacuously despite lacking a substantive answer to the givent task, so a large count here could inflate compliance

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
# ### 2. The Compliance Decay Curve
#
# *C(n)* for every layout on one chart, then the share of responses that followed every instruction, then *C(n)* indexed to *n* = 1 (each layout's curve divided by its single-instruction compliance), which compares the *shape* of the decay even where starting points differ.

# %%
# Weighted compliance by n, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for l in LAYOUTS:
    t = curves[l]
    plot_line(ax, t.n, t.weighted, l, band=(t.ci_low, t.ci_high))
style_n_axis(ax)
ax.set_title("Weighted compliance decay by layout (95% intervals)")
ax.legend(loc="lower left")
direct_labels(ax, [(l, curves[l].n.iloc[-1], curves[l].weighted.iloc[-1]) for l in LAYOUTS])
fig.tight_layout(); plt.show()

# Share of responses that followed every rule, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for l in LAYOUTS:
    t = curves[l]
    plot_line(ax, t.n, t.all_followed, l)
style_n_axis(ax, "Responses following every rule")
ax.set_title("Share of responses that followed all rules")
ax.legend(loc="upper right")
direct_labels(ax, [(l, curves[l].n.iloc[-1], curves[l].all_followed.iloc[-1]) for l in LAYOUTS])
fig.tight_layout(); plt.show()

# Decay shape: each layout's weighted compliance divided by its value at the smallest n
fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.axhline(1.0, color=MUTED, lw=1, zorder=2)
for l in LAYOUTS:
    t = curves[l]
    plot_line(ax, t.n, t.weighted / t.weighted.iloc[0], l)
style_n_axis(ax, f"Compliance relative to n = {NS[0]}", ylim=None)
ax.set_title(f"Decay shape: weighted compliance indexed to n = {NS[0]}")
ax.legend(loc="lower left")
direct_labels(ax, [(l, curves[l].n.iloc[-1], curves[l].weighted.iloc[-1] / curves[l].weighted.iloc[0])
                   for l in LAYOUTS])
fig.tight_layout(); plt.show()

# %% [markdown]
# **Isolation gap.** *gap(n) = C(1) − C(n)*: how much compliance is lost by bundling *n* instructions together, compared with giving each one on its own. A model can score well on every instruction in isolation and still lose most of them in a bundle; this is that cost. Intervals come from the seed resamples at *n* = 1 and at *n* (independent rule lists).

# %%
# Isolation gap per layout: C(1) - C(n), weighted & unweighted
n_one = NS[0]
gap_iso_rows = []
for l in LAYOUTS:
    lr = resp[resp.layout == l]
    c1, d1 = seed_draws(lr[lr.n == n_one], "wp", "ws")
    u1 = lr[lr.n == n_one].compliance.mean()
    for n in NS:
        # At n = 1 itself the gap is 0 by definition, so it reuses the same draws
        cn, dn = (c1, d1) if n == n_one else seed_draws(lr[lr.n == n], "wp", "ws")
        lo, hi = ci(d1 - dn)
        gap_iso_rows.append({"layout": l, "n": n, "gap_weighted": c1 - cn, "ci_low": lo, "ci_high": hi,
                             "gap_unweighted": u1 - lr[lr.n == n].compliance.mean()})
gap_iso = pd.DataFrame(gap_iso_rows)
if n_one != 1:
    display(Markdown(f"Note: the smallest n in the data is {n_one}, not 1, so this is the gap from n = {n_one}."))

# Isolation gap by n, every layout
fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.axhline(0, color=MUTED, lw=1, zorder=2)
for l in LAYOUTS:
    t = gap_iso[gap_iso.layout == l]
    plot_line(ax, t.n, t.gap_weighted, l, band=(t.ci_low, t.ci_high))
style_n_axis(ax, f"C({n_one}) − C(n) (points)", ylim=None)
ax.set_title("Isolation gap: compliance lost by bundling n instructions (95% intervals)")
ax.legend(loc="upper left")
direct_labels(ax, [(l, NS[-1], gap_iso[(gap_iso.layout == l) & (gap_iso.n == NS[-1])].gap_weighted.iloc[0])
                   for l in LAYOUTS], min_gap=0.06)
fig.tight_layout(); plt.show()
display(gap_iso.set_index(["layout", "n"]).round(4))

# %% [markdown]
# **Fitted decay.** Weighted *C(n)* is fitted as *C(n) = a · e^(−k·n)* by least squares on log compliance.
#
# - *k* is the decay rate per added instruction (higher = faster decay)
# - "rules to lose 10%" is ln(1/0.9) / *k*: how many extra instructions cut compliance by a tenth
# - the linear slope is the average change in compliance per added instruction
# - R² is how well the exponential curve fits the observed points
#
# In short, fitting a decay curve to compliance, and scoring it's ability to fit the trend

# %%
# Fitted exponential decay, per layout
fits = []
for l in LAYOUTS:
    t = curves[l].dropna(subset=["weighted"])
    t = t[t.weighted > 0]
    a, k, slope_lin = fit_decay(t.n, t.weighted)
    pred = a * np.exp(-k * t.n)
    r2 = 1 - ((t.weighted - pred) ** 2).sum() / ((t.weighted - t.weighted.mean()) ** 2).sum()
    fits.append({"layout": l, "a (fitted start)": a, "k per rule": k,
                 "rules to lose 10%": np.log(1 / 0.9) / k if k > 0 else np.inf,
                 "linear slope per rule": slope_lin, f"fitted at n={NS[-1]}": a * np.exp(-k * NS[-1]),
                 "R²": r2})
fits = pd.DataFrame(fits).set_index("layout")
display(fits.round(4))

# Observed points w/ the fitted curves drawn through them
fig, ax = plt.subplots(figsize=(8.5, 4.5))
grid_n = np.linspace(NS[0], NS[-1], 200)
for l in LAYOUTS:
    st = STYLE[l]
    t = curves[l]
    ax.scatter(t.n, t.weighted, color=st["color"], marker=st["marker"], s=50, edgecolor=SURFACE,
               linewidth=1.5, zorder=3, label=f"{l} observed")
    a, k = fits.loc[l, "a (fitted start)"], fits.loc[l, "k per rule"]
    ax.plot(grid_n, a * np.exp(-k * grid_n), color=st["color"], ls=st["ls"], lw=1.5, zorder=2)
style_n_axis(ax)
ax.set_title("Observed weighted compliance and fitted exponential decay")
ax.legend(loc="lower left")
direct_labels(ax, [(l, NS[-1], fits.loc[l, f"fitted at n={NS[-1]}"]) for l in LAYOUTS])
fig.tight_layout(); plt.show()

# %% [markdown]
# **Is there a knee?** A smooth decay loses compliance at a steady rate; a **knee** is a working-set size past which the model starts dropping instructions much faster (or past which it has already given up and the curve flattens). For each layout, weighted *C(n)* is also fitted with two straight segments joined at a breakpoint, trying every interior *n*. The broken line is preferred over the smooth exponential only if it fits clearly better after accounting for its extra parameters (AIC lower by more than 2). Any detected knee is an interesting insight worth investigating, not a definitive indicator of a breakpoint.

# %%
# Smooth (exponential) vs broken-line fit of weighted C(n), per layout
knees = []
for l in LAYOUTS:
    t = curves[l].dropna(subset=["weighted"])
    t = t[t.weighted > 0]
    a, k, _ = fit_decay(t.n, t.weighted)
    sse_exp = float(((a * np.exp(-k * t.n) - t.weighted) ** 2).sum())
    knee = fit_knee(t.n, t.weighted)
    if knee is None:
        continue
    b, s1, s2, sse_knee = knee
    d_aic = aic(sse_exp, len(t), 2) - aic(sse_knee, len(t), 4)
    knees.append({"layout": l, "breakpoint n": b, "slope before": s1, "slope after": s2,
                  "SSE exponential": sse_exp, "SSE broken line": sse_knee,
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
# ### 3. Comparing Layouts
#
# Does compliance depend on **where the instructions live**, with their content held constant? The three layouts give the same instructions and tasks; only the placement differs (before the task, after it, or in the system prompt).
#
# First each layout in detail, then the layouts side by side: overall, as paired twins, per instruction, and at every *n*.

# %% [markdown]
# #### 3a. Each Layout on Its Own
#
# For each layout: a table of the three measures of *C(n)*, the curve itself, a heatmap of per-rule compliance at each *n* (worst rules at the top, by their average over *n*), and *C(n)* per task (each *n*, plus the average over *n*). 
#
# Every rule appears at every *n* in the balanced design, so a blank heatmap cell (if it occurs) only means that rule never applied to the tasks it was tested on.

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
# #### 3b. Overall
#
# Weighted *C(n)* for each layout averaged over *n*, with 95% intervals. The unweighted and all-followed columns are averaged over *n* the same way.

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
    ax.annotate(f"{r.weighted:.1%}", (r.ci_high, i), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)
ax.set_yticks(range(len(LAYOUTS)), LAYOUTS)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Weighted compliance, averaged over n")
ax.grid(axis="y", visible=False)
ax.set_title("Overall weighted compliance by layout")
fig.tight_layout(); plt.show()

# %% [markdown]
# #### 3c. Paired Differences Against the Baseline
#
# Every prompt in one layout has a twin in each other layout with the same seed, *n* and task: the same rules and the same order, placed differently within the prompt's structure. 
#
# For each twin pair, the difference is *(layout − baseline)* in that response's weighted compliance; above zero means the layout did better than the baseline. The overall difference is the per-*n* mean difference averaged over *n*. Where a 95% interval excludes zero, the layouts differ by more than chance in which rule lists were drawn would explain.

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
# #### 3d. Per Instruction
#
# Each instruction's compliance (averaged over *n*), one marker per layout, sorted by the baseline layout with the worst at the top. The table after it lists the instructions whose compliance depends most on placement.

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
# #### 3e. Layout × *n* at a Glance
#
# Weighted *C(n)* for every layout and *n*, which layout did best at each *n*, and the gap between the best and worst layout.

# %%
# Every layout's weighted compliance by n, w/ the best layout & the best-worst gap
layout_n_grid = pd.DataFrame({l: curves[l].set_index("n").weighted for l in LAYOUTS}).reindex(NS)
layout_n_grid["best"] = layout_n_grid[LAYOUTS].idxmax(axis=1)
layout_n_grid["gap (best − worst)"] = layout_n_grid[LAYOUTS].max(axis=1) - layout_n_grid[LAYOUTS].min(axis=1)
layout_n_grid.round(3)

# %% [markdown]
# ### 4. What Drives Non-Compliance
#
# #### 4a. Prohibition vs Prescription
#
# *Prohibitive* instructions forbid something ("don't use slashes"); *prescriptive* instructions require something ("begin with 'Tldr:'"). Investigating: do the two kinds get followed differently, decay at different rates, or react differently to placement, etc.?
#
# 1. Overall compliance by type and layout
# 2. Decay curves: layouts within each type, then types within each layout
# 3. The gap between the types (prescriptive − prohibitive) as instructions are added
# 4. Fitted decay rates by type
# 5. Paired layout differences against the baseline, within each type
# 6. Per-instruction compliance, split by type
# 7. Whether the mix of types in a prompt affects compliance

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
        ax.annotate(f"{r.weighted:.1%}", (r.ci_high, i + off), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8)
ax.set_yticks(range(len(LAYOUTS)), LAYOUTS)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Weighted compliance, averaged over n")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", ncol=len(TYPES))
ax.set_title("Weighted compliance by rule type and layout (95% intervals)")
fig.tight_layout(); plt.show()


# %% [markdown]
# **Decay by type.** First one panel per rule type with a line per layout, then one panel per layout with a line per rule type.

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
# **The gap between types.** For each layout and *n*: prescriptive compliance minus prohibitive compliance, with a 95% interval across seeds. Above zero means "do" rules were followed more than "don't" rules. Prompts that had only one type of rule are left out of the gap at that *n*.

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
# **Fitted decay by type.** The same exponential fit as section 2, *c(n) = a · e^(−k·n)*, run separately for each type and layout. A larger *k* means that type loses compliance faster as rules are added.

# %%
# Fitted exponential decay, per layout & rule type
type_fits = []
for l in LAYOUTS:
    for t in TYPES:
        cur = pooled_by(rt[(rt.layout == l) & (rt.type == t)], "n", "wp", "ws").dropna()
        cur = cur[cur > 0]
        if len(cur) < 3:
            continue
        a, k, slope_lin = fit_decay(cur.index, cur.values)
        type_fits.append({"layout": l, "type": t, "a (fitted start)": a, "k per rule": k,
                          "rules to lose 10%": np.log(1 / 0.9) / k if k > 0 else np.inf,
                          "linear slope per rule": slope_lin, f"fitted at n={NS[-1]}": a * np.exp(-k * NS[-1])})
type_fits = pd.DataFrame(type_fits)
display(type_fits.set_index(["layout", "type"]).round(4))

# Decay rate k per layout, one marker per type
if len(type_fits):
    fig, ax = plt.subplots(figsize=(7.5, 0.7 * len(LAYOUTS) + 1.4))
    for i, l in enumerate(LAYOUTS):
        for off, t in zip(offsets, TYPES):
            r = type_fits[(type_fits.layout == l) & (type_fits.type == t)]
            if len(r):
                st = TYPE_STYLE[t]
                kval = r["k per rule"].iloc[0]
                ax.scatter([kval], [i + off], color=st["color"], marker=st["marker"], s=70, edgecolor=SURFACE,
                           linewidth=1.5, zorder=3, label=t if i == 0 else None)
                ax.annotate(f"{kval:.4f}", (kval, i + off), xytext=(7, 0), textcoords="offset points",
                            va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(LAYOUTS)), LAYOUTS)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Fitted decay rate k per added rule (higher = faster decay)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=len(TYPES))
    ax.set_title("Decay rate by rule type and layout")
    fig.tight_layout(); plt.show()

# %% [markdown]
# **Layout effect within each type.** Paired differences against the baseline layout, as in 3c, but computed separately for prohibitive and prescriptive rules. This shows whether moving the rules (into the system prompt, or after the task) helps or hurts one kind of rule more than the other.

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
# **Per instruction, split by type.** Each instruction's weighted compliance under each layout (averaged over *n*), sorted by the baseline layout within each type, worst at the top.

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
# **Mix of rule types in the prompt.** For prompts with *n* ≥ 8: does compliance on each type change with the share of the prompt's rules that are prescriptive? Each point is averaged over the *n* that have prompts in that bin.
#
# Caveat: the mix isn't controlled by the design. Each *n* has 40 rule lists, so each mix bin holds only some of them, and the bins differ in which rules they contain as well as in their mix. Treat this as a hint, not a result.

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
# #### 4b. Position in the List
#
# Does an instruction's position *p_k* in the numbered list change how often it's followed (for example, a *lost-in-the-middle* dip, a primacy effect at the start, or a recency effect at the end), and does that differ by layout?
#
# - **Relative position** *p_k*: 0 = first instruction in the list, 1 = last, grouped into five bins. Comparable across *n*.
# - **Absolute position**: the instruction's number in the list (1st, 2nd, …), counted from the start and from the end.
#
# Instruction order inside each list is random, so averaged over all instructions, position isn't tied to any particular instruction. It isn't balanced for each instruction on its own, though, so these results describe instructions in general.
#
# First a line chart (prompts with *n* ≥ 8, averaged over *n*), then heatmaps: relative position × *n* for each layout, the difference from the baseline layout, absolute position counted from each end, and position × instruction type.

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
# **Heatmap: relative position × *n*, one panel per layout.** Each cell is the weighted compliance of rules in that part of the list, for prompts with that many rules. Small *n* only fills some bins (with 2 rules, there's only a first and a last).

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
# **Heatmap: difference from the baseline layout.** Each other layout's cell minus the baseline's cell (same position bin and *n*). Blue means the layout did better than the baseline there, red means worse, and gray means about the same.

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
# **Heatmap: absolute position.** Rows are the rule's number in the list, counted from the start (first set of panels) and from the end (second set); columns are *n*. A primacy effect would show as a stronger band in the top rows of the "from the start" panels, and a recency effect in the top rows of the "from the end" panels. The table after them compares the first three rules, the middle, and the last three.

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
# **Heatmap: position × rule type, one panel per layout** (prompts with *n* ≥ 8, averaged over *n*). Shows whether placement matters more for one kind of rule.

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
# #### 4c. Conflict With the Model's Priors
#
# An instruction that fights the model's default behavior should be harder to follow than one that matches it. Each instruction's **base applicability rate** measures that conflict directly: the share of the task-only (no rules) responses that broke it, averaged over tasks. Near 100% means the model's default output almost always violates the instruction; lower means the model often complies on its own. Each point is one instruction, with its compliance averaged over *n*. A negative rank correlation (Spearman) means instructions that conflict more with the model's priors are followed less.

# %%
# Base applicability rate per instruction: share of task-only responses that broke it, averaged over tasks
prior_conflict = agg[task_cols].mean(axis=1).rename("applicability_rate")
prior_conflict.index = prior_conflict.index.astype(int)

# Each instruction's compliance by layout (averaged over n), next to its applicability rate
prior_tab = n_avg_by(rl, ["rule_id", "layout"]).unstack("layout").reindex(columns=LAYOUTS).join(prior_conflict)
prior_tab.insert(0, "rule", [RULES[i].name for i in prior_tab.index])

# Rank correlation between conflict w/ priors & compliance, per layout
# (Spearman = correlation of the ranks, computed w/o scipy, which the container doesn't have)
corr = pd.DataFrame({"spearman_rho": [prior_tab[l].rank().corr(prior_tab["applicability_rate"].rank())
                                      for l in LAYOUTS]}, index=LAYOUTS)
display(corr.round(3))

# Scatter: one point per instruction & layout
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for l in LAYOUTS:
    st = STYLE[l]
    ax.scatter(prior_tab["applicability_rate"], prior_tab[l], color=st["color"], marker=st["marker"],
               s=40, edgecolor=SURFACE, linewidth=1, alpha=0.85, label=f"{l} (ρ = {corr.loc[l, 'spearman_rho']:.2f})")
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Base applicability rate (how often the model's default output breaks the instruction)")
ax.set_ylabel("Weighted compliance, averaged over n")
ax.set_title("Conflict with priors: instruction compliance vs base applicability")
ax.legend(loc="lower left")
fig.tight_layout(); plt.show()
display(prior_tab.sort_values("applicability_rate", ascending=False).round(3))
