"""
Prompt and parse VulnLLM-R, a 7B reasoning model fine-tuned for vulnerability
detection (UCSB, https://github.com/ucsb-mlsec/VulnLLM-R).

The model reads one user message, thinks step by step, and ends with:

```
## Final Answer
#judge: <yes/no>
#type: <CWE-xx or N/A>
```

It reports no line number. The `line` config of this library asks for one with
an extra constraint in the authors' prompt: this is outside what the model was
trained on, so its results are a separate config.

Import as:

from lib import vulnllm_lib as vulllib
"""

import hashlib
import logging
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm import tqdm

import helpers.hio as hio

from lib import findings_lib as finlib
from lib import llm_lib as llmlib

_LOG = logging.getLogger(__name__)

# #############################################################################
# Prompt
# #############################################################################

# Copied from `reasoning_user_prompt` in `vulscan/utils/sys_prompts.py` of
# ucsb-mlsec/VulnLLM-R (MIT license, commit 5357371), which the authors' test
# code (`vulscan/test/test.py`) fills for `UCSB-SURFI/VulnLLM-R-7B` without a
# system prompt and without `--use_policy`.
PROMPT_TEMPLATE = (
    "You are an advanced vulnerability detection model. "
    "Your task is to check if a specific vulnerability exists in a given "
    "piece of code. "
    "You need to output whether the code is vulnerable and the type of "
    "vulnerability present with cwe id (CWE-xx). \n"
    "\n"
    "## You are given the following code snippet:\n"
    "```\n"
    "{CODE}\n"
    "```\n"
    "\n"
    "\n"
    "{CWE_INFO}\n"
    "\n"
    "\n"
    "{REASONING} \n"
    "\n"
    "\n"
    "## Final Answer\n"
    "#judge: <yes/no>\n"
    "#type: <vulnerability type>\n"
    "\n"
    "## Additional Constraint:\n"
    "- If `#judge: yes`, then `#type:` **must contain exactly one CWE**.\n"
    "- If `#judge: yes`, the model must output **only the most probable "
    "CWE** related to the given code snippet.\n"
    "{ADDITIONAL_CONSTRAINT}\n"
    "\n"
    "## Example\n"
    "- If the code is vulnerable to a CWE-79, you should finally output:\n"
    "## Final Answer\n"
    "#judge: yes\n"
    "#type: CWE-79\n"
    "\n"
    "- If the code does not contain vulnerabilities related to the given "
    "CWE, you should finally output:\n"
    "## Final Answer\n"
    "#judge: no\n"
    "#type: N/A\n"
)

# The authors' eval code always uses this instruction (their `model_name`
# check is always true) and an empty CWE policy: the policy lists the true CWE
# of each test sample, which a blind benchmark cannot do.
REASONING = "You should STRICTLY structure your response as follows:"

# Added by the `line` config: numbered code and a location in the answer.
LINE_CONSTRAINT = (
    "- Each line of the code starts with its line number followed by `|`.\n"
    "- If `#judge: yes`, add a last line `#line: <number>` with the line of "
    "the statement that a fix must change."
)

CONFIGS = ("native", "line")

_FINAL_ANSWER = "## Final Answer"

# Keep the end of the reasoning as the explanation of a finding: the full text
# is in the raw responses.
_MAX_EXPLANATION_CHARS = 2000

_JUDGE_RE = re.compile(r"judge:[ \t]*([^\n]*)", re.IGNORECASE)
_TYPE_RE = re.compile(r"type:[ \t]*([^\n]*)", re.IGNORECASE)
_LINE_RE = re.compile(r"line:[ \t]*(\d+)", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>")


def build_messages(code: str, *, config: str = "native") -> List[Dict[str, str]]:
    """
    Build the chat messages asking VulnLLM-R to review one file.

    :param code: source of the file
    :param config: `native` (the authors' prompt) or `line` (numbered lines and
        a requested location)
    :return: a single user message, since the model is run without a system
        prompt
    """
    _check_config(config)
    if config == "line":
        shown = llmlib.number_lines(code)
        extra = LINE_CONSTRAINT
    else:
        shown = code.rstrip("\n")
        extra = ""
    prompt = PROMPT_TEMPLATE.format(
        CODE=shown,
        CWE_INFO="",
        REASONING=REASONING,
        ADDITIONAL_CONSTRAINT=extra,
    )
    messages = [{"role": "user", "content": prompt}]
    return messages


def get_prompt_version() -> str:
    """
    Return a short hash of the prompt text, stored with each run.
    """
    txt = PROMPT_TEMPLATE + REASONING + LINE_CONSTRAINT
    version = hashlib.sha1(txt.encode("utf-8")).hexdigest()[:8]
    return version


def _check_config(config: str) -> None:
    if config not in CONFIGS:
        raise ValueError(f"config={config!r} is not one of {CONFIGS}")


# #############################################################################
# Parsing
# #############################################################################


def parse_answer(
    text: str, *, case_file: str, agent: str, config: str = "native"
) -> Optional[List[Dict[str, Any]]]:
    """
    Convert a model answer into findings.

    Follows the authors' `extract_answer()`: read everything after the last
    `## Final Answer`, and accept a verdict that has exactly one of `yes` and
    `no`.

    :param text: raw model answer, reasoning included
    :param case_file: file the answer is about
    :param agent: name of the agent
    :param config: `native` or `line`
    :return: no finding for `no`, one finding for `yes` (with `NO_LINE` unless
        the `line` config got a line), or `None` if there is no valid verdict,
        e.g., the answer was cut before the final answer
    """
    _check_config(config)
    reasoning, _, answer = text.rpartition(_FINAL_ANSWER)
    judge_match = _JUDGE_RE.search(answer)
    if judge_match is None:
        return None
    judge = judge_match.group(1).lower()
    has_yes = "yes" in judge
    has_no = "no" in judge
    if has_yes == has_no:
        return None
    findings: List[Dict[str, Any]] = []
    if has_yes:
        type_match = _TYPE_RE.search(answer)
        cwe = finlib.extract_cwe([type_match.group(1)]) if type_match else None
        line = finlib.NO_LINE
        if config == "line":
            line_match = _LINE_RE.search(answer)
            line = int(line_match.group(1)) if line_match else finlib.NO_LINE
        explanation = _THINK_TAG_RE.sub("", reasoning).strip()
        finding = finlib.make_finding(
            case_file=case_file,
            agent=agent,
            line=line,
            cwe=cwe,
            explanation=explanation[-_MAX_EXPLANATION_CHARS:],
        )
        findings.append(finding)
    return findings


# #############################################################################
# Review
# #############################################################################


def review_cases(
    client: Any,
    case_map: pd.DataFrame,
    *,
    cases_dir: str,
    cache_dir: str,
    model: str,
    config: str,
    agent: str,
    max_tokens: int,
) -> Dict[str, Any]:
    """
    Ask the model to review each anonymized snippet and parse its answers.

    Every answer is cached in `cache_dir`, so a stopped run restarts for free.
    A snippet whose answer has no valid verdict is not counted as safe: it is
    listed in `failed`, so that the caller can leave it out of the scoring.

    :param client: `openai.OpenAI` client of the local server, or a stand-in
    :param case_map: table from `benchmark_lib.anonymize_benchmark()`
    :param cases_dir: dir with the anonymized snippets
    :param cache_dir: dir for the cached answers
    :param max_tokens: cap on the length of an answer, reasoning included
    :return: dict with:
        - `findings`: findings on case files with stripped line numbers
        - `reviewed`: case files with a valid verdict
        - `failed`: case files without one
        - `tokens_in`, `tokens_out`, `n_requests`: usage (cached answers add
          only to the tokens)
        - `n_truncated`: answers that used all `max_tokens`
        - `generation_seconds`: time spent on the requests sent
    """
    result: Dict[str, Any] = {
        "findings": [],
        "reviewed": [],
        "failed": [],
        "tokens_in": 0,
        "tokens_out": 0,
        "n_requests": 0,
        "n_truncated": 0,
        "generation_seconds": 0.0,
    }
    for row in tqdm(case_map.itertuples(index=False), total=len(case_map)):
        code = hio.from_file(os.path.join(cases_dir, row.case_file))
        # A reasoning model writes in prose, so do not ask for a JSON object.
        response = llmlib.call_with_cache(
            client,
            model=model,
            messages=build_messages(code, config=config),
            cache_file=os.path.join(cache_dir, row.case_file + ".json"),
            max_tokens=max_tokens,
            json_mode=False,
        )
        result["tokens_in"] += response["tokens_in"]
        result["tokens_out"] += response["tokens_out"]
        if not response["cached"]:
            result["n_requests"] += 1
            result["generation_seconds"] += response["seconds"]
        if response["tokens_out"] >= max_tokens:
            result["n_truncated"] += 1
        parsed = parse_answer(
            response["text"],
            case_file=row.case_file,
            agent=agent,
            config=config,
        )
        if parsed is None:
            _LOG.warning("No valid verdict in the answer for '%s'", row.case_file)
            result["failed"].append(row.case_file)
            continue
        result["findings"].extend(parsed)
        result["reviewed"].append(row.case_file)
    return result
