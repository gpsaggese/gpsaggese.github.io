"""
Minimal LangGraph agent: analyze -> verify -> emit, on a small local model.

Plain prompted JSON (no function calling), because a 4B model is unreliable at
tool calls. Each LLM node retries once on unparseable output; a second failure
sets `status = "parse_error"` and the snippet yields no findings but is
reported as a parse error, never as "not flagged".

Import as:

from lib import qwen_agent_lib as qwenlib
"""

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional, TypedDict

import openai
from langgraph.graph import END, START, StateGraph

from lib import findings_lib as finlib
from lib import llm_lib as llmlib

_LOG = logging.getLogger(__name__)

STATUS_OK = "ok"
STATUS_PARSE_ERROR = "parse_error"

ANALYZE_SYSTEM = """You are a senior application security reviewer.
Report only real, exploitable security vulnerabilities in the Python file.
Do not report style issues. If the file is safe, return an empty list."""

ANALYZE_USER = """Review the Python file below. Each line starts with its line
number followed by `|`.

Answer with one JSON object and nothing else:
{{"findings": [{{"line": <int>, "cwe": <int>, "severity": "critical|high|medium|low",
"explanation": "<why it is exploitable>"}}]}}

File:
{numbered_code}"""

VERIFY_USER = """Below is a Python file and a list of candidate vulnerabilities
found by a reviewer. For each candidate decide if it is a REAL, exploitable
vulnerability (user-controlled data reaches a dangerous sink with no effective
protection) or a FALSE POSITIVE (input is validated, parameterized, constant,
or not attacker-controlled).

Answer with one JSON object and nothing else:
{{"verdicts": [{{"id": <int>, "real": true|false, "reason": "<short>"}}]}}

File:
{numbered_code}

Candidates:
{candidates}"""


# Narrow, single-category checks used by the sweep node (ablation A1).
SWEEP_CHECKS = {
    "injection": (
        "INJECTION: SQL injection (CWE-89), OS command injection (CWE-78), "
        "code/eval injection (CWE-94/95), template injection, XSS (CWE-79), "
        "unsafe XML/XXE (CWE-611)"
    ),
    "access-control": (
        "ACCESS CONTROL: missing authentication/authorization (CWE-862/306), "
        "IDOR (CWE-639), path traversal (CWE-22), SSRF (CWE-918), open redirect "
        "(CWE-601), CSRF (CWE-352)"
    ),
    "crypto": (
        "CRYPTOGRAPHY: weak hash for passwords such as md5/sha1 (CWE-327/328), "
        "hardcoded secrets or keys (CWE-798), insecure randomness for tokens "
        "(CWE-330), disabled TLS verification (CWE-295), weak ciphers/ECB"
    ),
    "deserialization": (
        "DESERIALIZATION: pickle/marshal loads (CWE-502), yaml.load without "
        "SafeLoader (CWE-502), unsafe object loading of untrusted data"
    ),
}

SWEEP_USER = """Check the Python file below for ONE category only. Ignore every
other kind of issue.

Category: {category}

Report a finding only if user-controlled data (or a hardcoded secret / weak
primitive, for crypto) clearly reaches the dangerous operation. If this
category does not apply, return an empty list. Each line starts with its line
number followed by `|`.

Answer with one JSON object and nothing else:
{{"findings": [{{"line": <int>, "cwe": <int>, "severity": "critical|high|medium|low",
"explanation": "<why it is exploitable>"}}]}}

File:
{numbered_code}"""

SOFT_VERIFY_USER = """Below is a Python file and a list of candidate
vulnerabilities found by a reviewer. Reject a candidate ONLY if it is a CLEAR
false positive: the flagged code is plainly safe (input is constant, validated
against an allow-list, parameterized, escaped, or not attacker-controlled), or
the described issue does not exist in the code. If you are unsure, keep it.

Answer with one JSON object and nothing else:
{{"verdicts": [{{"id": <int>, "real": true|false, "reason": "<short>"}}]}}

File:
{numbered_code}

Candidates:
{candidates}"""

LOCALIZE_USER = """The Python file below contains a confirmed vulnerability:

{candidate}

Pin it down precisely. `line` is the single line of the statement that a fix
must change (the dangerous sink or the missing check). `cwe` is the most
specific CWE id for the root cause (e.g. 89 SQL injection, 78 command
injection, 79 XSS, 22 path traversal, 502 deserialization, 327 weak crypto,
798 hardcoded credentials, 639 IDOR, 862 missing authorization, 918 SSRF,
611 XXE, 94 code injection). Each line starts with its line number followed by
`|`.

Answer with one JSON object and nothing else:
{{"line": <int>, "cwe": <int>}}

File:
{numbered_code}"""


# #############################################################################
# Prompting matrix: CoT and few-shot (hand-written, NOT from the benchmark)
# #############################################################################

ANALYZE_USER_COT = """Review the Python file below. Each line starts with its line
number followed by `|`.

First reason step by step: which values are user-controlled, which dangerous
operations they reach, and whether any protection (validation, escaping,
parameterization) stops the attack. Then list the vulnerabilities.

Answer with one JSON object and nothing else, with `reasoning` first:
{{"reasoning": "<2-4 sentences>", "findings": [{{"line": <int>, "cwe": <int>,
"severity": "critical|high|medium|low", "explanation": "<why it is exploitable>"}}]}}

File:
{numbered_code}"""

VERIFY_USER_COT = """Below is a Python file and a list of candidate vulnerabilities
found by a reviewer. For each candidate, first reason step by step about whether
user-controlled data reaches a dangerous sink with no effective protection, then
decide: REAL (exploitable) or FALSE POSITIVE (validated, parameterized, constant,
or not attacker-controlled).

Answer with one JSON object and nothing else, with `reason` before `real`:
{{"verdicts": [{{"id": <int>, "reason": "<2-3 sentences>", "real": true|false}}]}}

File:
{numbered_code}

Candidates:
{candidates}"""

_FS_VULN_CMD = """import subprocess

def archive_logs(request):
    name = request.args.get("name")
    cmd = "tar czf /backups/" + name + ".tgz /var/log/app"
    subprocess.run(cmd, shell=True, check=True)
    return "ok"
"""

_FS_SAFE_DB = """import sqlite3
import html

def show_profile(conn, user_id):
    row = conn.execute(
        "SELECT name, bio FROM profiles WHERE id = ?", (int(user_id),)
    ).fetchone()
    return "<p>" + html.escape(row[1]) + "</p>"
"""

_FS_VULN_PICKLE = """import base64
import pickle

def load_session(cookie_value):
    raw = base64.b64decode(cookie_value)
    return pickle.loads(raw)
"""

# (code, analyze answer, analyze reasoning)
FEWSHOT_ANALYZE = [
    (
        _FS_VULN_CMD,
        [{"line": 5, "cwe": 78, "severity": "critical",
          "explanation": "The request parameter `name` is concatenated into a shell command run with shell=True, so an attacker can append shell commands."}],
        "`name` comes from the request and is concatenated into `cmd`, which is executed through the shell with no validation.",
    ),
    (
        _FS_SAFE_DB,
        [],
        "The SQL value is passed as a bound parameter and cast to int, and the only output is escaped with html.escape. No attacker-controlled data reaches a dangerous sink unprotected.",
    ),
    (
        _FS_VULN_PICKLE,
        [{"line": 6, "cwe": 502, "severity": "critical",
          "explanation": "The cookie value is attacker-controlled and passed to pickle.loads, which executes arbitrary code during deserialization."}],
        "`cookie_value` is client-controlled, base64 decoding does not sanitize it, and pickle.loads on it allows code execution.",
    ),
]

# (code, candidates, verdicts with reason)
FEWSHOT_VERIFY = [
    (
        _FS_SAFE_DB,
        [{"id": 0, "line": 5, "cwe": 89, "explanation": "SQL built from user_id"}],
        [{"id": 0, "reason": "The query uses a bound `?` parameter and int(), so the value cannot change the SQL. This is a false positive.", "real": False}],
    ),
    (
        _FS_VULN_CMD,
        [{"id": 0, "line": 5, "cwe": 78, "explanation": "name reaches a shell command"}],
        [{"id": 0, "reason": "`name` is request-controlled and joined into a shell=True command without quoting. This is exploitable.", "real": True}],
    ),
]


def _analyze_messages(code: str, cot: bool, fewshot: bool) -> List[Dict[str, str]]:
    template = ANALYZE_USER_COT if cot else ANALYZE_USER
    msgs = [{"role": "system", "content": ANALYZE_SYSTEM}]
    if fewshot:
        for ex_code, findings, reasoning in FEWSHOT_ANALYZE:
            answer: Dict[str, Any] = {"findings": findings}
            if cot:
                answer = {"reasoning": reasoning, "findings": findings}
            msgs.append(
                {
                    "role": "user",
                    "content": template.format(
                        numbered_code=llmlib.number_lines(ex_code)
                    ),
                }
            )
            msgs.append({"role": "assistant", "content": json.dumps(answer)})
    msgs.append(
        {
            "role": "user",
            "content": template.format(numbered_code=llmlib.number_lines(code)),
        }
    )
    return msgs


def _verify_messages(
    code: str, listing: str, template: str, cot: bool, fewshot: bool
) -> List[Dict[str, str]]:
    if cot:
        template = VERIFY_USER_COT
    msgs = [{"role": "system", "content": ANALYZE_SYSTEM}]
    if fewshot:
        for ex_code, cands, verdicts in FEWSHOT_VERIFY:
            if not cot:
                verdicts = [
                    {"id": v["id"], "real": v["real"], "reason": v["reason"]}
                    for v in verdicts
                ]
            msgs.append(
                {
                    "role": "user",
                    "content": template.format(
                        numbered_code=llmlib.number_lines(ex_code),
                        candidates=json.dumps(cands, indent=1),
                    ),
                }
            )
            msgs.append(
                {"role": "assistant", "content": json.dumps({"verdicts": verdicts})}
            )
    msgs.append(
        {
            "role": "user",
            "content": template.format(
                numbered_code=llmlib.number_lines(code), candidates=listing
            ),
        }
    )
    return msgs


class AgentState(TypedDict, total=False):
    code: str
    case_file: str
    candidates: List[Dict[str, Any]]
    verified: List[Dict[str, Any]]
    findings: List[Dict[str, Any]]
    status: str
    trace: List[Dict[str, Any]]
    tokens_in: int
    tokens_out: int
    n_requests: int
    n_retries: int


def _call(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    start = time.time()
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="none",
        response_format={"type": "json_object"},
    )
    usage = completion.usage
    return {
        "text": completion.choices[0].message.content or "",
        "tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0),
        "tokens_out": int(getattr(usage, "completion_tokens", 0) or 0),
        "seconds": round(time.time() - start, 2),
    }


def _ask(
    state: AgentState,
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    stage: str,
    validate: Callable[[Optional[Dict[str, Any]]], bool],
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """
    Call the model; retry once if the answer fails `validate`.

    Accumulates token counts and a trace in `state`. Returns the parsed object
    or `None` after two bad answers.
    """
    for attempt in range(2):
        # The retry uses a small temperature: at 0 it would repeat the same
        # (possibly degenerate) answer.
        try:
            resp = _call(
                client, model, messages, temperature if attempt == 0 else 0.3, max_tokens
            )
        except (openai.APIStatusError, openai.APIConnectionError) as e:
            # E.g., Ollama 500 "token repeat limit reached".
            resp = {
                "text": "",
                "tokens_in": 0,
                "tokens_out": 0,
                "seconds": 0.0,
                "error": str(e)[:200],
            }
        state["tokens_in"] = state.get("tokens_in", 0) + resp["tokens_in"]
        state["tokens_out"] = state.get("tokens_out", 0) + resp["tokens_out"]
        state["n_requests"] = state.get("n_requests", 0) + 1
        obj = llmlib._extract_json(resp["text"])
        ok = validate(obj)
        state.setdefault("trace", []).append(
            {"stage": stage, "attempt": attempt, "ok": ok, **resp}
        )
        if ok:
            return obj
        state["n_retries"] = state.get("n_retries", 0) + (attempt == 0)
        _LOG.warning("%s: unparseable answer (attempt %s)", stage, attempt + 1)
    return None


def _valid_findings(obj: Optional[Dict[str, Any]]) -> bool:
    return obj is not None and isinstance(obj.get("findings"), list)


def _valid_verdicts(obj: Optional[Dict[str, Any]]) -> bool:
    return obj is not None and isinstance(obj.get("verdicts"), list)


def build_graph(
    client: Any,
    model: str,
    *,
    sweep: bool = False,
    localize: bool = False,
    soft_verify: bool = False,
    cot: bool = False,
    fewshot: bool = False,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> Any:
    def analyze(state: AgentState) -> AgentState:
        messages = _analyze_messages(state["code"], cot, fewshot)
        obj = _ask(
            state,
            client,
            model,
            messages,
            "analyze",
            _valid_findings,
            max_tokens,
            temperature,
        )
        if obj is None:
            state["status"] = STATUS_PARSE_ERROR
            return state
        cands = []
        for item in obj["findings"]:
            if isinstance(item, dict) and str(item.get("line", "")).isdigit():
                cands.append(item)
        state["candidates"] = cands
        state["status"] = STATUS_OK
        return state

    def sweep_node(state: AgentState) -> AgentState:
        """
        Run one narrow check per category and merge the candidates.
        """
        if state["status"] != STATUS_OK:
            return state
        numbered = llmlib.number_lines(state["code"])
        cands = list(state.get("candidates", []))
        seen = {int(c["line"]) for c in cands}
        for name, desc in SWEEP_CHECKS.items():
            messages = [
                {"role": "system", "content": ANALYZE_SYSTEM},
                {
                    "role": "user",
                    "content": SWEEP_USER.format(
                        category=desc, numbered_code=numbered
                    ),
                },
            ]
            obj = _ask(
                state, client, model, messages, f"sweep:{name}", _valid_findings
            )
            if obj is None:
                state["status"] = STATUS_PARSE_ERROR
                return state
            for item in obj["findings"]:
                if not isinstance(item, dict) or not str(
                    item.get("line", "")
                ).isdigit():
                    continue
                # Same line already a candidate: keep the first one.
                if int(item["line"]) in seen:
                    continue
                seen.add(int(item["line"]))
                item["sweep"] = name
                cands.append(item)
        state["candidates"] = cands
        return state

    def localize_node(state: AgentState) -> AgentState:
        """
        Pin the line and CWE of each verified finding (only if any).
        """
        if state["status"] != STATUS_OK:
            return state
        numbered = llmlib.number_lines(state["code"])
        out = []
        for item in state.get("verified", []):
            desc = json.dumps(
                {
                    "line": item["line"],
                    "cwe": item.get("cwe"),
                    "explanation": item.get("explanation", ""),
                }
            )
            messages = [{"role": "system", "content": ANALYZE_SYSTEM}]
            if fewshot:
                # Same hand-written external examples as analyze/verify.
                for ex_code, ex_findings, _ in FEWSHOT_ANALYZE:
                    for ex in ex_findings:
                        ex_desc = json.dumps(
                            {
                                "line": ex["line"],
                                "cwe": ex["cwe"],
                                "explanation": ex["explanation"],
                            }
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": LOCALIZE_USER.format(
                                    candidate=ex_desc,
                                    numbered_code=llmlib.number_lines(ex_code),
                                ),
                            }
                        )
                        messages.append(
                            {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"line": ex["line"], "cwe": ex["cwe"]}
                                ),
                            }
                        )
            messages.append(
                {
                    "role": "user",
                    "content": LOCALIZE_USER.format(
                        candidate=desc, numbered_code=numbered
                    ),
                }
            )

            def _valid(obj: Optional[Dict[str, Any]]) -> bool:
                return (
                    obj is not None
                    and str(obj.get("line", "")).isdigit()
                    and str(obj.get("cwe", "")).isdigit()
                )

            obj = _ask(
                state, client, model, messages, "localize", _valid, 256, temperature
            )
            if obj is None:
                state["status"] = STATUS_PARSE_ERROR
                return state
            item = dict(item, orig_line=item["line"], orig_cwe=item.get("cwe"))
            item["line"] = int(obj["line"])
            item["cwe"] = int(obj["cwe"])
            out.append(item)
        state["verified"] = out
        return state

    def verify(state: AgentState) -> AgentState:
        cands = state.get("candidates", [])
        if state["status"] != STATUS_OK or not cands:
            state["verified"] = list(cands)
            return state
        numbered = llmlib.number_lines(state["code"])
        listing = json.dumps(
            [
                {
                    "id": i,
                    "line": c["line"],
                    "cwe": c.get("cwe"),
                    "explanation": c.get("explanation", ""),
                }
                for i, c in enumerate(cands)
            ],
            indent=1,
        )
        messages = _verify_messages(
            state["code"],
            listing,
            SOFT_VERIFY_USER if soft_verify else VERIFY_USER,
            cot,
            fewshot,
        )
        obj = _ask(
            state,
            client,
            model,
            messages,
            "verify",
            _valid_verdicts,
            max_tokens,
            temperature,
        )
        if obj is None:
            state["status"] = STATUS_PARSE_ERROR
            return state
        real = set()
        for v in obj["verdicts"]:
            if isinstance(v, dict) and v.get("real") is True:
                real.add(str(v.get("id")))
        state["verified"] = [c for i, c in enumerate(cands) if str(i) in real]
        return state

    def emit(state: AgentState) -> AgentState:
        out = []
        if state["status"] == STATUS_OK:
            for item in state.get("verified", []):
                sev = str(item.get("severity", "")).lower()
                out.append(
                    finlib.make_finding(
                        case_file=state["case_file"],
                        line=int(item["line"]),
                        cwe=finlib.extract_cwe(
                            [f"CWE-{item.get('cwe')}", str(item.get("cwe"))]
                        ),
                        severity=sev if sev in finlib.SEVERITIES else "",
                        explanation=str(item.get("explanation", "")),
                    )
                )
        state["findings"] = out
        return state

    g = StateGraph(AgentState)
    g.add_node("analyze", analyze)
    g.add_node("verify", verify)
    g.add_node("emit", emit)
    # Linear chain; optional nodes are spliced in without changing the others.
    chain = ["analyze"]
    if sweep:
        g.add_node("sweep", sweep_node)
        chain.append("sweep")
    chain.append("verify")
    if localize:
        g.add_node("localize", localize_node)
        chain.append("localize")
    chain.append("emit")
    g.add_edge(START, chain[0])
    for a, b in zip(chain, chain[1:]):
        g.add_edge(a, b)
    g.add_edge("emit", END)
    return g.compile()
