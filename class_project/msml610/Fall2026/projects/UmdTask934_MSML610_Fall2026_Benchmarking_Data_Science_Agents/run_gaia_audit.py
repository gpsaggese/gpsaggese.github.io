#!/usr/bin/env python
"""
Run the adapted GAIA level-1 validation audit, resuming completed task IDs.

Accept GAIA's conditions and export HF_TOKEN and GROQ_API_KEY locally. Never
put keys on the command line. Questions, references, predictions, and agent
traces stay private; only IDs, correctness, usage, and setup are written.
Attachments are excluded before sampling and recorded in the full manifest.
This changes the population relative to the published 53-question baseline.
Review and commit the ID manifest and configuration before live model calls.

The daily allowance is local to this directory, not an account-wide quota.
Do not run other workloads against the same Groq allowance. Provider limits
may stop a run earlier. Every request reserves tokens before transmission;
uncertain usage blocks automatic resume and requires manual reconciliation.
After a hard crash, remove .audit.lock only after confirming no runner is
active; any pending reservation still needs review. A context-limit failure
counts as incorrect and is recorded in audit_state.json, keeping its ID in
the denominator. Known generation rejections consume the bounded agent step
budget and retain estimated usage. Other provider errors and daily limits
pause without scoring.
An incomplete question is retried from scratch, with earlier usage retained.
The results' steps column counts model requests, including the agent's final
fallback request, rather than executed Python blocks.

# Usage Example
- Preview without network, credentials, new packages, or writes:
> run_gaia_audit.py --dst_dir data/audit --dry_run
- Freeze IDs before any model calls (requires authorized HF access):
> run_gaia_audit.py --dst_dir data/audit --prepare_only
- Run or resume with the exact same settings:
> run_gaia_audit.py --dst_dir data/audit

Import as:

import run_gaia_audit as rugaau
"""

import argparse
import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import logging
import os
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import pandas as pd

import helpers.hdbg as hdbg
import helpers.hparser as hparser
import helpers.hselect_input_output as hseinout

import benchmarking_agents_utils as bagutil

_LOG = logging.getLogger(__name__)
_MODEL_ID = "openai/gpt-oss-120b"
_FRAMEWORK_VERSION = "1.26.0"
_DATASET_REVISION = "682dd723ee1e1697e00360edccf2366dc8418dd9"
_AGENT_INSTRUCTIONS = (
    "Use the CodeAgent JSON format for each intermediate step. "
    "Tools are Python functions executed by CodeAgent; do not issue native "
    "tool calls. When calling final_answer, pass only the short answer "
    "without an explanation."
)
_FINAL_ANSWER_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "FinalAnswer", "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False,
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
}


class _GroqAuditModel:
    """
    Supply smolagents with a budgeted, non-retrying Groq HTTP adapter.
    """

    def __init__(
        self, args: argparse.Namespace, checkpoint: bagutil.AuditCheckpoint
    ) -> None:
        """
        Initialize request accounting without issuing model calls.

        :param args: immutable experiment limits
        :param checkpoint: durable usage ledger
        """
        import tiktoken

        self.args = args
        self.checkpoint = checkpoint
        self.model_id = _MODEL_ID
        self.task_id = ""
        self.stop_reason = ""
        self.last_response_valid = False
        self._last_request = 0.0
        self._encoding = tiktoken.get_encoding("o200k_harmony")

    def generate(
        self, messages: List[Any],
        stop_sequences: Optional[List[str]] = None, **kwargs: Any,
    ) -> Any:
        """
        Reserve before a request, then account for confirmed or estimated usage.

        :param messages: private agent context, never persisted
        :param stop_sequences: framework terminators; unused for strict JSON
        :param kwargs: framework response schema, when generating code steps
        :return: smolagents chat message with provider token usage
        """
        from smolagents.models import ChatMessage, get_clean_message_list
        from smolagents.monitoring import TokenUsage

        if self.stop_reason:
            raise RuntimeError(self.stop_reason)
        self.last_response_valid = False
        clean = get_clean_message_list(
            messages, flatten_messages_as_text=True,
            role_conversions={"tool-call": "assistant", "tool-response": "user"},
        )
        response_format = kwargs.get("response_format", _FINAL_ANSWER_FORMAT)
        # Count the response schema too, allowing room for framing and output.
        estimate = len(self._encoding.encode(
            json.dumps({"messages": clean, "response_format": response_format}),
            disallowed_special=(),
        )) + 256 + self.args.max_new_tokens
        if estimate > self.args.max_request_tokens:
            self.stop_reason = "request_context_limit"
            raise RuntimeError(self.stop_reason)
        # Respect the token/minute limit across successive requests, including
        # retries after restarting the process (first request also waits).
        delay = max(0, self.args.request_interval - (
            time.monotonic() - self._last_request
        )) if self._last_request else self.args.request_interval
        time.sleep(delay)
        day = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        used = self.checkpoint.state["daily_tokens"].get(day, 0)
        if used + estimate > self.args.daily_tokens:
            self.stop_reason = "daily_token_limit"
            raise RuntimeError(self.stop_reason)
        payload = {
            "model": self.model_id, "messages": clean, "temperature": 0,
            "max_completion_tokens": self.args.max_new_tokens,
            "reasoning_effort": "low", "stream": False,
            "response_format": response_format,
        }
        request = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "benchmarking-agents-audit/1.0",
                "Authorization": "Bearer " + os.environ["GROQ_API_KEY"],
            },
        )
        self.checkpoint.reserve(
            self.task_id, day, estimate, daily_limit=self.args.daily_tokens
        )
        self._last_request = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=120) as stream:
                response = json.load(stream)
            usage = response["usage"]
            input_tokens = usage["prompt_tokens"]
            output_tokens = usage["completion_tokens"]
            if (type(input_tokens) is not int or type(output_tokens) is not int
                    or min(input_tokens, output_tokens) < 0):
                raise ValueError("Invalid provider usage")
            self.checkpoint.settle(input_tokens + output_tokens)
            if input_tokens + output_tokens > estimate:
                self.stop_reason = "token_estimate_exceeded"
                raise RuntimeError(self.stop_reason)
            if response["model"] != self.model_id:
                raise ValueError("Unexpected provider model")
            content = response["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Missing model answer")
            if "response_format" not in kwargs:
                # CodeAgent's final fallback expects a plain answer message.
                content = json.loads(content)["answer"]
                if not isinstance(content, str):
                    raise ValueError("Invalid final answer format")
        except urllib.error.HTTPError as error:
            # These errors represent a generated but unusable answer, rather
            # than unknown network state. Charge the full reserved allowance
            # and let CodeAgent consume its ordinary bounded step budget.
            try:
                error_code = json.loads(error.read(8192)).get("error", {}).get(
                    "code"
                )
            except (ValueError, AttributeError):
                error_code = None
            if error.code == 400 and error_code in (
                "tool_use_failed", "json_validate_failed"
            ):
                self.checkpoint.settle(estimate, estimated_error=error_code)
                # CodeAgent treats generation exceptions as implementation
                # failures and aborts. Represent this known provider rejection
                # as an explicit execution error so its step loop can recover.
                content = "Provider generation rejected; no answer produced."
                if "response_format" in kwargs:
                    content = json.dumps({
                        "thought": "Adapter diagnostic: generation rejected",
                        "code": (
                            "raise ValueError('provider_generation_rejected')"
                        ),
                    })
                return ChatMessage(
                    role="assistant", content=content,
                    # Usage is unknown here; the separate durable ledger holds
                    # the full reservation and marks it explicitly estimated.
                    token_usage=TokenUsage(input_tokens=0, output_tokens=0),
                )
            self.stop_reason = "provider_http_" + str(error.code)
            raise RuntimeError(self.stop_reason) from None
        except Exception:
            # Leave uncertain reservations intact. Neither HTTP bodies nor
            # exception messages may be printed: they can echo private input.
            self.stop_reason = self.stop_reason or "provider_request_failed"
            raise RuntimeError(self.stop_reason) from None
        # Truncating a JSON string at a textual stop marker corrupts its syntax.
        self.last_response_valid = True
        return ChatMessage(
            role="assistant", content=content,
            token_usage=TokenUsage(
                input_tokens=input_tokens, output_tokens=output_tokens
            ),
        )


class _AuditRunner:
    """
    Load private questions and orchestrate one fixed adapted experiment.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        """
        Validate limits without network access or private inputs.

        :param args: parsed CLI settings
        """
        self.args = args
        hdbg.dassert_lte(1, args.n_tasks)
        hdbg.dassert_lte(args.n_tasks, 20)
        hdbg.dassert_lte(1, args.max_steps)
        hdbg.dassert_lte(args.max_steps, 20)
        hdbg.dassert_lte(1, args.max_new_tokens)
        hdbg.dassert_lt(args.max_new_tokens, args.max_request_tokens)
        hdbg.dassert_lte(args.max_request_tokens, 7500)
        hdbg.dassert_lte(args.max_request_tokens, args.daily_tokens)
        hdbg.dassert_lte(args.daily_tokens, 180000)
        hdbg.dassert_lte(60, args.request_interval)

    def configuration(self) -> Dict[str, Any]:
        """
        Describe the exact frozen setup without private paths or contents.
        """
        with open(__file__, "rb") as stream:
            runner_sha = hashlib.sha256(stream.read()).hexdigest()
        with open(os.path.join(
            os.path.dirname(__file__), "gaia_scorer.py"
        ), "rb") as stream:
            scorer_sha = hashlib.sha256(stream.read()).hexdigest()
        with open(os.path.join(
            os.path.dirname(__file__), "requirements.txt"
        ), "rb") as stream:
            requirements_sha = hashlib.sha256(stream.read()).hexdigest()
        config = {
            "audit_type": "adapted audit", "model_id": _MODEL_ID,
            "framework": "smolagents==" + _FRAMEWORK_VERSION,
            "dataset_id": "gaia-benchmark/GAIA", "split": "validation",
            "config": "2023_level1", "dataset_revision": _DATASET_REVISION,
            "seed": self.args.seed, "n_tasks": self.args.n_tasks,
            "max_steps": self.args.max_steps,
            "max_new_tokens": self.args.max_new_tokens,
            "max_request_tokens": self.args.max_request_tokens,
            "daily_tokens": self.args.daily_tokens,
            "request_interval": self.args.request_interval,
            "temperature": 0, "reasoning_effort": "low",
            "agent_instructions": _AGENT_INSTRUCTIONS,
            "agent_output_format": "smolagents strict ThoughtAndCodeAnswer",
            "fallback_output_format": (
                "strict FinalAnswer JSON; answer extracted"
            ),
            "generation_error_policy": (
                "known HTTP 400 generation errors consume agent steps; "
                "full token reservations retained as estimates"
            ),
            "tools": ["DuckDuckGoSearchTool", "VisitWebpageTool", "Python"],
            "search_results": 3, "page_characters": 3000,
            "exclusion_rule": "all attachments unsupported",
            "runner_sha256": runner_sha, "scorer_sha256": scorer_sha,
            "requirements_sha256": requirements_sha,
            "budget_calendar": "UTC day; local to this output directory",
            "steps_definition": "model requests including final fallback",
        }
        if self.args.questions_file:
            with open(self.args.questions_file, "rb") as stream:
                config["private_input_sha256"] = hashlib.sha256(
                    stream.read()
                ).hexdigest()
            config["input_source"] = "local_private_file"
        else:
            config["input_source"] = "pinned_huggingface_dataset"
        return config

    def load_questions(self) -> Dict[str, Dict[str, Any]]:
        """
        Load validation data privately, retaining only required fields.

        :return: question and reference data indexed by ID, in memory only
        """
        if self.args.questions_file:
            file_name = self.args.questions_file
            if file_name.endswith(".json"):
                with open(file_name) as stream:
                    df = pd.DataFrame(json.load(stream))
            else:
                df = pd.read_parquet(file_name)
        else:
            from huggingface_hub import hf_hub_download

            if not os.environ.get("HF_TOKEN"):
                raise RuntimeError("Set HF_TOKEN after accepting GAIA access")
            # Do not cache gated inputs inside the repository.
            with tempfile.TemporaryDirectory(prefix="gaia-private-") as cache:
                file_name = hf_hub_download(
                    repo_id="gaia-benchmark/GAIA", repo_type="dataset",
                    revision=_DATASET_REVISION,
                    filename="2023/validation/metadata.level1.parquet",
                    token=os.environ["HF_TOKEN"], cache_dir=cache,
                )
                df = pd.read_parquet(file_name)
            hdbg.dassert_eq(len(df), 53, "Unexpected validation population")
        required = ["task_id", "Level", "file_name", "Question", "Final answer"]
        hdbg.dassert(set(required).issubset(df.columns), "Missing GAIA fields")
        hdbg.dassert(not df["task_id"].duplicated().any(), "Duplicate task IDs")
        hdbg.dassert((df["Level"].astype(str) == "1").all(), "Level 1 only")
        questions = {}
        for row in df[required].to_dict("records"):
            # Avoid assertions with input values: helpers include them in logs.
            if (not isinstance(row["task_id"], str) or not row["task_id"]
                    or not isinstance(row["Question"], str)
                    or not isinstance(row["Final answer"], str)):
                raise RuntimeError("Invalid private question record")
            if pd.isna(row["file_name"]):
                row["file_name"] = ""
            if not isinstance(row["file_name"], str):
                raise RuntimeError("Invalid attachment field")
            questions[row["task_id"]] = row
        return questions

    def run(
        self, checkpoint: bagutil.AuditCheckpoint,
        questions: Dict[str, Dict[str, Any]],
    ) -> None:
        """
        Score remaining questions without persisting private agent content.

        :param checkpoint: frozen sample and result ledger
        :param questions: private question/reference data
        """
        remaining = [task_id for task_id in checkpoint.selected_ids()
                     if task_id not in checkpoint.completed_ids()]
        if not remaining:
            _LOG.info("All selected questions are already complete")
            return
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError("Set GROQ_API_KEY locally before running")
        hdbg.dassert_eq(
            importlib.metadata.version("smolagents"), _FRAMEWORK_VERSION
        )
        from smolagents import (
            CodeAgent, DuckDuckGoSearchTool, VisitWebpageTool,
        )

        model = _GroqAuditModel(self.args, checkpoint)
        for task_id in remaining:
            model.task_id = task_id
            model.stop_reason = ""
            question = questions[task_id]
            # Construct the agent inside redirection: Rich binds its console
            # at construction time. Disable library logging too, whose handlers
            # may already be bound to the original stdout/stderr.
            previous_logging = logging.root.manager.disable
            try:
                logging.disable(logging.CRITICAL)
                with open(os.devnull, "w") as sink:
                    with (contextlib.redirect_stdout(sink),
                          contextlib.redirect_stderr(sink)):
                        agent = CodeAgent(
                            model=model,
                            tools=[DuckDuckGoSearchTool(max_results=3),
                                   VisitWebpageTool(max_output_length=3000)],
                            max_steps=self.args.max_steps,
                            planning_interval=None, verbosity_level=0,
                            instructions=_AGENT_INSTRUCTIONS,
                            stream_outputs=False,
                            use_structured_outputs_internally=True,
                        )
                        answer = agent.run(question["Question"])
                        if not model.stop_reason:
                            correct = bagutil.score_gaia_answer(
                                str(answer), question["Final answer"]
                            )
            except Exception:
                model.stop_reason = model.stop_reason or "agent_execution_failed"
            finally:
                logging.disable(previous_logging)
            failure_reason = ""
            if model.stop_reason == "request_context_limit":
                # Retain selected hard questions in the denominator instead
                # of dropping them or retrying an impossible context forever.
                correct = False
                failure_reason = model.stop_reason
            elif model.stop_reason:
                _LOG.warning(
                    "Stopped at task %s: %s", task_id, model.stop_reason
                )
                raise RuntimeError(
                    "Audit paused; inspect usage state before resuming"
                ) from None
            elif not model.last_response_valid:
                correct = False
                failure_reason = "provider_generation_rejected"
            day = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
            checkpoint.record_result(
                task_id, correct, day, failure_reason=failure_reason
            )
            usage = checkpoint.state["task_usage"][task_id]
            _LOG.info("Saved task %s: correct=%s, tokens=%s",
                      task_id, correct, usage["tokens"])


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=hparser.CustomHelpFormatter,
    )
    hseinout.add_dst_dir_arg(
        parser, dst_dir_required=False, dst_dir_default="data/audit"
    )
    parser.add_argument("--questions_file", default="",
                        help="Private local validation JSON or parquet")
    parser.add_argument("--n_tasks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=6)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--max_request_tokens", type=int, default=7500)
    parser.add_argument("--daily_tokens", type=int, default=180000)
    parser.add_argument("--request_interval", type=float, default=60)
    parser.add_argument("--prepare_only", action="store_true",
                        help="Freeze the sample without calling a model")
    parser.add_argument("--dry_run", action="store_true",
                        help="Preview without network or writes")
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(
        verbosity=args.log_level, use_exec_path=True, log_filename="",
        report_command_line=False,
    )
    runner = _AuditRunner(args)
    if args.dry_run:
        _LOG.warning(
            "[DRY_RUN] Would freeze %s validation IDs with seed %s in %s "
            "and run an adapted audit using %s; max steps=%s, daily tokens=%s",
            args.n_tasks, args.seed, args.dst_dir, _MODEL_ID,
            args.max_steps, args.daily_tokens,
        )
        return
    questions = runner.load_questions()
    exclusions = {
        task_id: "unsupported_attachment"
        for task_id, row in questions.items() if row["file_name"]
    }
    sample = bagutil.select_audit_tasks(
        list(questions), n_tasks=args.n_tasks, seed=args.seed,
        exclusions=exclusions,
    )
    checkpoint = bagutil.AuditCheckpoint(
        args.dst_dir, runner.configuration(), sample
    )
    try:
        _LOG.info("Frozen %s IDs; %s exclusions recorded",
                  args.n_tasks, len(exclusions))
        if not args.prepare_only:
            runner.run(checkpoint, questions)
    finally:
        checkpoint.close()


if __name__ == "__main__":
    try:
        _main(_parse())
    except Exception:
        # Do not expose private dataset/provider exception bodies in tracebacks.
        raise SystemExit(
            "Audit stopped. Check access, settings, and usage state."
        ) from None
