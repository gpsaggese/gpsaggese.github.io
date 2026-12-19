"""
Test the parts of the cohort runner `fin_ts_agents_run_cohort.py` that need no
Harbor, Docker, or model server.

Import as:

import test_fin_ts_agents_run_cohort as tfarcoh
"""

import json
import logging
import os
from typing import Any, Dict, List

import fin_ts_agents_run_cohort as fitarco
import pytest

_LOG = logging.getLogger(__name__)

_VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                             40000.
Pages inactive:                           20000.
Pages speculative:                         2000.
Pages wired down:                         30000.
Pages purgeable:                           1000.
"Translation faults":                  12345678.
Pages occupied by compressor:              5000.
"""


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def _model_record(
    reasoning_effort: Any = None, thinking_chars: int = 0, status: int = 200
) -> Dict[str, Any]:
    request: Dict[str, Any] = {"model": "qwen3:8b", "sampling": {}}
    if reasoning_effort is not None:
        request["reasoning_effort"] = reasoning_effort
    return {
        "event": "request",
        "method": "POST",
        "path": "/v1/chat/completions",
        "status": status,
        "duration_s": 2.0,
        "has_authorization": False,
        "request": request,
        "response": {
            "thinking_chars": thinking_chars,
            "n_tool_calls": 1,
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        },
    }


# #############################################################################
# Test_load_config
# #############################################################################


class Test_load_config:
    def test1(self, tmp_path: Any) -> None:
        """
        Name the missing fields of R15 and of the Harbor arguments.
        """
        path = os.path.join(str(tmp_path), "X.json")
        _write_json(
            path, {"config": "X", "harbor_agent": "goose", "harbor_args": {}}
        )
        with pytest.raises(ValueError) as exc:
            fitarco.load_config(path)
        message = str(exc.value)
        assert "model_id" in message
        assert "weights_digest" in message
        assert "harbor_args.agent_env" in message


# #############################################################################
# Test_parse_vm_stat
# #############################################################################


class Test_parse_vm_stat:
    def test1(self) -> None:
        """
        Compute the free and reclaimable shares from the pages.
        """
        page = 16384
        total = 100000 * page
        shares = fitarco.parse_vm_stat(_VM_STAT, total)
        assert shares["free_share"] == pytest.approx(0.12)
        assert shares["reclaimable_share"] == pytest.approx(0.33)
        assert shares["compressed_bytes"] == 5000 * page


# #############################################################################
# Test_classify_env
# #############################################################################


class Test_classify_env:
    def test1(self) -> None:
        """
        Accept a dummy key and local endpoints.
        """
        env = {
            "OPENAI_API_KEY": "ollama",
            "OLLAMA_HOST": "http://host.docker.internal:11436",
            "PATH": "/usr/bin",
        }
        result = fitarco.classify_env(env, {"OPENAI_API_KEY": "ollama"})
        assert result["credentials"] == {"OPENAI_API_KEY": "dummy"}
        assert result["endpoints"] == {
            "OLLAMA_HOST": "http://host.docker.internal:11436"
        }
        assert result["is_clean"] is True
        assert result["names"] == ["OLLAMA_HOST", "OPENAI_API_KEY", "PATH"]

    def test2(self) -> None:
        """
        Flag an unexpected key and a hosted endpoint, without their values.
        """
        env = {
            "ANTHROPIC_API_KEY": "a-real-looking-value",
            "OPENAI_BASE_URL": "https://api.openai.com/v1",
        }
        result = fitarco.classify_env(env, {"OPENAI_API_KEY": "ollama"})
        assert result["credentials"] == {"ANTHROPIC_API_KEY": "unexpected"}
        assert result["endpoints"] == {
            "OPENAI_BASE_URL": "hosted:api.openai.com"
        }
        assert result["is_clean"] is False
        assert "a-real-looking-value" not in json.dumps(result)

    def test3(self) -> None:
        """
        Label a key that the image of the container sets with the same value.
        """
        env = {"GPG_KEY": "ABCD", "OTHER_TOKEN": "x"}
        result = fitarco.classify_env(
            env, {}, {"GPG_KEY": "ABCD", "OTHER_TOKEN": "y"}
        )
        assert result["credentials"] == {
            "GPG_KEY": "image_env",
            "OTHER_TOKEN": "unexpected",
        }
        assert result["is_clean"] is False

    def test4(self) -> None:
        """
        Read the endpoint and a key in the model settings of Aider.
        """
        settings = [
            {
                "name": "aider/extra_params",
                "extra_params": {
                    "api_base": "http://host.docker.internal:11436/v1"
                },
            }
        ]
        env = {"AIDER_API_KEY_SETTINGS": json.dumps(settings)}
        result = fitarco.classify_env(env, {})
        assert result["credentials"] == {}
        assert result["endpoints"] == {
            "AIDER_API_KEY_SETTINGS.api_base": "http://host.docker.internal:11436/v1"
        }
        assert result["is_clean"] is True
        settings[0]["extra_params"]["api_key"] = "secret"
        env = {"AIDER_API_KEY_SETTINGS": json.dumps(settings)}
        result = fitarco.classify_env(env, {})
        assert result["credentials"] == {
            "AIDER_API_KEY_SETTINGS.api_key": "unexpected"
        }
        assert result["is_clean"] is False


# #############################################################################
# Test_summarize_requests
# #############################################################################


class Test_summarize_requests:
    def _summarize(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        start = {"event": "start", "upstream": "127.0.0.1:11435"}
        return fitarco.summarize_requests([start, *records])

    def test1(self) -> None:
        """
        Count the model requests and tokens; thinking off in every request.
        """
        meta = {
            "event": "request",
            "method": "POST",
            "path": "/api/show",
            "status": 200,
        }
        summary = self._summarize(
            [meta, _model_record("none"), _model_record("none")]
        )
        assert summary["n_requests"] == 3
        assert summary["n_model_requests"] == 2
        assert summary["prompt_tokens_sum"] == 200
        assert summary["prompt_tokens_max"] == 100
        assert summary["completion_tokens_sum"] == 20
        assert summary["n_tool_calls_in_responses"] == 2
        assert summary["controls"]["reasoning_effort"] == {'"none"': 2}
        assert fitarco.get_thinking_state(summary) == "off"

    def test2(self) -> None:
        """
        Report thinking on when no request carried a control.
        """
        summary = self._summarize([_model_record(thinking_chars=50)])
        assert summary["controls"]["reasoning_effort"] == {'"<absent>"': 1}
        assert fitarco.get_thinking_state(summary) == "on"

    def test3(self) -> None:
        """
        Report mixed when only some requests carried the control.
        """
        records = [_model_record("none"), _model_record(thinking_chars=5)]
        summary = self._summarize(records)
        assert fitarco.get_thinking_state(summary) == "mixed"
        assert fitarco.get_thinking_state(self._summarize([])) == "no_requests"

    def test4(self) -> None:
        """
        Count the chunks of a stream without usage apart from the tokens.
        """
        record = _model_record("none")
        record["response"] = {"n_chunks": 11, "usage": None}
        summary = self._summarize([record, _model_record("none")])
        assert summary["prompt_tokens_sum"] == 100
        assert summary["n_model_requests_without_usage"] == 1
        assert summary["stream_chunks_without_usage"] == 10


# #############################################################################
# Test_summarize_job
# #############################################################################


class Test_summarize_job:
    def test1(self, tmp_path: Any) -> None:
        """
        Read the times, the rewards, the tests, and the files of a trial.
        """
        job_dir = os.path.join(str(tmp_path), "toy.g1.A5")
        trial_dir = os.path.join(job_dir, "toy__abc")
        result = {
            "started_at": "2026-12-05T10:00:00Z",
            "finished_at": "2026-12-05T10:05:00Z",
            "agent_setup": {
                "started_at": "2026-12-05T10:00:10Z",
                "finished_at": "2026-12-05T10:01:10Z",
            },
            "agent_execution": {
                "started_at": "2026-12-05T10:01:10Z",
                "finished_at": "2026-12-05T10:04:10.5Z",
            },
            "agent_info": {"name": "goose", "version": "v1.61.1"},
            "agent_result": {"n_input_tokens": 10, "n_output_tokens": 2},
            "verifier_result": {"rewards": {"reward": 0, "t1": 1, "t2": 0}},
            "exception_info": None,
        }
        _write_json(os.path.join(trial_dir, "result.json"), result)
        tests = [
            {
                "name": "a",
                "group": "T1",
                "tag": "submission",
                "outcome": "passed",
            },
            {"name": "b", "group": "T2", "tag": "format", "outcome": "failed"},
        ]
        _write_json(
            os.path.join(trial_dir, "verifier", "test_results.json"), tests
        )
        solve = os.path.join(
            trial_dir, "artifacts", "app", "solution", "solve.py"
        )
        os.makedirs(os.path.dirname(solve))
        with open(solve, "w", encoding="utf-8") as fh:
            fh.write("print(1)\n")
        summary = fitarco.summarize_job(job_dir)
        assert summary["trial_name"] == "toy__abc"
        assert summary["agent_version_recorded"] == "v1.61.1"
        assert summary["times_s"]["agent_setup"] == 60.0
        assert summary["times_s"]["agent_execution"] == 180.5
        assert summary["trial_s"] == 300.0
        assert summary["rewards"] == {"reward": 0, "t1": 1, "t2": 0}
        assert [t["outcome"] for t in summary["tests"]] == ["passed", "failed"]
        assert summary["files"] == [
            {"path": "/app/solution/solve.py", "bytes": 9}
        ]
        assert summary["exception_type"] is None

    def test2(self, tmp_path: Any) -> None:
        """
        Report the number of trials of a job without exactly one.
        """
        assert fitarco.summarize_job(str(tmp_path)) == {"n_trials": 0}

    def test3(self, tmp_path: Any) -> None:
        """
        Record a submitted link without following it, even a dangling one.
        """
        job_dir = os.path.join(str(tmp_path), "toy.g1.A7")
        trial_dir = os.path.join(job_dir, "toy__abc")
        _write_json(os.path.join(trial_dir, "result.json"), {})
        solution = os.path.join(trial_dir, "artifacts", "app", "solution")
        os.makedirs(solution)
        with open(
            os.path.join(solution, "solve.sh"), "w", encoding="utf-8"
        ) as fh:
            fh.write("#!/bin/bash\n")
        os.symlink("/app/solution/solve.sh", os.path.join(solution, "solve.py"))
        summary = fitarco.summarize_job(job_dir)
        assert sorted(summary["files"], key=lambda f: f["path"]) == [
            {
                "path": "/app/solution/solve.py",
                "link_to": "/app/solution/solve.sh",
            },
            {"path": "/app/solution/solve.sh", "bytes": 12},
        ]


# #############################################################################
# Test_get_gates
# #############################################################################


class Test_get_gates:
    def test1(self) -> None:
        """
        Pass every gate for a graded trial with local requests and a clean env.
        """
        requests = fitarco.summarize_requests([_model_record("none")])
        summary = {
            "requests": requests,
            "agent_env": {"is_clean": True},
            "job": {"rewards": {"reward": 0}, "agent_version_recorded": None},
            "installed_version": "1.61.1",
            "thinking_state": fitarco.get_thinking_state(requests),
        }
        assert fitarco.get_gates(summary) == {
            "model_requests_local": True,
            "no_key_or_hosted_endpoint": True,
            "thinking": "off",
            "version_recorded": True,
            "graded": True,
        }


# #############################################################################
# Test_parse_proc_net_tcp
# #############################################################################


class Test_parse_proc_net_tcp:
    def test1(self) -> None:
        """
        Keep the remote endpoints of IPv4 and IPv6 sockets, and skip listening
        sockets, loopback peers, and unknown states.
        """
        # Prepare inputs: a listener, a connection to 192.168.65.254:11436, a
        # loopback peer, a TIME_WAIT to 104.16.0.1:443 as an IPv4-mapped IPv6
        # address, and a socket in the unrecorded state 0A.
        text = "\n".join(
            [
                "  sl  local_address rem_address   st tx_queue rx_queue",
                "   0: 00000000:1F90 00000000:0000 0A 00000000:00000000",
                "   1: 0200110A:A1B2 FE41A8C0:2CAC 01 00000000:00000000",
                "   2: 0100007F:A1B3 0100007F:1F90 01 00000000:00000000",
                (
                    "  sl  local_address                         remote_address"
                    "                        st"
                ),
                (
                    "   0: 0000000000000000FFFF00000200110A:A1B4"
                    " 0000000000000000FFFF000001001068:01BB 06"
                ),
                (
                    "   1: 0000000000000000FFFF00000200110A:A1B5"
                    " 0000000000000000FFFF000001001068:01BB 0A"
                ),
            ]
        )
        # Run test.
        actual = fitarco.parse_proc_net_tcp(text)
        # Check outputs.
        expected = [
            ("192.168.65.254", 11436, "ESTABLISHED"),
            ("104.16.0.1", 443, "TIME_WAIT"),
        ]
        assert actual == expected

    def test2(self) -> None:
        """
        Decode an IPv4-mapped IPv6 peer as its IPv4 address.
        """
        # Prepare inputs.
        text = (
            "   0: 0000000000000000FFFF00000200110A:A1B4"
            " 0000000000000000FFFF0000010010AC:01BB 06"
        )
        # Run test.
        actual = fitarco.parse_proc_net_tcp(text)
        # Check outputs.
        expected = [("172.16.0.1", 443, "TIME_WAIT")]
        assert actual == expected
