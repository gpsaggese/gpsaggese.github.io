#!/usr/bin/env python
"""
Run one trial of one cohort configuration on one task, with evidence.

One call runs the whole trial:
- It loads `harbor/cohort/<CONFIG>.json` and checks that it names every field
  of `R15`
- It checks that the local model server answers, starts the record-only proxy
  `harbor/fin_ts_agents_llm_proxy.py` with the log
  `<SUMMARY_DIR>/<JOB>.requests.jsonl`, and stops it after the job
- It runs the job with the capped launcher `harbor/fin_ts_agents_run_capped.py`,
  with `-n 1` and the Harbor arguments of the config, e.g., `--ak` and `--ae`
- While the job runs, it samples the memory of the host (`vm_stat`), the model
  that the server holds (`/api/ps`), and the agent container (`docker stats`),
  and checks once the env of the agent process: the names of the variables, a
  key only as `dummy` or `unexpected`, and whether an endpoint is local
- It writes `<SUMMARY_DIR>/<JOB>.summary.json`: the install, the version, the
  requests and tokens, the thinking controls that the requests carried, the
  times, the memory, the validity (`T1`, `T2`), the reward, the failure, the
  label of the launcher, and the gate checks of PR_G1
- The summary holds no host path and no text of a message

Usage, from the project dir:
> python3 harbor/fin_ts_agents_run_cohort.py --config harbor/cohort/A5.json \
    --task harbor/pilot/toy_task/toy --job_name toy.g1.A5

Import as:

import fin_ts_agents_run_cohort as fitarco
"""

import argparse
import collections
import datetime
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

_LOG = logging.getLogger(__name__)

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_HARBOR_DIR)
_LAUNCHER = os.path.join(_HARBOR_DIR, "fin_ts_agents_run_capped.py")
_PROXY = os.path.join(_HARBOR_DIR, "fin_ts_agents_llm_proxy.py")

DEFAULT_JOBS_DIR = os.path.join("experiments", "cohort", "jobs")
DEFAULT_SUMMARY_DIR = os.path.join("experiments", "cohort", "smoke")
DEFAULT_SAMPLE_S = 10.0
# The local model server and the proxy in front of it.
_SERVER_URL = "http://127.0.0.1:11435"
_PROXY_HOST = "127.0.0.1"
_PROXY_PORT = 11436
# Fields that every config names, per R15 and docs/02.6, "Files".
R15_FIELDS = (
    "harbor_agent",
    "agent_version",
    "model_id",
    "provider",
    "endpoint",
    "auth_method",
    "model_settings",
    "tool_permissions",
    "weights_digest",
    "quantization",
)
_HARBOR_ARGS_FIELDS = ("agent", "model", "base_url", "agent_kwargs", "agent_env")
# Paths of the model requests, as opposed to the metadata requests.
_MODEL_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/api/chat",
    "/api/generate",
)
# Names of env variables that hold a credential.
_SECRET_NAME_RE = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH", re.IGNORECASE
)
_LOCAL_HOSTS = ("host.docker.internal", "localhost", "127.0.0.1", "::1")
# Seconds to wait for the proxy to listen and to stop.
_PROXY_START_S = 10.0
_PROXY_STOP_S = 10.0


def _now_utc() -> str:
    now = datetime.datetime.now(datetime.UTC)
    return now.isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_json(path: str) -> Optional[Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _run(cmd: List[str], timeout_s: float = 30.0) -> Tuple[int, str]:
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=timeout_s
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, type(exc).__name__
    return result.returncode, result.stdout


# #############################################################################
# Config
# #############################################################################


def load_config(path: str) -> Dict[str, Any]:
    """
    Load a config and check that it names every field of R15.

    :raises TypeError: if the file is not a JSON object
    :raises ValueError: if a field is missing or empty
    """
    config = _read_json(path)
    if not isinstance(config, dict):
        raise TypeError(f"Not a JSON object: '{path}'")
    missing = [
        field
        for field in R15_FIELDS
        if field not in config or config[field] in (None, "", {}, [])
    ]
    harbor_args = config.get("harbor_args")
    if not isinstance(harbor_args, dict):
        missing.append("harbor_args")
    else:
        missing += [
            f"harbor_args.{field}"
            for field in _HARBOR_ARGS_FIELDS
            if field not in harbor_args
        ]
    if missing:
        raise ValueError(f"Config '{path}' misses {missing}")
    if harbor_args["agent"] != config["harbor_agent"]:
        raise ValueError("harbor_args.agent differs from harbor_agent")
    return config


def build_harbor_args(config: Dict[str, Any], task_dir: str) -> List[str]:
    """
    Build the arguments of `harbor run` for one trial of a config.
    """
    harbor_args = config["harbor_args"]
    args = ["run", "-p", task_dir, "-a", harbor_args["agent"]]
    args += ["-m", harbor_args["model"]]
    if harbor_args.get("base_url"):
        args += ["--base-url", harbor_args["base_url"]]
    for key, value in harbor_args["agent_kwargs"].items():
        args += ["--ak", f"{key}={value}"]
    for key, value in harbor_args["agent_env"].items():
        args += ["--ae", f"{key}={value}"]
    args += ["-n", "1"]
    return args


def get_dummy_values(config: Dict[str, Any]) -> Dict[str, str]:
    """
    Return the dummy credentials of a config, by env name.
    """
    dummy = config["auth_method"].get("dummy_key") or {}
    if dummy.get("env"):
        return {dummy["env"]: str(dummy["value"])}
    return {}


# #############################################################################
# Samples
# #############################################################################


def parse_vm_stat(text: str, mem_bytes: int) -> Dict[str, Any]:
    """
    Parse `vm_stat` into the shares of the memory of the host.

    :return: `free_share`, the free and speculative pages, and
        `reclaimable_share`, which adds the inactive and purgeable pages
    """
    match = re.search(r"page size of (\d+) bytes", text)
    page = int(match.group(1)) if match else 4096
    pages = {}
    for line in text.splitlines():
        found = re.match(r'(?:"?)([^:"]+)(?:"?):\s+(\d+)\.?$', line.strip())
        if found:
            pages[found.group(1).strip()] = int(found.group(2))
    free = pages.get("Pages free", 0) + pages.get("Pages speculative", 0)
    reclaimable = (
        free + pages.get("Pages inactive", 0) + pages.get("Pages purgeable", 0)
    )
    total = max(mem_bytes, 1)
    return {
        "free_share": round(free * page / total, 4),
        "reclaimable_share": round(reclaimable * page / total, 4),
        "compressed_bytes": pages.get("Pages occupied by compressor", 0) * page,
    }


def _get_mem_bytes() -> int:
    rc, out = _run(["/usr/sbin/sysctl", "-n", "hw.memsize"])
    return int(out.strip()) if rc == 0 and out.strip().isdigit() else 0


def _get_ollama_ps(server_url: str) -> List[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(server_url + "/api/ps", timeout=5) as resp:
            models = json.load(resp).get("models", [])
    except (OSError, ValueError):
        return []
    return [
        {
            key: model.get(key)
            for key in ("name", "size", "size_vram", "context_length")
        }
        for model in models
    ]


def find_containers(task_name: str) -> Dict[str, str]:
    """
    Return the running agent and verifier containers of a task, by role.
    """
    rc, out = _run(["docker", "ps", "--format", "{{.Names}}"])
    names = out.split() if rc == 0 else []
    prefix = task_name.lower() + "__"
    found = {}
    for name in names:
        if not name.startswith(prefix):
            continue
        if name.endswith("__env-main-1"):
            found["agent"] = name
        elif "__verifier__" in name:
            found["verifier"] = name
    return found


def _get_docker_stats(container: str) -> Optional[Dict[str, str]]:
    rc, out = _run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}", container]
    )
    try:
        stats = json.loads(out) if rc == 0 else None
    except ValueError:
        return None
    if not isinstance(stats, dict):
        return None
    return {key: stats.get(key) for key in ("MemUsage", "MemPerc", "CPUPerc")}


# Script that the agent container runs as root: the command and the env of
# each process. Only the host process sees the values; it records names.
_PROC_SCRIPT = r"""
import json, os
out = []
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            cmd = [a.decode(errors="replace") for a in fh.read().split(b"\0") if a]
        with open(f"/proc/{pid}/environ", "rb") as fh:
            env = dict(
                e.decode(errors="replace").split("=", 1)
                for e in fh.read().split(b"\0")
                if b"=" in e
            )
    except OSError:
        continue
    out.append({"cmd": cmd[:4], "env": env})
print(json.dumps(out))
"""


def _get_host(value: str) -> Optional[str]:
    if "://" not in value:
        return None
    try:
        return urllib.parse.urlsplit(value).hostname
    except ValueError:
        return None


def classify_env(
    env: Dict[str, str],
    dummy: Dict[str, str],
    image_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Classify the env of an agent process without its secret values.

    :param env: the env of the process
    :param dummy: the dummy credentials of the config, by name
    :param image_env: the env of the image of the container, e.g., `GPG_KEY`,
        the public key ID of the Python base image
    :return: the sorted names, the credential names as `dummy`, `empty`,
        `image_env`, or `unexpected`, and the endpoints as a local URL or the
        hosted host name
    """
    image_env = image_env or {}
    secrets = {}
    endpoints = {}
    for name, value in sorted(env.items()):
        if _SECRET_NAME_RE.search(name) and not name.startswith(
            "AIDER_API_KEY_S"
        ):
            if value == "":
                secrets[name] = "empty"
            elif dummy.get(name) == value:
                secrets[name] = "dummy"
            elif image_env.get(name) == value:
                secrets[name] = "image_env"
            else:
                secrets[name] = "unexpected"
        host = _get_host(value)
        if host is not None:
            if host in _LOCAL_HOSTS:
                endpoints[name] = value[:200]
            else:
                endpoints[name] = f"hosted:{host}"
    # The settings of Aider: a JSON value with an `api_base` and maybe a key.
    settings = env.get("AIDER_API_KEY_SETTINGS")
    if settings:
        try:
            entries = json.loads(settings)
        except ValueError:
            entries = []
        for entry in entries if isinstance(entries, list) else []:
            params = entry.get("extra_params") or {}
            if "api_key" in params:
                secrets["AIDER_API_KEY_SETTINGS.api_key"] = "unexpected"
            host = _get_host(str(params.get("api_base", "")))
            if host is not None:
                endpoints["AIDER_API_KEY_SETTINGS.api_base"] = (
                    params["api_base"]
                    if host in _LOCAL_HOSTS
                    else f"hosted:{host}"
                )
    return {
        "names": sorted(env),
        "credentials": secrets,
        "endpoints": endpoints,
        "is_clean": all(state != "unexpected" for state in secrets.values())
        and not any(str(v).startswith("hosted:") for v in endpoints.values()),
    }


# Command lines of the run of an agent, not of its install.
_RUN_PATTERNS = {
    "goose": r"goose run\b",
    "aider": r"aider --yes\b",
    # The install also runs a process named `opencode`, e.g., `npm i -g
    # opencode-ai`: match only the launch of the agent.
    "opencode": r"opencode --model=\S+ run\b",
    # The OpenHands SDK adapter runs its runner script with the venv Python.
    "openhands-sdk": r"/installed-agent/run_agent\.py\b",
}


def check_agent_env(
    container: str, agent: str, dummy: Dict[str, str]
) -> Optional[Dict[str, Any]]:
    """
    Classify the env of the agent process in a running container, or return
    None if the process is not running yet.
    """
    rc, out = _run(
        ["docker", "exec", "-u", "0", container, "python3", "-c", _PROC_SCRIPT]
    )
    try:
        procs = json.loads(out) if rc == 0 else []
    except ValueError:
        return None
    pattern = _RUN_PATTERNS.get(agent, re.escape(agent))
    matches = [
        proc for proc in procs if re.search(pattern, " ".join(proc["cmd"]))
    ]
    if not matches:
        return None
    # The process of the agent itself before the shell that started it.
    matches.sort(
        key=lambda proc: (
            agent not in [os.path.basename(arg) for arg in proc["cmd"][:2]]
        )
    )
    rc, out = _run(
        ["docker", "inspect", "--format", "{{json .Config.Env}}", container]
    )
    try:
        image_env = dict(
            item.split("=", 1) for item in json.loads(out) if "=" in item
        )
    except (ValueError, TypeError):
        image_env = {}
    result = classify_env(matches[0]["env"], dummy, image_env if rc == 0 else {})
    result["process"] = [os.path.basename(arg) for arg in matches[0]["cmd"][:2]]
    return result


_VERSION_COMMANDS = {
    "goose": "for b in /root/.local/bin/goose /home/*/.local/bin/goose; do"
    ' [ -x "$b" ] && "$b" --version && break; done',
    "aider": "for b in /root/.local/bin/aider /home/*/.local/bin/aider; do"
    ' [ -x "$b" ] && "$b" --version && break; done',
    # The adapter installs OpenCode with the npm of the Node of nvm: print both.
    "opencode": "for b in /root/.nvm/versions/node/*/bin/opencode"
    " /home/*/.nvm/versions/node/*/bin/opencode; do"
    ' [ -x "$b" ] && echo "opencode $("$b" --version)"'
    ' && echo "node $("$(dirname "$b")/node" --version)" && break; done',
    # The version command of the OpenHands SDK adapter, with the venv Python.
    "openhands-sdk": "/opt/openhands-sdk-venv/bin/python -c 'import openhands.sdk;"
    ' print("openhands-sdk", openhands.sdk.__version__)\'',
}


# #############################################################################
# Connections of the agent container
# #############################################################################

# The states of `/proc/net/tcp` that the sampler records.
_TCP_STATES = {
    "01": "ESTABLISHED",
    "02": "SYN_SENT",
    "04": "FIN_WAIT1",
    "05": "FIN_WAIT2",
    "06": "TIME_WAIT",
    "08": "CLOSE_WAIT",
    "09": "LAST_ACK",
}
# Agents whose container connections the runner samples.
CONNECTION_AGENTS = ("opencode",)
DEFAULT_CONNECTION_SAMPLE_S = 1.0


def _decode_proc_address(text: str) -> Tuple[str, int]:
    """
    Decode an address of `/proc/net/tcp` or `/proc/net/tcp6`.

    :param text: e.g., `0100007F:1F90`, i.e., 127.0.0.1 port 8080
    :return: the IP address and the port
    """
    host_hex, port_hex = text.split(":")
    raw = bytes.fromhex(host_hex)
    # The kernel prints each 32-bit word in host order, little-endian here.
    words = [raw[i : i + 4][::-1] for i in range(0, len(raw), 4)]
    packed = b"".join(words)
    if len(packed) == 4:
        ip = socket.inet_ntop(socket.AF_INET, packed)
    else:
        ip = socket.inet_ntop(socket.AF_INET6, packed)
        if ip.startswith("::ffff:") and "." in ip:
            ip = ip.removeprefix("::ffff:")
    return ip, int(port_hex, 16)


def parse_proc_net_tcp(text: str) -> List[Tuple[str, int, str]]:
    """
    Return the remote endpoints of the TCP sockets in `/proc/net/tcp*`.

    Listening sockets and loopback peers are skipped.

    :param text: the content of `/proc/net/tcp` and `/proc/net/tcp6`
    :return: the remote IP address, the remote port, and the state
    """
    endpoints = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[3] not in _TCP_STATES:
            continue
        try:
            ip, port = _decode_proc_address(fields[2])
        except ValueError:
            continue
        if port == 0 or ip in ("127.0.0.1", "::1"):
            continue
        endpoints.append((ip, port, _TCP_STATES[fields[3]]))
    return endpoints


class ConnectionSampler(threading.Thread):
    """
    Record the remote TCP endpoints of the agent container while a job runs.

    The sampler reads `/proc/net/tcp*` of the container every
    `sample_s` seconds: a connection that opens and closes between 2 samples,
    without a `TIME_WAIT` state on the container side, is missed.
    """

    def __init__(self, task_name: str, sample_s: float) -> None:
        super().__init__(daemon=True)
        self._task_name = task_name
        self._sample_s = sample_s
        self._stop_event = threading.Event()
        self.endpoints: Dict[str, Dict[str, Any]] = {}
        self.host_names: Dict[str, str] = {}
        self.n_samples = 0

    def sample(self) -> None:
        container = find_containers(self._task_name).get("agent")
        if container is None:
            return
        if not self.host_names:
            rc, out = _run(
                [
                    "docker",
                    "exec",
                    container,
                    "getent",
                    "ahostsv4",
                    "host.docker.internal",
                ]
            )
            if rc == 0 and out.split():
                self.host_names[out.split()[0]] = "host.docker.internal"
        rc, out = _run(
            [
                "docker",
                "exec",
                "-u",
                "0",
                container,
                "cat",
                "/proc/net/tcp",
                "/proc/net/tcp6",
            ]
        )
        if rc != 0:
            return
        self.n_samples += 1
        now = _now_utc()
        for ip, port, state in parse_proc_net_tcp(out):
            key = f"{ip}:{port}"
            endpoint = self.endpoints.setdefault(
                key, {"first_utc": now, "states": []}
            )
            endpoint["last_utc"] = now
            if state not in endpoint["states"]:
                endpoint["states"].append(state)

    def run(self) -> None:
        while not self._stop_event.wait(self._sample_s):
            self.sample()

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=60)

    def summary(self) -> Dict[str, Any]:
        endpoints = {
            key: {**value, "name": self.host_names.get(key.rsplit(":", 1)[0])}
            for key, value in sorted(self.endpoints.items())
        }
        return {
            "sample_s": self._sample_s,
            "n_samples": self.n_samples,
            "endpoints": endpoints,
        }


def get_installed_version(container: str, agent: str) -> Optional[str]:
    """
    Return what the agent CLI in the container prints for `--version`.
    """
    command = _VERSION_COMMANDS.get(agent)
    if command is None:
        return None
    rc, out = _run(["docker", "exec", "-u", "0", container, "sh", "-c", command])
    out = out.strip()
    return out[:200] if rc == 0 and out else None


class Monitor(threading.Thread):
    """
    Sample the memory and check the env of the agent while a job runs.
    """

    def __init__(
        self,
        task_name: str,
        agent: str,
        dummy: Dict[str, str],
        sample_s: float,
        server_url: str = _SERVER_URL,
    ) -> None:
        super().__init__(daemon=True)
        self._task_name = task_name
        self._agent = agent
        self._dummy = dummy
        self._sample_s = sample_s
        self._server_url = server_url
        self._stop_event = threading.Event()
        self._start = time.monotonic()
        self._mem_bytes = _get_mem_bytes()
        self.samples: List[Dict[str, Any]] = []
        self.agent_env: Optional[Dict[str, Any]] = None
        self.installed_version: Optional[str] = None
        self.containers_seen: List[str] = []

    def sample(self, phase: str) -> Dict[str, Any]:
        rc, out = _run(["/usr/bin/vm_stat"])
        sample: Dict[str, Any] = {
            "t_s": round(time.monotonic() - self._start, 1),
            "phase": phase,
        }
        if rc == 0:
            sample.update(parse_vm_stat(out, self._mem_bytes))
        sample["ollama_ps"] = _get_ollama_ps(self._server_url)
        containers = find_containers(self._task_name)
        for role, name in sorted(containers.items()):
            if name not in self.containers_seen:
                self.containers_seen.append(name)
            stats = _get_docker_stats(name)
            if stats:
                sample[f"docker_{role}"] = stats
        agent_container = containers.get("agent")
        if agent_container and self.agent_env is None:
            self.agent_env = check_agent_env(
                agent_container, self._agent, self._dummy
            )
            if self.agent_env is not None:
                self.installed_version = get_installed_version(
                    agent_container, self._agent
                )
        self.samples.append(sample)
        return sample

    def run(self) -> None:
        while not self._stop_event.wait(self._sample_s):
            self.sample("during")

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=60)


def summarize_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Summarize the samples of the memory: the minimum free shares, the largest
    model that the server held, and the largest memory of the agent container.
    """

    def _values(key: str) -> List[float]:
        return [s[key] for s in samples if isinstance(s.get(key), (int, float))]

    def _by_phase(phase: str) -> Optional[Dict[str, Any]]:
        phase_samples = [s for s in samples if s["phase"] == phase]
        if not phase_samples:
            return None
        sample = phase_samples[-1]
        return {
            key: sample.get(key)
            for key in ("free_share", "reclaimable_share", "ollama_ps")
        }

    models = [model for s in samples for model in s.get("ollama_ps", [])]
    agent_mem = [
        s["docker_agent"]["MemUsage"] for s in samples if s.get("docker_agent")
    ]
    agent_perc = [
        float(str(s["docker_agent"]["MemPerc"]).rstrip("%") or 0)
        for s in samples
        if s.get("docker_agent") and s["docker_agent"].get("MemPerc")
    ]
    peak_idx = agent_perc.index(max(agent_perc)) if agent_perc else None
    return {
        "n_samples": len(samples),
        "before": _by_phase("before"),
        "after": _by_phase("after"),
        "during_min_free_share": min(_values("free_share"), default=None),
        "during_min_reclaimable_share": min(
            _values("reclaimable_share"), default=None
        ),
        "ollama_max_size": max(
            (m.get("size") or 0 for m in models), default=None
        ),
        "ollama_max_size_vram": max(
            (m.get("size_vram") or 0 for m in models), default=None
        ),
        "ollama_context_length": sorted(
            {m.get("context_length") for m in models if m.get("context_length")}
        ),
        "agent_container_peak_mem": (
            agent_mem[peak_idx] if peak_idx is not None else None
        ),
        "agent_container_peak_mem_perc": max(agent_perc, default=None),
    }


# #############################################################################
# Requests
# #############################################################################


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return records


def summarize_requests(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Summarize the log of the proxy: the requests, the tokens, and the thinking
    controls and the sampling fields that the model requests carried.

    The token sums cover the responses with counts; a stream without usage
    counts in `stream_chunks_without_usage`, about one chunk per output token.
    """
    requests = [r for r in records if r.get("event") == "request"]
    model_requests = [r for r in requests if r.get("path") in _MODEL_PATHS]
    by_path = collections.Counter(
        f"{r.get('method')} {r.get('path')} {r.get('status')}" for r in requests
    )
    controls: Dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    prompt_tokens = []
    completion_tokens = []
    thinking_chars = 0
    n_thinking = 0
    n_tool_calls = 0
    n_without_usage = 0
    chunks_without_usage = 0
    for record in model_requests:
        request = record.get("request") or {}
        for key in ("think", "reasoning_effort"):
            controls[key][json.dumps(request.get(key, "<absent>"))] += 1
        extra_body = request.get("extra_body") or {}
        if isinstance(extra_body, dict):
            for key in ("think", "reasoning_effort"):
                if key in extra_body:
                    controls[f"extra_body.{key}"][
                        json.dumps(extra_body[key])
                    ] += 1
        for key in request.get("sampling") or {}:
            controls["sampling_keys"][key] += 1
        for key in request.get("options") or {}:
            controls["options_keys"][key] += 1
        controls["model"][str(request.get("model"))] += 1
        controls["user_agent"][str(record.get("user_agent", ""))[:60]] += 1
        response = record.get("response") or {}
        usage = response.get("usage") or {}
        prompt = response.get("prompt_eval_count") or usage.get("prompt_tokens")
        completion = response.get("eval_count") or usage.get("completion_tokens")
        if isinstance(prompt, int):
            prompt_tokens.append(prompt)
        if isinstance(completion, int):
            completion_tokens.append(completion)
        if not isinstance(prompt, int) and not isinstance(completion, int):
            # A stream of `/v1` without `stream_options` has no usage: one
            # chunk per token, plus the last chunk with the finish reason.
            n_without_usage += 1
            chunks_without_usage += max((response.get("n_chunks") or 0) - 1, 0)
        thinking_chars += response.get("thinking_chars") or 0
        n_thinking += 1 if response.get("thinking_chars") else 0
        n_tool_calls += response.get("n_tool_calls") or 0
    durations = [r.get("duration_s") or 0 for r in model_requests]
    return {
        "n_requests": len(requests),
        "by_path_status": dict(sorted(by_path.items())),
        "n_refused": sum(1 for r in requests if r.get("refused")),
        "n_model_requests": len(model_requests),
        "n_model_requests_ok": sum(
            1 for r in model_requests if r.get("status") == 200
        ),
        "n_with_authorization": sum(
            1 for r in requests if r.get("has_authorization")
        ),
        "prompt_tokens_sum": sum(prompt_tokens),
        "prompt_tokens_max": max(prompt_tokens, default=None),
        "completion_tokens_sum": sum(completion_tokens),
        "n_model_requests_without_usage": n_without_usage,
        "stream_chunks_without_usage": chunks_without_usage,
        "n_responses_with_thinking": n_thinking,
        "thinking_chars_sum": thinking_chars,
        "n_tool_calls_in_responses": n_tool_calls,
        "model_time_s_sum": round(sum(durations), 1),
        "model_time_s_max": max(durations, default=None),
        "controls": {
            key: dict(value) for key, value in sorted(controls.items())
        },
    }


def get_thinking_state(requests: Dict[str, Any]) -> str:
    """
    Return the thinking setting in effect over the model requests: `off` if
    every request carried a working control and no answer had thinking, `on` if
    no request carried a control, and `mixed` otherwise.
    """
    n_model = requests["n_model_requests"]
    if n_model == 0:
        return "no_requests"
    controls = requests["controls"]
    off = controls.get("reasoning_effort", {}).get('"none"', 0)
    off += controls.get("think", {}).get("false", 0)
    if off == n_model and requests["n_responses_with_thinking"] == 0:
        return "off"
    if off == 0 and requests["n_responses_with_thinking"] > 0:
        return "on"
    return "mixed"


# #############################################################################
# Job
# #############################################################################


def _sanitize(text: Optional[str]) -> Optional[str]:
    """
    Remove the host paths and the user name from a message.
    """
    if text is None:
        return None
    text = text.replace(_PROJECT_DIR, "<project>")
    home = os.path.expanduser("~")
    text = text.replace(home, "<home>")
    user = os.path.basename(home)
    if user:
        text = re.sub(rf"\b{re.escape(user)}\b", "<user>", text)
    text = re.sub(r"/(private/)?(tmp|var/folders)/\S+", "<tmp>", text)
    return text[:500]


def _get_duration_s(phase: Optional[Dict[str, Any]]) -> Optional[float]:
    if not phase or not phase.get("started_at") or not phase.get("finished_at"):
        return None
    start, end = (
        datetime.datetime.fromisoformat(phase[key])
        for key in ("started_at", "finished_at")
    )
    return round((end - start).total_seconds(), 1)


def summarize_job(job_dir: str) -> Dict[str, Any]:
    """
    Summarize the trial of a job dir: the version, the times, the rewards, the
    test outcomes, the artifacts, and the exception.
    """
    trials = sorted(
        name
        for name in (os.listdir(job_dir) if os.path.isdir(job_dir) else [])
        if os.path.isdir(os.path.join(job_dir, name))
    )
    if len(trials) != 1:
        return {"n_trials": len(trials)}
    trial_dir = os.path.join(job_dir, trials[0])
    result = _read_json(os.path.join(trial_dir, "result.json")) or {}
    exception = result.get("exception_info") or {}
    agent_info = result.get("agent_info") or {}
    agent_result = result.get("agent_result") or {}
    verifier_result = result.get("verifier_result") or {}
    tests = _read_json(os.path.join(trial_dir, "verifier", "test_results.json"))
    manifest = _read_json(os.path.join(trial_dir, "artifacts", "manifest.json"))
    files = []
    for sub in ("solution", "output"):
        root = os.path.join(trial_dir, "artifacts", "app", sub)
        for dir_path, _, names in os.walk(root):
            for name in names:
                path = os.path.join(dir_path, name)
                rel = os.path.relpath(path, os.path.join(trial_dir, "artifacts"))
                if os.path.islink(path):
                    # Never follow a link that an agent submitted (`D39`): it
                    # can point to a path that is missing on the host (`D93`).
                    files.append(
                        {"path": "/" + rel, "link_to": os.readlink(path)}
                    )
                    continue
                files.append({"path": "/" + rel, "bytes": os.path.getsize(path)})
    return {
        "n_trials": 1,
        "trial_name": trials[0],
        "agent_name": agent_info.get("name"),
        "agent_version_recorded": agent_info.get("version"),
        "model_info": agent_info.get("model_info"),
        "agent_result": {
            key: agent_result.get(key)
            for key in ("n_input_tokens", "n_output_tokens", "cost_usd")
        },
        "times_s": {
            key: _get_duration_s(result.get(key))
            for key in (
                "environment_setup",
                "agent_setup",
                "agent_execution",
                "verifier",
            )
        },
        "trial_s": _get_duration_s(result),
        "rewards": verifier_result.get("rewards"),
        "tests": [
            {key: test.get(key) for key in ("group", "tag", "outcome")}
            for test in (tests or [])
        ],
        "artifacts": [
            {key: item.get(key) for key in ("source", "status")}
            for item in (manifest or [])
        ],
        "files": files,
        "exception_type": exception.get("exception_type"),
        "exception_message": _sanitize(exception.get("exception_message")),
    }


def get_gates(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Check the gates of PR_G1 on one summary.
    """
    requests = summary["requests"]
    agent_env = summary.get("agent_env") or {}
    job = summary["job"]
    rewards = job.get("rewards") or {}
    return {
        "model_requests_local": requests["n_model_requests"] > 0
        and requests["n_refused"] == 0,
        "no_key_or_hosted_endpoint": bool(agent_env.get("is_clean")),
        "thinking": summary["thinking_state"],
        "version_recorded": bool(
            summary["installed_version"] or job.get("agent_version_recorded")
        ),
        "graded": "reward" in rewards,
    }


def _check_server(server_url: str) -> Optional[str]:
    try:
        with urllib.request.urlopen(
            server_url + "/api/version", timeout=5
        ) as resp:
            return json.load(resp).get("version")
    except (OSError, ValueError):
        return None


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) != 0


def _start_proxy(log_file: str, model_id: str) -> subprocess.Popen:
    if not _is_port_free(_PROXY_HOST, _PROXY_PORT):
        raise RuntimeError(f"Port {_PROXY_PORT} is in use")
    proc = subprocess.Popen(
        [
            sys.executable,
            _PROXY,
            "--log_file",
            log_file,
            "--listen_port",
            str(_PROXY_PORT),
            "--allow_model",
            model_id,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + _PROXY_START_S
    while _is_port_free(_PROXY_HOST, _PROXY_PORT):
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("The proxy did not start")
        time.sleep(0.2)
    return proc


def _stop_proxy(proc: subprocess.Popen) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=_PROXY_STOP_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _list_leftovers(task_name: str) -> Dict[str, List[str]]:
    prefix = task_name.lower() + "__"
    leftovers = {}
    for kind, cmd in (
        ("containers", ["docker", "ps", "-a", "--format", "{{.Names}}"]),
        ("volumes", ["docker", "volume", "ls", "--format", "{{.Name}}"]),
        ("networks", ["docker", "network", "ls", "--format", "{{.Name}}"]),
    ):
        rc, out = _run(cmd)
        names = out.split() if rc == 0 else []
        leftovers[kind] = [name for name in names if name.startswith(prefix)]
    return leftovers


def run_config(
    config_path: str,
    task_dir: str,
    job_name: str,
    *,
    jobs_dir: str = DEFAULT_JOBS_DIR,
    summary_dir: str = DEFAULT_SUMMARY_DIR,
    sample_s: float = DEFAULT_SAMPLE_S,
) -> Dict[str, Any]:
    """
    Run one trial of a config on a task and write its summary.

    :return: the summary
    """
    config = load_config(config_path)
    harbor_args = build_harbor_args(config, task_dir)
    server_version = _check_server(_SERVER_URL)
    if server_version is None:
        raise RuntimeError(
            f"The local model server at {_SERVER_URL} does not answer"
        )
    os.makedirs(summary_dir, exist_ok=True)
    os.makedirs(jobs_dir, exist_ok=True)
    log_file = os.path.join(summary_dir, f"{job_name}.requests.jsonl")
    summary_file = os.path.join(summary_dir, f"{job_name}.summary.json")
    for path in (log_file, summary_file):
        if os.path.exists(path):
            raise RuntimeError(f"'{path}' exists: use a new job name")
    task_name = os.path.basename(os.path.normpath(task_dir))
    agent = config["harbor_agent"]
    monitor = Monitor(task_name, agent, get_dummy_values(config), sample_s)
    connections: Optional[ConnectionSampler] = None
    if agent in CONNECTION_AGENTS:
        connections = ConnectionSampler(task_name, DEFAULT_CONNECTION_SAMPLE_S)
    monitor.sample("before")
    started_utc = _now_utc()
    start = time.monotonic()
    proxy = _start_proxy(log_file, config["model_id"])
    launcher_rc: Optional[int] = None
    try:
        monitor.start()
        if connections is not None:
            connections.start()
        cmd = [
            sys.executable,
            _LAUNCHER,
            "--jobs_dir",
            jobs_dir,
            "--job_name",
            job_name,
            "--",
            *harbor_args,
        ]
        _LOG.info("Running %s", " ".join(cmd[1:4] + cmd[6:]))
        launcher_rc = subprocess.call(cmd)
    finally:
        monitor.stop()
        if connections is not None:
            connections.stop()
        _stop_proxy(proxy)
    wall_s = round(time.monotonic() - start, 1)
    monitor.sample("after")
    capped = _read_json(os.path.join(jobs_dir, f"{job_name}.capped.json")) or {}
    requests = summarize_requests(_read_jsonl(log_file))
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "job_name": job_name,
        "config": config["config"],
        "config_file": os.path.relpath(
            os.path.abspath(config_path), _PROJECT_DIR
        ),
        "task": os.path.relpath(os.path.abspath(task_dir), _PROJECT_DIR),
        "started_utc": started_utc,
        "harbor_args": harbor_args,
        "server_version": server_version,
        "launcher_rc": launcher_rc,
        "wall_s": wall_s,
        "capped": {
            key: capped.get(key)
            for key in ("harbor_rc", "label", "label_reasons", "is_interrupted")
        },
        "job": summarize_job(os.path.join(jobs_dir, job_name)),
        "installed_version": monitor.installed_version,
        "agent_env": monitor.agent_env,
        "requests_log": os.path.relpath(os.path.abspath(log_file), _PROJECT_DIR),
        "requests": requests,
        "thinking_state": get_thinking_state(requests),
        "memory": summarize_samples(monitor.samples),
        "memory_samples": monitor.samples,
        "containers_seen": monitor.containers_seen,
        "leftovers": _list_leftovers(task_name),
    }
    if connections is not None:
        summary["agent_connections"] = connections.summary()
    summary["gates"] = get_gates(summary)
    text = json.dumps(summary, indent=2, sort_keys=False)
    text = text.replace(_PROJECT_DIR, "<project>")
    text = text.replace(os.path.expanduser("~"), "<home>")
    with open(summary_file, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    _LOG.info("Wrote %s", summary_file)
    return summary


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", required=True, help="harbor/cohort/<CONFIG>.json"
    )
    parser.add_argument("--task", required=True, help="Dir of the Harbor task")
    parser.add_argument("--job_name", required=True, help="Name of the job")
    parser.add_argument("--jobs_dir", default=DEFAULT_JOBS_DIR)
    parser.add_argument("--summary_dir", default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--sample_s", type=float, default=DEFAULT_SAMPLE_S)
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    try:
        summary = run_config(
            args.config,
            args.task,
            args.job_name,
            jobs_dir=args.jobs_dir,
            summary_dir=args.summary_dir,
            sample_s=args.sample_s,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        _LOG.error("%s", exc)
        return 2
    print(json.dumps(summary["gates"], sort_keys=True))
    return 0 if summary["launcher_rc"] == 0 else 1


if __name__ == "__main__":
    sys.exit(_main(_parse()))
