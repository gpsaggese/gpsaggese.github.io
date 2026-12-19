"""
Test the cohort configs `harbor/cohort/<CONFIG>.json`: each loads, names every
field of `R15`, matches the local model record, and keeps the controlled
comparison of A5 and A6 (`R16`).

Import as:

import test_fin_ts_agents_cohort_configs as tfacoco
"""

import json
import logging
import os
import sys
import urllib.parse
from typing import Any, Dict, Iterator, List

import pytest

_COHORT_DIR = os.path.dirname(os.path.abspath(__file__))
_HARBOR_DIR = os.path.dirname(_COHORT_DIR)
_PROJECT_DIR = os.path.dirname(_HARBOR_DIR)
sys.path.insert(0, _HARBOR_DIR)

import fin_ts_agents_run_capped as fitarca  # noqa: E402
import fin_ts_agents_run_cohort as fitarco  # noqa: E402

_LOG = logging.getLogger(__name__)

_CONFIGS = ("A5", "A6")
_LOCAL_MODEL = os.path.join(
    _PROJECT_DIR, "experiments", "cohort", "local_model.json"
)
_LOCAL_HOSTS = ("host.docker.internal", "localhost", "127.0.0.1")


def _load(name: str) -> Dict[str, Any]:
    return fitarco.load_config(os.path.join(_COHORT_DIR, f"{name}.json"))


def _iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _iter_strings(value)


def _get_urls(obj: Any) -> List[str]:
    urls = []
    for text in _iter_strings(obj):
        if text.startswith("["):
            # A JSON value, e.g., the model settings of Aider.
            urls += _get_urls(json.loads(text))
        elif "://" in text and " " not in text:
            urls.append(text)
    return urls


@pytest.mark.parametrize("name", _CONFIGS)
class Test_config:
    def test1(self, name: str) -> None:
        """
        Load a config that names every field of R15.
        """
        config = _load(name)
        assert config["config"] == name
        for field in fitarco.R15_FIELDS:
            assert config[field], field
        assert config["auth_method"]["method"] == "none"
        assert config["model_settings"]["context_length"] == 8192
        assert set(config["model_settings"]["thinking"]) >= {
            "setting",
            "control",
        }

    def test2(self, name: str) -> None:
        """
        Match the model, the weights digest, and the quantization of the local
        model record.
        """
        config = _load(name)
        if not os.path.exists(_LOCAL_MODEL):
            pytest.skip("no local model record")
        with open(_LOCAL_MODEL, encoding="utf-8") as fh:
            model = json.load(fh)["model"]
        assert config["model_id"] == model["name"]
        assert config["weights_digest"] == model["weights_digest"]
        assert config["quantization"] == model["quantization"]
        sampling = config["model_settings"]["sampling"]
        for key, value in model["default_sampling"].items():
            assert sampling[key] == value, key

    def test3(self, name: str) -> None:
        """
        Build Harbor arguments that the capped launcher accepts, with one trial,
        only local endpoints, and the dummy key of `auth_method`.
        """
        config = _load(name)
        args = fitarco.build_harbor_args(config, "tasks/fts-01a")
        fitarca.check_harbor_args(args)
        assert args[:5] == [
            "run",
            "-p",
            "tasks/fts-01a",
            "-a",
            config["harbor_agent"],
        ]
        assert args[-2:] == ["-n", "1"]
        urls = _get_urls(config["harbor_args"])
        assert urls
        for url in urls:
            assert urllib.parse.urlsplit(url).hostname in _LOCAL_HOSTS, url
        dummy = fitarco.get_dummy_values(config)
        agent_env = config["harbor_args"]["agent_env"]
        for env_name, value in dummy.items():
            assert agent_env[env_name] == value
        for env_name, value in config["telemetry"].items():
            assert agent_env[env_name] == value, env_name


class Test_comparison:
    def test1(self) -> None:
        """
        A5 and A6 use the same model, weights, context, sampling, and thinking
        setting: they differ only in the framework (R16).
        """
        a5, a6 = _load("A5"), _load("A6")
        for field in ("model_id", "provider", "weights_digest", "quantization"):
            assert a5[field] == a6[field], field
        settings5, settings6 = a5["model_settings"], a6["model_settings"]
        assert settings5["context_length"] == settings6["context_length"]
        assert settings5["sampling"] == settings6["sampling"]
        assert (
            settings5["thinking"]["setting"] == settings6["thinking"]["setting"]
        )
        assert a5["framework"] != a6["framework"]
