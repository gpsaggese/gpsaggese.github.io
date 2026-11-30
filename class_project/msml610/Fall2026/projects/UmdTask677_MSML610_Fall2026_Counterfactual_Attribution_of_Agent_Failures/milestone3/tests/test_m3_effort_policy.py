"""Haiku 5.5 at an explicit effort level: a second policy on the same model.

No network, no credentials.
"""

import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m3_offline_common  # noqa: E402,F401  (blocks the network)

from m3_runtime.policies import (  # noqa: E402
    H4,
    H5,
    H5_HIGH,
    policy_for,
    price_usage,
)
from m3_runtime.transport import make_guarded_query, request_options  # noqa: E402

# Fingerprints recorded by the pilot and the confirmation run; they must not move.
H5_FINGERPRINT = (
    "c1615fb974a94430fd6fc38d0ce6443de4fe3424f2ab43a115cb04e29664523f"
)
H4_FINGERPRINT = (
    "39e2f8a5bf61ef714220896821f77d31d8d1e2d9ab9cf69b3a1833a3b4327193"
)


def test_existing_policies_keep_their_fingerprints_and_keys():
    assert H5.fingerprint == H5_FINGERPRINT
    assert H4.fingerprint == H4_FINGERPRINT
    assert policy_for(H5.model) is H5
    assert policy_for(H4.model) is H4


def test_high_effort_policy_is_haiku_55_with_output_config_effort():
    assert H5_HIGH.model == H5.model
    assert H5_HIGH.response_models == H5.response_models
    assert policy_for(H5_HIGH.key) is H5_HIGH
    assert H5_HIGH.key != H5.key
    assert H5_HIGH.sampling() == {
        "drop_params": False,
        "max_tokens": 32_000,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert H5_HIGH.fingerprint != H5.fingerprint
    assert request_options(H5_HIGH.model)["inference_geo"] == "global"


def test_high_effort_usage_is_priced_at_haiku_55_rates():
    usage = {
        "prompt_tokens": 3000,
        "completion_tokens": 20_000,
        "inference_geo": "global",
        "service_tier": "standard",
    }
    assert price_usage(H5_HIGH.key, usage) == 3000 * 100 + 20_000 * 500
    # The default policy's 16,000-token output bound still applies to it.
    with pytest.raises(Exception):
        price_usage(H5.key, usage)


def test_litellm_sends_the_effort_unchanged(monkeypatch):
    import httpx
    import litellm

    seen = {}

    class Captured(Exception):
        pass

    def send(self, request, **_):
        seen["body"] = json.loads(request.content)
        raise Captured()

    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(Exception):
        litellm.completion(
            model=H5_HIGH.model,
            messages=[{"role": "user", "content": "hi"}],
            api_key="offline-test",
            **H5_HIGH.sampling(),
            **request_options(H5_HIGH.model),
        )
    body = seen["body"]
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 32_000
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    assert "budget_tokens" not in json.dumps(body)


def test_guarded_query_reserves_and_sends_the_effort_policy():
    reserved, sent = [], []

    class StopAfterSend(Exception):
        pass

    class FakeBudget:
        def reserve(self, job_id, key, request_hash):
            reserved.append(key)
            return "token"

        def settle(self, token, **_):
            return 0

    def completion(**kwargs):
        sent.append(kwargs)
        raise StopAfterSend()

    query = make_guarded_query(
        FakeBudget(),
        H5_HIGH.key,
        "job",
        threading.Event(),
        completion=completion,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            model_name=H5_HIGH.model,
            model_kwargs=H5_HIGH.sampling(),
            set_cache_control="default_end",
        ),
        _prepare_messages_for_api=lambda m: m,
    )
    with pytest.raises(RuntimeError):
        query(model, [{"role": "user", "content": "hi"}])
    assert reserved == [H5_HIGH.key]
    assert sent[0]["model"] == H5_HIGH.model
    assert sent[0]["output_config"] == {"effort": "high"}


def test_a_job_names_its_policy_separately_from_its_api_model():
    import run_m3_pilot as pilot

    job = {"target_model": H5.model, "target_policy": H5_HIGH.key}
    assert pilot.policy_key(job) == H5_HIGH.key
    # Pilot and confirmation jobs carry only target_model.
    assert pilot.policy_key({"target_model": H4.model}) == H4.model


def test_the_64k_policy_differs_only_in_its_max_tokens():
    from m3_runtime.policies import H5_HIGH_64K

    # The effort screen recorded this key and fingerprint for H5_HIGH.
    assert H5_HIGH.key == "anthropic/claude-haiku-5-5@effort=high"
    assert H5_HIGH.fingerprint == (
        "8137cfe5bfff5f9356d20df2ad5cc162ae26136f5bb3f25f0cfc8b246c2d5762"
    )
    assert (
        H5_HIGH_64K.key
        == "anthropic/claude-haiku-5-5@effort=high,max_tokens=64000"
    )
    assert policy_for(H5_HIGH_64K.key) is H5_HIGH_64K
    assert policy_for(H5_HIGH.key) is H5_HIGH
    assert H5_HIGH_64K.sampling() == {**H5_HIGH.sampling(), "max_tokens": 64_000}
    assert H5_HIGH_64K.maximum - H5_HIGH.maximum == 32_000 * 2500
    usage = {
        "prompt_tokens": 3000,
        "completion_tokens": 50_000,
        "inference_geo": "global",
        "service_tier": "standard",
    }
    assert price_usage(H5_HIGH_64K.key, usage) == 3000 * 100 + 50_000 * 500


def test_long_output_policies_get_a_longer_request_timeout():
    # Effort confirmation 2026-11-29: the first 64,000-token request timed out at 180 s.
    from m3_runtime.policies import H5_HIGH_64K

    assert request_options(H5.model)["timeout"] == 180
    assert request_options(H5_HIGH.model, H5_HIGH.max_output)["timeout"] == 180
    assert (
        request_options(H5_HIGH_64K.model, H5_HIGH_64K.max_output)["timeout"]
        == 900
    )

    sent = []

    class FakeBudget:
        def reserve(self, *_):
            return "token"

        def settle(self, token, **_):
            return 0

    def completion(**kwargs):
        sent.append(kwargs)
        raise RuntimeError("captured")

    query = make_guarded_query(
        FakeBudget(),
        H5_HIGH_64K.key,
        "job",
        threading.Event(),
        completion=completion,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            model_name=H5_HIGH_64K.model,
            model_kwargs=H5_HIGH_64K.sampling(),
            set_cache_control="default_end",
        ),
        _prepare_messages_for_api=lambda m: m,
    )
    with pytest.raises(RuntimeError):
        query(model, [{"role": "user", "content": "hi"}])
    assert sent[0]["timeout"] == 900
