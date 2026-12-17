import contextlib
import json
import logging
import tempfile
import types
import unittest.mock as umock
from typing import List

import llm_client as llmcli

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


class _FakeBackend:
    """
    Answer every request with a fixed text and remember the calls.
    """

    def __init__(self, stop_reason: str = "end") -> None:
        self.calls: List[llmcli.LLMRequest] = []
        self.stop_reason = stop_reason

    def __call__(self, req: llmcli.LLMRequest) -> llmcli.LLMResponse:
        self.calls.append(req)
        return llmcli.LLMResponse(
            text=f"answer {len(self.calls)}",
            input_tokens=100,
            output_tokens=20,
            reasoning_tokens=5,
            stop_reason=self.stop_reason,
            served_model=req.model,
            latency_s=0.1,
            created_at="2026-12-01T00:00:00+00:00",
        )


def _get_request(**kwargs) -> llmcli.LLMRequest:
    """
    Return a small request, with fields overridden by `kwargs`.
    """
    fields = {"provider": "anthropic", "model": "m", "prompt": "fix it"}
    fields.update(kwargs)
    return llmcli.LLMRequest(**fields)


# #############################################################################
# Test_LLMRequest
# #############################################################################


class Test_LLMRequest(hunitest.TestCase):
    """
    Test the cache key.
    """

    def test1(self) -> None:
        """
        Test that equal requests share a key and any field change alters it.
        """
        # Prepare inputs.
        base = _get_request()
        variants = [
            _get_request(model="m2"),
            _get_request(prompt="fix it!"),
            _get_request(system="s"),
            _get_request(max_tokens=10),
            _get_request(effort="low"),
            _get_request(sample=1),
            _get_request(provider="openai"),
        ]
        # Run test.
        keys = {v.key() for v in variants}
        # Check outputs.
        self.assertEqual(base.key(), _get_request().key())
        self.assertEqual(len(keys), len(variants))
        self.assertNotIn(base.key(), keys)


# #############################################################################
# Test_LLMClient
# #############################################################################


class Test_LLMClient(hunitest.TestCase):
    """
    Test caching, offline mode and the usage log with a fake backend.
    """

    def test1(self) -> None:
        """
        Test that a repeated request is served from the cache.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            fake = _FakeBackend()
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            req = _get_request()
            # Run test.
            first = client.complete(req)
            second = client.complete(req)
            # Check outputs.
            self.assertEqual(len(fake.calls), 1)
            self.assertFalse(first.cached)
            self.assertTrue(second.cached)
            self.assertEqual(second.text, first.text)
            self.assertEqual(second.output_tokens, 20)

    def test2(self) -> None:
        """
        Test that a new sample index makes a new call.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            fake = _FakeBackend()
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            # Run test.
            a = client.complete(_get_request(sample=0))
            b = client.complete(_get_request(sample=1))
            # Check outputs.
            self.assertEqual(len(fake.calls), 2)
            self.assertNotEqual(a.text, b.text)

    def test3(self) -> None:
        """
        Test that the cache survives a new client on the same dir.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            fake = _FakeBackend()
            llmcli.LLMClient(tmp, backends={"anthropic": fake}).complete(
                _get_request()
            )
            # Run test: offline client, no backend at all.
            resp = llmcli.LLMClient(tmp, offline=True).complete(_get_request())
            # Check outputs.
            self.assertTrue(resp.cached)
            self.assertEqual(resp.text, "answer 1")

    def test4(self) -> None:
        """
        Test that offline mode raises on a missing answer.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            client = llmcli.LLMClient(tmp, offline=True)
            # Run test and check outputs.
            with self.assertRaises(KeyError):
                client.complete(_get_request())

    def test5(self) -> None:
        """
        Test that only real calls are written to the usage log.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            fake = _FakeBackend()
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            # Run test.
            client.complete(_get_request())
            client.complete(_get_request())
            client.complete(_get_request(sample=1))
            # Check outputs.
            with open(f"{tmp}/usage.jsonl", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["input_tokens"], 100)
            self.assertEqual(rows[0]["reasoning_tokens"], 5)

    def test6(self) -> None:
        """
        Test that a cut answer is flagged as truncated, also from the cache.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            fake = _FakeBackend(stop_reason="max_tokens")
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            # Run test.
            first = client.complete(_get_request())
            second = client.complete(_get_request())
            # Check outputs.
            self.assertTrue(first.truncated)
            self.assertTrue(second.truncated)

    def test7(self) -> None:
        """
        Test that an unknown provider raises.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            client = llmcli.LLMClient(tmp)
            # Run test and check outputs.
            with self.assertRaises(ValueError):
                client.complete(_get_request(provider="nope"))


# #############################################################################
# Test_backends
# #############################################################################


def _ns(**kwargs) -> types.SimpleNamespace:
    return types.SimpleNamespace(**kwargs)


class Test_backends(hunitest.TestCase):
    """
    Test that SDK responses are parsed into `LLMResponse`, without network.
    """

    def test1(self) -> None:
        """
        Test the Anthropic backend: text blocks joined, thinking skipped.
        """
        # Prepare inputs.
        message = _ns(
            content=[
                _ns(type="thinking", thinking=""),
                _ns(type="text", text="a"),
                _ns(type="text", text="b"),
            ],
            usage=_ns(
                input_tokens=10,
                output_tokens=7,
                output_tokens_details=_ns(thinking_tokens=3),
            ),
            stop_reason="max_tokens",
            model="claude-x",
        )
        stream = umock.MagicMock()
        stream.get_final_message.return_value = message
        sdk_client = umock.MagicMock()
        sdk_client.messages.stream.return_value = contextlib.nullcontext(stream)
        # Run test.
        with umock.patch("anthropic.Anthropic", return_value=sdk_client):
            backend = llmcli._anthropic_backend()
            resp = backend(_get_request(system="s", effort="low"))
        # Check outputs.
        kwargs = sdk_client.messages.stream.call_args.kwargs
        self.assertEqual(kwargs["system"], "s")
        self.assertEqual(kwargs["output_config"], {"effort": "low"})
        self.assertEqual(resp.text, "ab")
        self.assertEqual(resp.reasoning_tokens, 3)
        self.assertTrue(resp.truncated)

    def test2(self) -> None:
        """
        Test the OpenAI backend on an answer cut by the output limit.
        """
        # Prepare inputs.
        response = _ns(
            status="incomplete",
            incomplete_details=_ns(reason="max_output_tokens"),
            output_text="partial",
            usage=_ns(
                input_tokens=10,
                output_tokens=7,
                output_tokens_details=_ns(reasoning_tokens=4),
            ),
            model="gpt-x",
        )
        sdk_client = umock.MagicMock()
        sdk_client.responses.create.return_value = response
        # Run test.
        with umock.patch("openai.OpenAI", return_value=sdk_client):
            backend = llmcli._openai_backend()
            resp = backend(_get_request(provider="openai"))
        # Check outputs.
        kwargs = sdk_client.responses.create.call_args.kwargs
        self.assertNotIn("reasoning", kwargs)
        self.assertNotIn("instructions", kwargs)
        self.assertEqual(resp.text, "partial")
        self.assertEqual(resp.reasoning_tokens, 4)
        self.assertTrue(resp.truncated)

    def test3(self) -> None:
        """
        Test counting input tokens without running the model.
        """
        # Prepare inputs.
        sdk_client = umock.MagicMock()
        sdk_client.messages.count_tokens.return_value = _ns(input_tokens=42)
        # Run test.
        with umock.patch("anthropic.Anthropic", return_value=sdk_client):
            n = llmcli.LLMClient("unused").count_input_tokens(
                _get_request(system="s")
            )
        # Check outputs.
        kwargs = sdk_client.messages.count_tokens.call_args.kwargs
        self.assertEqual(n, 42)
        self.assertEqual(kwargs["system"], "s")
        with self.assertRaises(NotImplementedError):
            llmcli.LLMClient("unused").count_input_tokens(
                _get_request(provider="openai")
            )
