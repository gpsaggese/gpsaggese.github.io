"""Offline checks for the v2 candidate bank, grader, screening and live policy."""

import asyncio
import dataclasses
import os
import re
import tempfile
from decimal import Decimal
from typing import Any
from unittest import mock

import helpers.hunit_test as hunitest

import research.Noesis.checker.checker_calibration_runtime as rnochcaru
import research.Noesis.checker.checker_canaries as rnochcan
import research.Noesis.checker.checker_grading as rnochgra
import research.Noesis.checker.checker_models as rnochmod
import research.Noesis.checker.checker_store as rnochsto
import research.Noesis.checker.checker_v2 as rnochv2
import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.gateway.gateway_openrouter as rnogaope
import research.Noesis.gateway.gateway_routing as rnogarou
import research.Noesis.prober.prober_runtime as rnoprrun
import research.Noesis.prober.qos_service as rnoprqose
import research.Noesis.scripts.generate_canary_bank_v2 as rnsgen
import research.Noesis.scripts.screen_canary_bank_v2 as rnsscr

_ROOT = os.path.join(rnonoset.NOESIS_DIR, "data", "canaries")


def _bank():
    return tuple(
        rnochcan.parse_canary(row) for row in rnsgen.build_bank(seed=81234)
    )


class Test_build_bank(hunitest.TestCase):
    def test1(self) -> None:
        """Independently recover every answer from the serialized prompt."""
        directory = rnctnteut.private_bank_fixture(
            self, rnsgen.build_bank(seed=81234)
        )
        bank = rnochcan.load_private_v2(directory)
        self.assertEqual(len(bank), 940)
        self.assertEqual(len({c.prompt for c in bank}), 940)
        self.assertEqual(len({c.canary_id for c in bank}), 940)
        self.assertEqual(len(rnochcan.load_canary_bank(_ROOT, "v1")), 300)
        expected = {
            r["id"]: rnochcan.parse_canary(r)
            for r in rnsgen.build_bank(seed=81234)
        }
        for c in bank:
            self.assertEqual(c, expected[c.canary_id])
            self.assertTrue(c.prompt.endswith(rnsgen.TAIL))
            prompt = c.prompt.removesuffix(rnsgen.TAIL)
            numbers = list(map(int, re.findall(r"\d+", prompt)))
            if c.family == "arithmetic":
                a, b, offset = numbers
                self.assertEqual(divmod(int(c.answer) - offset, a), (b, 0))
            elif c.family == "ordering":
                words = prompt.split(": ")[1].split(".")[0].split()
                first, _, left, right = numbers
                output = c.answer.split()
                output[left - 1], output[right - 1] = (
                    output[right - 1],
                    output[left - 1],
                )
                self.assertEqual(
                    output[1:first] + output[:1] + output[first:], words
                )
            else:
                self.assertEqual(c.family, "text")
                letters = prompt.split()[2].rstrip(".")
                shift, *positions, _ = numbers
                self.assertEqual(
                    c.answer,
                    "".join(letters[(p + shift - 1) % 6] for p in positions),
                )


class Test_private_bank(hunitest.TestCase):
    def test_missing_and_corrupt(self) -> None:
        with (
            tempfile.TemporaryDirectory() as empty,
            self.assertRaisesRegex(ValueError, "readable bank.jsonl"),
        ):
            rnochcan.load_private_v2(empty)
        directory = rnctnteut.private_bank_fixture(
            self, rnsgen.build_bank(3, seed=81234)
        )
        with open(os.path.join(directory, "bank.jsonl"), "ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            rnochcan.load_private_v2(directory)


class Test_grade_response(hunitest.TestCase):
    def test1(self) -> None:
        """Only the last label may supply the answer."""
        c = dataclasses.replace(_bank()[0], answer="1234")
        for answer in (
            "ANSWER: 1,234.",
            "**ANSWER:** `1234`",
            "ANSWER: 0\nANSWER: **1234**",
        ):
            grade = rnochgra.grade_response(c, answer)
            self.assertTrue(grade.correct)
            self.assertEqual(grade.grader_version, rnochgra.V2_GRADER_VERSION)
        for answer in (
            "1234",
            "working: 1234\nANSWER: 5",
            "ANSWER: 1234\nANSWER: 0",
            "ANSWER: 1234\nANSWER:",
            "working says ANSWER: 1234",
            None,
        ):
            self.assertFalse(rnochgra.grade_response(c, answer).correct)
        old = dataclasses.replace(c, bank_version="v1")
        self.assertTrue(rnochgra.grade_response(old, "1234").correct)
        self.assertFalse(rnochgra.grade_response(old, "ANSWER: 1234").correct)


class Test_screen(hunitest.TestCase):
    def test1(self) -> None:
        """Check the budget before dispatch, then extend the saved prefix."""
        bank = _bank()[:2]
        provider = mock.Mock()
        provider.call = mock.AsyncMock()
        provider.call.side_effect = [
            mock.Mock(
                status="ok",
                text="ANSWER: " + value,
                cost_usd=0.00001,
                cost_reported=True,
                latency_s=1,
            )
            for c in bank
            for value in [c.answer] * 3 + ["wrong"] * 3
        ]
        with tempfile.TemporaryDirectory() as directory:
            journal = os.path.join(directory, "screen.db")
            with self.assertRaisesRegex(ValueError, "max-cost"):
                asyncio.run(
                    rnsscr.screen(bank, 1, provider, journal, Decimal("0.0001"))
                )
            self.assertFalse(os.path.exists(journal))
            provider.call.assert_not_called()
            for count in (1, 2, 2):
                passed = asyncio.run(
                    rnsscr.screen(
                        bank, count, provider, journal, Decimal("0.01")
                    )
                )
                self.assertEqual(passed, [c.canary_id for c in bank[:count]])
                self.assertEqual(provider.call.await_count, count * 6)
            self.assertEqual(
                {c.args[0] for c in provider.call.await_args_list},
                {"deepinfra/turbo", "deepinfra/fp8"},
            )
            self.assertTrue(
                all(
                    c.args[1].max_tokens == 256
                    for c in provider.call.await_args_list
                )
            )

    def test_concurrent_resume(self) -> None:
        """A worker keeps its own price cap and never repeats a completed call."""
        bank = _bank()[:6]
        calls = []

        def make_client(*args):
            client = mock.Mock()
            client.aclose = mock.AsyncMock()

            async def call(slug, request):
                await asyncio.sleep(0)
                index = int(slug == "deepinfra/fp8")
                self.assertEqual(
                    client.set_pilot_cap.call_args.args[0], rnsscr._CAPS[index]
                )
                calls.append((slug, request.messages[0]["content"]))
                return mock.Mock(
                    status="ok",
                    text="ANSWER: wrong",
                    cost_usd=0.000001,
                    cost_reported=True,
                    latency_s=1,
                )

            client.call = call
            return client

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, OPENROUTER_API_KEY="fixture"),
            mock.patch.object(
                rnogaope, "OpenRouterProvider", side_effect=make_client
            ),
        ):
            journal = os.path.join(directory, "screen.db")
            for count in (2, 6, 6):
                asyncio.run(
                    rnsscr.screen(
                        bank,
                        count,
                        make_client(),
                        journal,
                        Decimal("0.01"),
                        concurrency=3,
                    )
                )
                self.assertEqual(len(calls), count * 6)
            for canary in bank:
                for target in rnochv2.SCREEN_TARGETS:
                    self.assertEqual(
                        calls.count((target.provider_slug, canary.prompt)), 3
                    )

    def test2(self) -> None:
        """An interrupted request is never submitted a second time."""
        provider = mock.Mock()
        provider.call = mock.AsyncMock(side_effect=TimeoutError)
        with tempfile.TemporaryDirectory() as directory:
            args = (
                _bank()[:1],
                1,
                provider,
                os.path.join(directory, "screen.db"),
                Decimal("0.01"),
            )
            with self.assertRaises(TimeoutError):
                asyncio.run(rnsscr.screen(*args))
            with self.assertRaisesRegex(RuntimeError, "Unresolved"):
                asyncio.run(rnsscr.screen(*args))
            self.assertEqual(provider.call.await_count, 1)


class Test_v2_policy(hunitest.TestCase):
    def test1(self) -> None:
        """Keep the legacy timeout; apply the calibration floor only to v2."""
        route = rnogarou.Route("buyer", 42, "seller", "groq", "Groq", 2.0)
        for version, cap, expected, timeout in (
            ("v1", 256, 64, 4),
            ("v2", 256, 256, 15),
            ("v2", 128, 128, 15),
        ):
            policy = rnochmod.ProbePolicy(
                version,
                rnochv2.HEALTHY,
                max_tokens=rnochv2.token_limit(version, cap),
            )
            call = rnoprrun.build_probe_call(route, _bank()[0], policy)
            self.assertEqual(
                (call.max_tokens, call.timeout_s), (expected, timeout)
            )

    def test2(self) -> None:
        """Full calibration persists the grader and gates live startup."""

        async def check(pool: Any) -> None:
            bank = _bank()[:150]
            answers = {c.prompt: "ANSWER: " + c.answer for c in bank}
            provider = rnogafapr.FakeProvider(
                {
                    t.provider_slug: rnogafapr.FakeBehavior(
                        t.provider_slug,
                        answer=lambda messages: answers[messages[0]["content"]],
                    )
                    for t in rnochv2.TARGETS
                }
            )
            provider.behaviors["deepinfra/fp8"] = rnogafapr.FakeBehavior(
                "weak", answer=lambda messages: "ANSWER: incorrect"
            )
            policy = rnochmod.CalibrationPolicy(max_tokens=256)
            with self.assertRaises(ValueError):
                await rnochcaru.run_calibration(
                    pool, provider, bank, rnochv2.SCREEN_TARGETS, policy
                )
            run_id, result = await rnochcaru.run_calibration(
                pool, provider, bank, rnochv2.TARGETS, policy
            )
            self.assertEqual(result.summary["accepted_count"], 150)
            self.assertEqual(len(provider.calls), 1800)
            self.assertTrue(
                all(call.max_tokens == 256 for _, call in provider.calls)
            )
            await rnochsto.activate_calibrated_bank(pool, run_id, "v2", 150)
            config = rnoprqose.load_qos_config(
                rnctnteut.get_test_settings(),
                mock.Mock(spec=rnogaope.OpenRouterProvider),
                {
                    "NOESIS_QOS_MODE": "live",
                    "NOESIS_QOS_BANK_VERSION": "v2",
                    "NOESIS_QOS_BANK_DIR": rnctnteut.private_bank_fixture(
                        self, rnsgen.build_bank(150, seed=81234)
                    ),
                    "NOESIS_CANARY_SCHEDULE_SECRET": "fixture",
                },
            )
            self.assertEqual(config.policy.max_tokens, 256)
            await rnoprqose.prepare_bank(pool, config)
            rows = await rnctnteut.fetch_all(
                pool,
                "SELECT configuration->>'grader_version' FROM canary_calibration_runs",
            )
            self.assertEqual(rows, [(rnochgra.V2_GRADER_VERSION,)])
            with self.assertRaises(ValueError):
                await rnoprqose.prepare_bank(
                    pool,
                    dataclasses.replace(
                        config,
                        policy=dataclasses.replace(
                            config.policy, max_tokens=128
                        ),
                    ),
                )

        rnctnteut.run_with_clean_db(self, check)
