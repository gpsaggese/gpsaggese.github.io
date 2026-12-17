"""
M4 model policies, added to M3's pinned registry at import (M3's file is not
edited).

- `H5_64K`: Haiku 5.5 at the default effort (no effort sent, as in every chess
  run with `H5`) with max_tokens 64,000 instead of 16,000. In the Sokoban
  pilot 9% of `H5` replies used all 16,000 tokens thinking and sent no command;
  in M1 chess 1 of 2,551 did. The prompt is unchanged. Above 32,000 tokens
  the M3 transport uses its 900 s timeout, as for `H5_HIGH_64K`.

Adding a policy changes the registry document a ledger stores, so ledgers made
before this module was imported (M3, M4 stage 3.1) cannot be reopened for
writing by a process that imports it; their records stay readable.

Import as:

import m4_runtime.policies_m4 as m4poli
"""

import dataclasses
import logging
import types

import m3_runtime.policies as m3poli

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class MaxTokensPolicy(m3poli.Policy):
    """
    A default-effort policy whose key names its max_tokens.

    Same fields as `Policy`, so its fingerprint differs from `H5`'s only by
    `max_output`.
    """

    @property
    def key(self) -> str:
        """
        Return the registry key.

        :return: e.g. `anthropic/claude-haiku-5-5,max_tokens=64000`
        """
        return f"{self.model},max_tokens={self.max_output}"


H5_64K = MaxTokensPolicy(
    "anthropic/claude-haiku-5-5",
    ("claude-haiku-5-5",),
    1_000_000,
    64_000,
    "adaptive",
    None,
    m3poli.Rates(100, 125, 10, 500),
    m3poli.Rates(500, 625, 50, 2500),
    100_000,
)
ADDED = (H5_64K,)


def install() -> None:
    """
    Add the M4 policies to M3's registry once; refuse a clashing key.
    """
    current = dict(m3poli.POLICIES)
    for policy in ADDED:
        if current.get(policy.key, policy) != policy:
            raise RuntimeError(f"Registry key {policy.key} already pinned")
        current[policy.key] = policy
    m3poli.POLICIES = types.MappingProxyType(current)


install()
