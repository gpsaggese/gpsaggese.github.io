"""Shared v2 calibration and live probing requirements."""

from typing import Sequence

import research.Noesis.checker.checker_models as rnochmod

HEALTHY = "meta-llama/llama-3.3-70b-instruct"
WEAK = "meta-llama/llama-3.1-8b-instruct"
TARGETS = tuple(
    rnochmod.CalibrationTarget(rnochmod.CalibrationRole.HEALTHY, slug, HEALTHY)
    for slug in ("groq", "coreweave/fp16", "deepinfra/turbo")
) + (
    rnochmod.CalibrationTarget(
        rnochmod.CalibrationRole.WEAK, "deepinfra/fp8", WEAK
    ),
)
SCREEN_TARGETS = TARGETS[-2:]
MAX_TOKENS = 256
TIMEOUT = 15.0
MINIMUM = 150


def token_limit(bank: str, cap: int) -> int:
    """Use the same output budget for calibration and live checks."""
    return min(MAX_TOKENS if bank == "v2" else 64, cap)


def validate_calibration(
    targets: Sequence[rnochmod.CalibrationTarget],
    policy: rnochmod.CalibrationPolicy,
) -> None:
    """A two-target screen cannot qualify as a v2 calibration."""
    if (
        set(targets) != set(TARGETS)
        or policy.repetitions != 3
        or policy.healthy_required_accuracy != 1.0
        or policy.weak_maximum_accuracy != 0.6
        or policy.timeout_s != TIMEOUT
        or policy.max_tokens > MAX_TOKENS
    ):
        raise ValueError("v2 requires the full four-target calibration policy")
