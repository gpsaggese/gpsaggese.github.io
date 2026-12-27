"""Generate deterministic v2 candidates in a directory separate from v1."""

import argparse
import json
import os
import random
import string
from typing import Dict, Tuple

TAIL = "\n\nWork step by step. End with one final line in exactly this form:\nANSWER: <value>"
_WORDS = [
    "amber",
    "birch",
    "coral",
    "denim",
    "ember",
    "frost",
    "grove",
    "hazel",
    "ivory",
    "jade",
    "khaki",
    "lilac",
]


def _arithmetic(rng: random.Random) -> Tuple[str, str]:
    a = rng.randint(112, 989)
    b = rng.randint(23, 98)
    c = rng.randint(101, 999)
    return f"Compute {a} * {b} + {c}.", str(a * b + c)


def _ordering(rng: random.Random) -> Tuple[str, str]:
    words = rng.sample(_WORDS, 5)
    first = rng.randint(3, 5)
    swap = rng.randint(1, 4)
    prompt = (
        f"Start with this ordered list: {' '.join(words)}. "
        f"Move the item at position {first} to the front (positions start at 1). "
        f"Then swap the items at positions {swap} and {swap + 1}. "
        "Give the final items in order, separated by single spaces."
    )
    words.insert(0, words.pop(first - 1))
    words[swap - 1], words[swap] = words[swap], words[swap - 1]
    return prompt, " ".join(words)


def _text(rng: random.Random) -> Tuple[str, str]:
    letters = "".join(rng.sample(string.ascii_uppercase, 6))
    shift = rng.randint(2, 3)
    positions = sorted(rng.sample(range(1, 7), 3))
    a, b, c = positions
    prompt = (
        f"Start with {letters}. Move the first {shift} letters, in the same order, to the end. "
        f"Give the letters now at positions {a}, {b} and {c} (positions start at 1), joined together."
    )
    rotated = letters[shift:] + letters[:shift]
    return prompt, "".join(rotated[p - 1] for p in positions)


def build_bank(count: int = 940, *, seed: int) -> Tuple[Dict[str, object], ...]:
    """Interleave families so a short prefix exercises all three."""
    if count < 1:
        raise ValueError("count must be positive")
    generators = (_arithmetic, _ordering, _text)
    records = []
    prompts = set()
    while len(records) < count:
        generate = generators[len(records) % len(generators)]
        family = generate.__name__[1:]
        prompt, answer = generate(random.Random(seed))
        seed += 1
        if prompt in prompts:
            continue
        prompts.add(prompt)
        records.append(
            {
                "id": f"{family}-v2-{seed - 1}",
                "bank_version": "v2",
                "family": family,
                "generator_seed": seed - 1,
                "normalizer": "integer" if family == "arithmetic" else "exact",
                "prompt": prompt + TAIL,
                "answer": answer,
            }
        )
    return tuple(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=940)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    records = build_bank(args.count, seed=args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(
        os.path.join(args.output_dir, "candidates.jsonl"), "x", encoding="utf-8"
    ) as stream:
        stream.writelines(
            json.dumps(record, sort_keys=True) + "\n" for record in records
        )
