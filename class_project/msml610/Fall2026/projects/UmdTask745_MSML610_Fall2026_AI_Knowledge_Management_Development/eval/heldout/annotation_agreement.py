"""Calculate agreement between two answer-grading CSVs, without assuming grader identity."""

import argparse
import csv
from collections import Counter
from pathlib import Path


def read_grades(path: Path) -> dict[int, int]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            answer_id, grade = int(row["answer_id"]), int(row["grade"])
            if answer_id in result or grade not in (0, 1, 2):
                raise ValueError(f"Duplicate answer or invalid grade in {path}: {row}")
            result[answer_id] = grade
    return result


def agreement(first: dict[int, int], second: dict[int, int]) -> dict:
    if not first or first.keys() != second.keys():
        raise ValueError("Both graders must grade the same nonempty set of answers.")
    n = len(first)
    matches = sum(first[i] == second[i] for i in first)
    observed = matches / n
    count_first, count_second = Counter(first.values()), Counter(second.values())
    expected = sum(count_first[g] * count_second[g] for g in (0, 1, 2)) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {
        "n": n,
        "matches": matches,
        "observed": observed,
        "expected": expected,
        "kappa": kappa,
        "disagreements": [i for i in sorted(first) if first[i] != second[i]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grader_one", type=Path)
    parser.add_argument("grader_two", type=Path)
    args = parser.parse_args()
    result = agreement(read_grades(args.grader_one), read_grades(args.grader_two))
    print(f"Exact agreement: {result['matches']}/{result['n']} ({result['observed']:.1%})")
    print(f"Expected chance agreement: {result['expected']:.2%}")
    kappa = result["kappa"]
    print(f"Cohen's kappa (unweighted): {kappa:.4f}" if kappa is not None else "Cohen's kappa: undefined")
    print(f"Disagreed answer IDs: {result['disagreements']}")


if __name__ == "__main__":
    main()
