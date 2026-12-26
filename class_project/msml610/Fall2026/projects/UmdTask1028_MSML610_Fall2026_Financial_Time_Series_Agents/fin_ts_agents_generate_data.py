#!/usr/bin/env python
"""
Generate the inputs of the benchmark cases and their manifest, or check them.

For each case and variant, the script builds the frames with
`cases/fts_<id>/fts_<id>_data.py`, writes them as CSV with `params.json` into
`<OUTPUT_DIR>/fts_<id>/<variant>/`, and records the SHA-256 and the row count of
each file in `<OUTPUT_DIR>/manifest.json`. See
`docs/02.2-design.data_generation.md`.

Each case dir must hold:
- `fts_<id>_spec.py` with `SPEC`, a `fin_ts_agents_types.CaseSpec`
- `fts_<id>_data.py` with
  `build_variant(spec, variant, rng) -> Dict[str, pd.DataFrame]`, one frame per
  input file of the spec

Run it in the benchmark image: the random streams are only reproducible with the
same NumPy build (`D21`).

Without `--case_id`, the script processes only the cases of the published pilot,
`fin_ts_agents_types.PILOT_CASE_IDS`; a case of the follow-up is processed only
when `--case_id` names it (`D70`). By default the data come from the public
`MASTER_SEED`; `--master_seed_file` reads the private seed of the follow-up, and
then the script writes only outside the project dir.

Usage:
> python fin_ts_agents_generate_data.py --output_dir data
> python fin_ts_agents_generate_data.py --output_dir data --case_id FTS-01A
> python fin_ts_agents_generate_data.py --output_dir data --check
# The private data of a follow-up case, outside the repo:
> python fin_ts_agents_generate_data.py --output_dir <PRIVATE_DIR>/data \
    --case_id FTS-03A --master_seed_file <PRIVATE_DIR>/master_seed.txt

Import as:

import fin_ts_agents_generate_data as fitagda
"""

import argparse
import hashlib
import importlib
import io
import json
import logging
import os
import platform
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import fin_ts_agents_datagen as fitadata
import fin_ts_agents_types as fitatype
import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Fixed CSV format of every generated file.
_FLOAT_FORMAT = "%.10g"

# File bytes and row count (None for `params.json`) by file name.
_Files = Dict[str, Tuple[bytes, Any]]


# #############################################################################
# Case modules
# #############################################################################


def _load_case(cases_dir: str, case_id: str) -> Tuple[fitatype.CaseSpec, Any]:
    """
    Import the spec and the data builder of a case.

    :return: the `CaseSpec` and the module with `build_variant()`
    """
    case_name = fitatype.get_case_name(case_id)
    case_dir = os.path.join(cases_dir, case_name)
    if not os.path.isdir(case_dir):
        raise ValueError(f"Missing case dir '{case_dir}'")
    if case_dir not in sys.path:
        sys.path.insert(0, case_dir)
    spec_module = importlib.import_module(f"{case_name}_spec")
    data_module = importlib.import_module(f"{case_name}_data")
    spec = spec_module.SPEC
    if not isinstance(spec, fitatype.CaseSpec) or spec.case_id != case_id:
        raise ValueError(
            f"'{case_name}_spec.SPEC' is not the CaseSpec of {case_id}"
        )
    return spec, data_module


def _get_case_ids(cases_dir: str, requested: List[str]) -> List[str]:
    """
    Return the requested case ids, or every pilot case that has a case dir.

    A case outside `fitatype.PILOT_CASE_IDS` is generated only on request
    (`D70`).
    """
    if requested:
        for case_id in requested:
            fitatype.check_case_id(case_id)
        case_ids = sorted(set(requested))
    else:
        case_ids = [
            case_id
            for case_id in fitatype.PILOT_CASE_IDS
            if os.path.isdir(
                os.path.join(cases_dir, fitatype.get_case_name(case_id))
            )
        ]
    return case_ids


# #############################################################################
# Generation
# #############################################################################


def _frame_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Serialize a frame in the fixed CSV format; NaN becomes an empty field.
    """
    buffer = io.StringIO()
    df.to_csv(
        buffer, index=False, float_format=_FLOAT_FORMAT, lineterminator="\n"
    )
    return buffer.getvalue().encode("utf-8")


def _read_master_seed(path: Optional[str]) -> int:
    """
    Read the private master seed from a file, so it is never on a command line.

    :param path: a file with one non-negative integer, or `None`
    :return: the seed in the file, or the public `MASTER_SEED` for `None`
    """
    if path is None:
        return fitatype.MASTER_SEED
    with open(path, encoding="utf-8") as file:
        text = file.read().strip()
    if not text.isdigit():
        raise ValueError(f"'{path}' must hold one non-negative integer")
    return int(text)


def _check_private_output(output_dir: str, master_seed: int) -> None:
    """
    Refuse to write the data of a private seed inside the project dir.

    The inputs of a private seed must stay out of Git until the trials end.
    """
    if master_seed == fitatype.MASTER_SEED:
        return
    out = os.path.realpath(output_dir)
    project = os.path.realpath(_PROJECT_DIR)
    if out == project or out.startswith(project + os.sep):
        raise ValueError(
            f"A private master seed writes only outside '{project}', not to"
            f" '{output_dir}'"
        )


def _build_variant_files(
    spec: fitatype.CaseSpec,
    data_module: Any,
    variant: fitatype.VariantSpec,
    master_seed: int,
) -> _Files:
    """
    Build the bytes of every input file of one variant.
    """
    rng = fitadata.make_rng(
        spec.case_id, variant.variant_no, master_seed=master_seed
    )
    frames = data_module.build_variant(spec, variant, rng)
    if sorted(frames) != sorted(spec.input_files):
        raise ValueError(
            f"{spec.case_id} {variant.get_name()}: build_variant() returned"
            f" {sorted(frames)}, expected {sorted(spec.input_files)}"
        )
    files: _Files = {}
    for name in spec.input_files:
        files[name] = (_frame_to_csv_bytes(frames[name]), len(frames[name]))
    params_text = json.dumps(variant.params, indent=2, sort_keys=True) + "\n"
    files[fitatype.PARAMS_FILE] = (params_text.encode("utf-8"), None)
    return files


def _get_variant_entry(
    spec: fitatype.CaseSpec,
    variant: fitatype.VariantSpec,
    files: _Files,
    master_seed: int,
) -> Dict[str, Any]:
    """
    Return the manifest entry of one variant.
    """
    seed = fitatype.get_seed(
        spec.case_id, variant.variant_no, master_seed=master_seed
    )
    entry = {
        "seed": list(seed),
        "params": variant.params,
        "edge_cases": list(variant.edge_cases),
        "structural_change": variant.structural_change,
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "rows": rows}
            for name, (data, rows) in sorted(files.items())
        },
    }
    return entry


def _get_versions() -> Dict[str, str]:
    """
    Return the versions that the random streams depend on.
    """
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    return versions


def _get_data_version(cases: Dict[str, Any]) -> str:
    """
    Return the first 12 hex chars of the SHA-256 of the sorted list of files.
    """
    lines = []
    for case_id, case in sorted(cases.items()):
        for variant_name, variant in sorted(case["variants"].items()):
            for name, info in sorted(variant["files"].items()):
                lines.append(f"{case_id}/{variant_name}/{name} {info['sha256']}")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return digest[:12]


def _read_manifest(output_dir: str) -> Dict[str, Any]:
    """
    Return the manifest in `output_dir`, or an empty dict if there is none.
    """
    path = fitatype.get_manifest_path(output_dir)
    manifest: Dict[str, Any] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            manifest = json.load(file)
    return manifest


def generate(
    output_dir: str,
    cases_dir: str,
    case_ids: List[str],
    *,
    master_seed: int = fitatype.MASTER_SEED,
) -> Dict[str, Any]:
    """
    Write the inputs of the cases and update the manifest.

    The variant dirs of each case are replaced; other cases keep their files and
    manifest entries, which must come from the same versions and master seed.

    :param master_seed: the public `MASTER_SEED` by default; a private seed
        writes only outside the project dir (`D70`)
    :return: the new manifest
    """
    _check_private_output(output_dir, master_seed)
    manifest = _read_manifest(output_dir)
    versions = _get_versions()
    cases: Dict[str, Any] = dict(manifest.get("cases", {}))
    kept = sorted(set(cases) - set(case_ids))
    if kept and manifest.get("master_seed") != master_seed:
        raise ValueError(
            f"The manifest in '{output_dir}' comes from another master seed:"
            f" regenerate all the cases, not only {case_ids}"
        )
    if kept and manifest.get("versions") != versions:
        raise ValueError(
            f"The manifest has versions {manifest.get('versions')} but this run"
            f" has {versions}: regenerate all the cases, not only {case_ids}"
        )
    for case_id in case_ids:
        spec, data_module = _load_case(cases_dir, case_id)
        variants: Dict[str, Any] = {}
        for variant in spec.get_variants():
            files = _build_variant_files(spec, data_module, variant, master_seed)
            variant_dir = fitatype.get_variant_dir(
                output_dir, case_id, variant.get_name()
            )
            if os.path.isdir(variant_dir):
                shutil.rmtree(variant_dir)
            os.makedirs(variant_dir)
            for name, (data, _) in files.items():
                with open(os.path.join(variant_dir, name), "wb") as file:
                    file.write(data)
            variants[variant.get_name()] = _get_variant_entry(
                spec, variant, files, master_seed
            )
            _LOG.info(
                "Wrote %s %s to '%s'", case_id, variant.get_name(), variant_dir
            )
        cases[case_id] = {"variants": variants}
    manifest = {
        "schema_version": fitatype.SCHEMA_VERSION,
        "data_version": _get_data_version(cases),
        "master_seed": master_seed,
        "versions": versions,
        "cases": cases,
    }
    fitatype.write_json(manifest, fitatype.get_manifest_path(output_dir))
    return manifest


# #############################################################################
# Check
# #############################################################################


def check(
    output_dir: str,
    cases_dir: str,
    case_ids: List[str],
    *,
    master_seed: int = fitatype.MASTER_SEED,
) -> List[str]:
    """
    Regenerate the cases in memory and compare them with the manifest and the
    files on disk.

    :param master_seed: the seed of the data, as in `generate()`
    :return: the problems; empty if the data reproduce
    """
    manifest = _read_manifest(output_dir)
    if not manifest:
        return [f"No manifest in '{output_dir}'"]
    problems: List[str] = []
    if manifest.get("master_seed") != master_seed:
        problems.append("The manifest comes from another master seed")
    versions = _get_versions()
    if manifest["versions"] != versions:
        problems.append(
            f"The manifest has versions {manifest['versions']}, this run {versions}"
        )
    if manifest["data_version"] != _get_data_version(manifest["cases"]):
        problems.append("data_version does not match the files of the manifest")
    for case_id in case_ids:
        if case_id not in manifest["cases"]:
            problems.append(f"{case_id}: not in the manifest")
            continue
        spec, data_module = _load_case(cases_dir, case_id)
        expected_variants = manifest["cases"][case_id]["variants"]
        names = [variant.get_name() for variant in spec.get_variants()]
        if sorted(names) != sorted(expected_variants):
            problems.append(
                f"{case_id}: variants {sorted(names)} differ from the manifest"
                f" {sorted(expected_variants)}"
            )
        for variant in spec.get_variants():
            name = variant.get_name()
            if name not in expected_variants:
                continue
            files = _build_variant_files(spec, data_module, variant, master_seed)
            entry = _get_variant_entry(spec, variant, files, master_seed)
            if entry != expected_variants[name]:
                problems.append(f"{case_id} {name}: regenerated data differ")
            variant_dir = fitatype.get_variant_dir(output_dir, case_id, name)
            for file_name, info in sorted(
                expected_variants[name]["files"].items()
            ):
                path = os.path.join(variant_dir, file_name)
                if not os.path.isfile(path):
                    problems.append(f"{case_id} {name}: missing '{file_name}'")
                    continue
                with open(path, "rb") as file:
                    digest = hashlib.sha256(file.read()).hexdigest()
                if digest != info["sha256"]:
                    problems.append(
                        f"{case_id} {name}: '{file_name}' on disk differs from"
                        " the manifest"
                    )
    return problems


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        action="store",
        required=True,
        help="Dir of the generated data, e.g., data",
    )
    parser.add_argument(
        "--case_id",
        action="append",
        default=[],
        help=(
            "Case to process, e.g., FTS-01A; repeat it; default: every pilot"
            " case dir (D70)"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate in memory and compare with the manifest; write nothing",
    )
    parser.add_argument(
        "--cases_dir",
        action="store",
        default=os.path.join(_PROJECT_DIR, "cases"),
        help="Dir of the case dirs",
    )
    parser.add_argument(
        "--master_seed_file",
        action="store",
        default=None,
        help="File with the private master seed of the follow-up (D70);"
        " default: the public MASTER_SEED",
    )
    parser.add_argument(
        "--log_level", action="store", default="INFO", help="Logging level"
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    case_ids = _get_case_ids(args.cases_dir, args.case_id)
    if not case_ids:
        raise ValueError(f"No case dir in '{args.cases_dir}'")
    master_seed = _read_master_seed(args.master_seed_file)
    if args.check:
        problems = check(
            args.output_dir, args.cases_dir, case_ids, master_seed=master_seed
        )
        for problem in problems:
            print(f"- {problem}")
        print(f"check: {len(problems)} problems in {len(case_ids)} cases")
        rc = 1 if problems else 0
    else:
        # Refuse a private seed inside the project before creating any dir.
        _check_private_output(args.output_dir, master_seed)
        os.makedirs(args.output_dir, exist_ok=True)
        manifest = generate(
            args.output_dir, args.cases_dir, case_ids, master_seed=master_seed
        )
        print(
            f"generated {len(case_ids)} cases, data_version"
            f" {manifest['data_version']}"
        )
        rc = 0
    return rc


if __name__ == "__main__":
    sys.exit(_main(_parse()))
