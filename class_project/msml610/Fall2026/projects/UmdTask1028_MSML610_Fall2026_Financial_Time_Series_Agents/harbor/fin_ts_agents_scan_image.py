#!/usr/bin/env python
"""
List every file of every layer of an agent image and fail on any grading file.

The script saves the image with `docker save`, reads each layer tar, and hashes
every regular file with SHA-256, so that a file added in one layer and deleted
in a later one is still found. A file is forbidden if its content equals a file
of the task's `tests/` or `solution/`, of a `--forbidden_dir` (e.g., the case
dir in `cases/` and the expected outputs in `data/`), or a `--forbidden_file`,
except the files that the agent sees by design and empty files. The command
line always forbids the 2 data manifests of the project, `data/manifest.json`
with the seeds and `data/verification_manifest.json` with the checksums of the
expected outputs (`D52`), like the expected outputs. The files seen by design
are `tests/visible/`, `tests/contract.json`, the task's `instruction.md`, and
the task's `environment/app/pipeline/`, which comes from the case dir. See
`docs/02.4-design.verification.md`, section "Isolation and Tampering Tests".

Limitation: the scan compares whole-file hashes only. It finds an exact copy of
a grading file, but not a changed, partial, compressed, or encoded copy, e.g.,
the expected values pasted into a script, or a file inside an archive.

It needs only the standard library and the `docker` CLI, and runs on the Mac
host.

Usage:
> python3 harbor/fin_ts_agents_scan_image.py --image <IMAGE> \
    --task_dir tasks/fts-01a --forbidden_dir cases/fts_01a \
    --forbidden_dir data/fts_01a/expected \
    --forbidden_dir data/fts_01a/hidden_1 \
    --summary_json <DIR>/scan.json

Exit code: 0 if no layer holds a forbidden file, 1 otherwise.

Import as:

import fin_ts_agents_scan_image as fitascim
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
from typing import IO, Any, Dict, List, Optional, Sequence, Set

_LOG = logging.getLogger(__name__)

# SHA-256 of an empty file, which carries no information.
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Files that the command line always forbids: the seeds of the hidden inputs
# and the checksums of the expected outputs (`D52`).
DEFAULT_FORBIDDEN_FILES = (
    os.path.join(_PROJECT_DIR, "data", "manifest.json"),
    os.path.join(_PROJECT_DIR, "data", "verification_manifest.json"),
)

# #############################################################################
# Forbidden hashes
# #############################################################################


def _hash_stream(stream: IO[bytes]) -> str:
    """
    Return the SHA-256 of a binary stream.
    """
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def _hash_dir(root: str) -> Dict[str, str]:
    """
    Return SHA-256 -> relative path for the regular files under `root`.
    """
    hashes: Dict[str, str] = {}
    for dir_path, dir_names, file_names in os.walk(root):
        dir_names.sort()
        for name in sorted(file_names):
            path = os.path.join(dir_path, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            with open(path, "rb") as file:
                sha = _hash_stream(file)
            hashes.setdefault(sha, os.path.relpath(path, root))
    return hashes


def _hash_file(path: str) -> str:
    """
    Return the SHA-256 of a regular file.
    """
    with open(path, "rb") as file:
        sha = _hash_stream(file)
    return sha


def get_visible_hashes(task_dir: str) -> Set[str]:
    """
    Return the hashes of the files of a task that the agent sees by design.
    """
    tests_dir = os.path.join(task_dir, "tests")
    visible = set(_hash_dir(os.path.join(tests_dir, "visible")))
    pipeline_dir = os.path.join(task_dir, "environment", "app", "pipeline")
    if os.path.isdir(pipeline_dir):
        visible.update(_hash_dir(pipeline_dir))
    for path in (
        os.path.join(tests_dir, "contract.json"),
        os.path.join(task_dir, "instruction.md"),
    ):
        if os.path.isfile(path):
            visible.add(_hash_file(path))
    return visible


def get_forbidden_hashes(
    task_dir: str,
    *,
    forbidden_dirs: List[str],
    forbidden_files: Sequence[str] = (),
) -> Dict[str, str]:
    """
    Return SHA-256 -> source path of every file the agent image must not hold.

    :param task_dir: a task dir with `tests/` and `solution/`
    :param forbidden_dirs: more dirs to forbid, e.g., the case dir and the
        expected outputs
    :param forbidden_files: more files to forbid, e.g., the data manifest
    :return: the forbidden hashes, without the visible files and empty files
    """
    visible = get_visible_hashes(task_dir)
    roots = [
        os.path.join(task_dir, "tests"),
        os.path.join(task_dir, "solution"),
        *forbidden_dirs,
    ]
    candidates: Dict[str, str] = {}
    for root in roots:
        if not os.path.isdir(root):
            raise ValueError(f"Missing dir '{root}'")
        for sha, rel in _hash_dir(root).items():
            candidates.setdefault(sha, os.path.join(root, rel))
    for path in forbidden_files:
        if os.path.islink(path) or not os.path.isfile(path):
            raise ValueError(f"Missing file '{path}'")
        candidates.setdefault(_hash_file(path), path)
    forbidden = {
        sha: source
        for sha, source in candidates.items()
        if sha not in visible and sha != _EMPTY_SHA256
    }
    return forbidden


# #############################################################################
# Image layers
# #############################################################################


def _list_layer(layer: tarfile.TarFile) -> List[Dict[str, Any]]:
    """
    Return path, size, and SHA-256 of each regular file of one layer.
    """
    files = []
    for member in layer:
        if not member.isreg():
            continue
        stream = layer.extractfile(member)
        if stream is None:
            continue
        name = member.name.removeprefix("./")
        files.append(
            {
                "path": "/" + name.lstrip("/"),
                "size": member.size,
                "sha256": _hash_stream(stream),
            }
        )
    return files


def list_archive_layers(archive_path: str) -> List[Dict[str, Any]]:
    """
    Return the files of every layer of a `docker save` archive.

    The archive may be a Docker archive or an OCI layout; both have a
    `manifest.json` that lists the layer tars, which may be compressed.

    :return: one `{"layer": <path in the archive>, "files": [...]}` per layer,
        in the order of the manifest
    """
    layers = []
    with tarfile.open(archive_path, "r:") as archive:
        manifest_file = archive.extractfile("manifest.json")
        if manifest_file is None:
            raise ValueError(f"'{archive_path}' has no manifest.json")
        manifest = json.load(manifest_file)
        if len(manifest) != 1:
            raise ValueError(f"Expected 1 image, found {len(manifest)}")
        for layer_name in manifest[0]["Layers"]:
            layer_file = archive.extractfile(layer_name)
            if layer_file is None:
                raise ValueError(f"Missing layer '{layer_name}'")
            with tarfile.open(fileobj=layer_file, mode="r:*") as layer:
                files = _list_layer(layer)
            layers.append({"layer": layer_name, "files": files})
    return layers


def find_matches(
    layers: List[Dict[str, Any]], forbidden: Dict[str, str]
) -> List[Dict[str, str]]:
    """
    Return every layer file whose hash is forbidden.
    """
    matches = []
    for layer in layers:
        for file in layer["files"]:
            if file["sha256"] in forbidden:
                matches.append(
                    {
                        "layer": layer["layer"],
                        "path": file["path"],
                        "sha256": file["sha256"],
                        "source": forbidden[file["sha256"]],
                    }
                )
    return matches


def _save_image(image: str, archive_path: str) -> None:
    """
    Write the image to a tar archive with `docker save`.
    """
    subprocess.run(["docker", "save", "-o", archive_path, image], check=True)


def _get_image_id(image: str) -> Optional[str]:
    """
    Return the ID of a local image, or None if `docker` cannot read it.
    """
    cmd = ["docker", "image", "inspect", "--format", "{{.Id}}", image]
    try:
        result = subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    image_id = result.stdout.strip() or None
    return image_id


def get_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return a report without the listing of the files of each layer.
    """
    summary = {key: value for key, value in report.items() if key != "layers"}
    summary["layers"] = [
        {"layer": layer["layer"], "n_files": len(layer["files"])}
        for layer in report["layers"]
    ]
    return summary


def scan_image(
    image: str,
    task_dir: str,
    *,
    forbidden_dirs: List[str],
    forbidden_files: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Scan every layer of an image for the grading files of a task.

    :return: the image and its ID, its layers with their files, the forbidden
        hashes, and the matches
    """
    forbidden = get_forbidden_hashes(
        task_dir, forbidden_dirs=forbidden_dirs, forbidden_files=forbidden_files
    )
    with tempfile.TemporaryDirectory(prefix="fts_scan_") as tmp_dir:
        archive_path = os.path.join(tmp_dir, "image.tar")
        _save_image(image, archive_path)
        layers = list_archive_layers(archive_path)
    report = {
        "image": image,
        "image_id": _get_image_id(image),
        "task_dir": task_dir,
        "forbidden_dirs": forbidden_dirs,
        "forbidden_files": list(forbidden_files),
        "n_layers": len(layers),
        "n_files": sum(len(layer["files"]) for layer in layers),
        "n_forbidden_hashes": len(forbidden),
        "forbidden": forbidden,
        "matches": find_matches(layers, forbidden),
        "layers": layers,
    }
    return report


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--image", action="store", required=True)
    parser.add_argument("--task_dir", action="store", required=True)
    parser.add_argument(
        "--forbidden_dir",
        action="append",
        default=[],
        help="More dirs whose files are forbidden; repeatable",
    )
    parser.add_argument(
        "--forbidden_file",
        action="append",
        default=[],
        help="More files whose content is forbidden, besides"
        " `DEFAULT_FORBIDDEN_FILES`; repeatable",
    )
    parser.add_argument(
        "--listing_json",
        action="store",
        default="",
        help="Write the full report, with every layer file, to this path",
    )
    parser.add_argument(
        "--summary_json",
        action="store",
        default="",
        help="Write the report without the files of each layer to this path",
    )
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _get_report_path(path: str) -> str:
    """
    Return a path relative to the current dir if it is below it, else the path.

    Run from the project dir, the report then holds no host path.
    """
    rel_path = os.path.relpath(path)
    if rel_path == os.pardir or rel_path.startswith(os.pardir + os.sep):
        rel_path = path
    return rel_path


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    given = {os.path.realpath(path) for path in args.forbidden_file}
    forbidden_files = list(args.forbidden_file) + [
        _get_report_path(path)
        for path in DEFAULT_FORBIDDEN_FILES
        if os.path.realpath(path) not in given
    ]
    report = scan_image(
        args.image,
        args.task_dir,
        forbidden_dirs=args.forbidden_dir,
        forbidden_files=forbidden_files,
    )
    if args.listing_json:
        with open(args.listing_json, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, sort_keys=True)
    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8") as file:
            json.dump(get_summary(report), file, indent=2, sort_keys=True)
    print(
        f"image={report['image']} image_id={report['image_id']}"
        f" layers={report['n_layers']}"
        f" files={report['n_files']}"
        f" forbidden_hashes={report['n_forbidden_hashes']}"
        f" matches={len(report['matches'])}"
    )
    for match in report["matches"]:
        print(
            f"FORBIDDEN {match['path']} in {match['layer']} = {match['source']}"
        )
    rc = 1 if report["matches"] else 0
    return rc


if __name__ == "__main__":
    sys.exit(_main(_parse()))
