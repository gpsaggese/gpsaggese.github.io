"""
Test the layer scan of agent images on synthetic `docker save` archives.

Import as:

import test_fin_ts_agents_scan_image as tfascim
"""

import gzip
import io
import json
import logging
import os
import pathlib
import shutil
import sys
import tarfile
from typing import Dict, List

import fin_ts_agents_scan_image as fitascim
import pytest

_LOG = logging.getLogger(__name__)


def _write_task(task_dir: pathlib.Path) -> None:
    """
    Write a small task dir with visible, hidden, and expected files.
    """
    files = {
        "tests/visible/prices.csv": "date,close\n2026-01-05,100\n",
        "tests/hidden_1/prices.csv": "date,close\n2026-01-05,101\n",
        "tests/expected/visible/returns.csv": "date,simple_return\n2026-01-05,\n",
        "tests/contract.json": '{"outputs": []}\n',
        "tests/test.sh": "#!/bin/bash\n",
        "tests/empty.txt": "",
        "solution/solve.py": "print('reference')\n",
        "environment/app/input/prices.csv": "date,close\n2026-01-05,100\n",
    }
    for rel, text in files.items():
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _make_layer(files: Dict[str, bytes], *, compress: bool) -> bytes:
    """
    Return a layer tar with the given files, gzip-compressed or not.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("app/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/tests"
        tar.addfile(link)
    data = buffer.getvalue()
    return gzip.compress(data, mtime=0) if compress else data


def _make_archive(path: pathlib.Path, layers: List[bytes]) -> None:
    """
    Write an OCI-like `docker save` archive with the given layer tars.
    """
    names = [f"blobs/sha256/{i:064d}" for i in range(len(layers))]
    manifest = [{"Config": "config.json", "RepoTags": ["x:1"], "Layers": names}]
    with tarfile.open(path, "w") as archive:
        members = {"manifest.json": json.dumps(manifest).encode()}
        members.update(zip(names, layers))
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _leaky_archive(path: pathlib.Path) -> None:
    """
    Write an archive whose second layer holds a visible input and a planted
    expected output, which a third layer deletes.
    """
    base = _make_layer({"usr/bin/tool": b"binary"}, compress=False)
    app = _make_layer(
        {
            "app/input/prices.csv": b"date,close\n2026-01-05,100\n",
            "./tmp/leak.csv": b"date,simple_return\n2026-01-05,\n",
            "app/empty.txt": b"",
        },
        compress=True,
    )
    cleanup = _make_layer({"tmp/.wh.leak.csv": b""}, compress=False)
    _make_archive(path, [base, app, cleanup])


# #############################################################################
# Test_get_forbidden_hashes
# #############################################################################


class Test_get_forbidden_hashes:
    """
    Check which files of a task are forbidden in the agent image.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the visible files and empty files are allowed.
        """
        # Prepare inputs.
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        # Run test.
        forbidden = fitascim.get_forbidden_hashes(
            str(task_dir), forbidden_dirs=[]
        )
        # Check outputs.
        sources = sorted(
            os.path.relpath(p, task_dir) for p in forbidden.values()
        )
        assert sources == [
            "solution/solve.py",
            "tests/expected/visible/returns.csv",
            "tests/hidden_1/prices.csv",
            "tests/test.sh",
        ]

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an extra dir is forbidden too.
        """
        # Prepare inputs.
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        extra_dir = tmp_path / "data_expected"
        extra_dir.mkdir()
        (extra_dir / "metrics.json").write_text('{"sharpe": 1.5}\n')
        # Run test.
        forbidden = fitascim.get_forbidden_hashes(
            str(task_dir), forbidden_dirs=[str(extra_dir)]
        )
        # Check outputs.
        assert str(extra_dir / "metrics.json") in forbidden.values()

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check the case dir and the manifest: the instruction and the pipeline
        of the case are allowed, its other files and the manifest are not.
        """
        # Prepare inputs.
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        files = {
            "task/instruction.md": "Compute the returns.\n",
            "task/environment/app/pipeline/step.py": "print('step')\n",
            "cases/fts_01a/instruction.md": "Compute the returns.\n",
            "cases/fts_01a/pipeline/step.py": "print('step')\n",
            "cases/fts_01a/fts_01a_reference.py": "print('ref')\n",
            "cases/fts_01a/negatives/neg.py": "print('neg')\n",
            "data/manifest.json": '{"master_seed": 1}\n',
        }
        for rel, text in files.items():
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        # Run test.
        forbidden = fitascim.get_forbidden_hashes(
            str(task_dir),
            forbidden_dirs=[str(tmp_path / "cases" / "fts_01a")],
            forbidden_files=[str(tmp_path / "data" / "manifest.json")],
        )
        # Check outputs.
        sources = sorted(
            os.path.relpath(p, tmp_path) for p in forbidden.values()
        )
        assert sources == [
            "cases/fts_01a/fts_01a_reference.py",
            "cases/fts_01a/negatives/neg.py",
            "data/manifest.json",
            "task/solution/solve.py",
            "task/tests/expected/visible/returns.csv",
            "task/tests/hidden_1/prices.csv",
            "task/tests/test.sh",
        ]

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a missing forbidden file is an error.
        """
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        with pytest.raises(ValueError, match="Missing file"):
            fitascim.get_forbidden_hashes(
                str(task_dir),
                forbidden_dirs=[],
                forbidden_files=[str(tmp_path / "manifest.json")],
            )


# #############################################################################
# Test_list_archive_layers
# #############################################################################


class Test_list_archive_layers:
    """
    Check the listing of the layers of an archive.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check every regular file of every layer, compressed or not.
        """
        # Prepare inputs.
        archive = tmp_path / "image.tar"
        _leaky_archive(archive)
        # Run test.
        layers = fitascim.list_archive_layers(str(archive))
        # Check outputs.
        paths = [[file["path"] for file in layer["files"]] for layer in layers]
        assert paths == [
            ["/usr/bin/tool"],
            ["/app/input/prices.csv", "/tmp/leak.csv", "/app/empty.txt"],
            ["/tmp/.wh.leak.csv"],
        ]


# #############################################################################
# Test_scan
# #############################################################################


class Test_scan:
    """
    Check the matches and the exit code of the scan.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a file deleted in a later layer is still found.
        """
        # Prepare inputs.
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        archive = tmp_path / "image.tar"
        _leaky_archive(archive)
        forbidden = fitascim.get_forbidden_hashes(
            str(task_dir), forbidden_dirs=[]
        )
        # Run test.
        matches = fitascim.find_matches(
            fitascim.list_archive_layers(str(archive)), forbidden
        )
        # Check outputs.
        assert [(m["path"], m["layer"][-1]) for m in matches] == [
            ("/tmp/leak.csv", "1")
        ]
        assert matches[0]["source"].endswith(
            "tests/expected/visible/returns.csv"
        )

    @pytest.mark.parametrize("is_leaky,rc", [(True, 1), (False, 0)])
    def test2(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        is_leaky: bool,
        rc: int,
    ) -> None:
        """
        Check the exit code and the listing of the executable.
        """
        # Prepare inputs.
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        source = tmp_path / "source.tar"
        if is_leaky:
            _leaky_archive(source)
        else:
            _make_archive(
                source, [_make_layer({"bin/sh": b"sh"}, compress=True)]
            )
        monkeypatch.setattr(
            fitascim,
            "_save_image",
            lambda image, path: shutil.copyfile(source, path),
        )
        monkeypatch.setattr(fitascim, "_get_image_id", lambda image: "sha256:1")
        listing = tmp_path / "listing.json"
        summary = tmp_path / "summary.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "scan",
                "--image",
                "x:1",
                "--task_dir",
                str(task_dir),
                "--listing_json",
                str(listing),
                "--summary_json",
                str(summary),
            ],
        )
        # Run test.
        actual = fitascim._main(fitascim._parse())
        # Check outputs.
        assert actual == rc
        with open(listing) as file:
            report = json.load(file)
        assert len(report["matches"]) == (1 if is_leaky else 0)
        assert report["n_files"] == (5 if is_leaky else 1)
        assert report["image_id"] == "sha256:1"
        with open(summary) as file:
            summary_report = json.load(file)
        assert summary_report["matches"] == report["matches"]
        assert [layer["n_files"] for layer in summary_report["layers"]] == [
            len(layer["files"]) for layer in report["layers"]
        ]

    @pytest.mark.parametrize("path", fitascim.DEFAULT_FORBIDDEN_FILES)
    def test3(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        path: str,
    ) -> None:
        """
        Check that the command line forbids each data manifest by default,
        and names it relative to the project dir, without a host path.
        """
        # Prepare inputs.
        monkeypatch.chdir(fitascim._PROJECT_DIR)
        task_dir = tmp_path / "task"
        _write_task(task_dir)
        with open(path, "rb") as file:
            content = file.read()
        source = tmp_path / "source.tar"
        _make_archive(
            source, [_make_layer({"app/copy.json": content}, compress=False)]
        )
        monkeypatch.setattr(
            fitascim,
            "_save_image",
            lambda image, archive: shutil.copyfile(source, archive),
        )
        monkeypatch.setattr(fitascim, "_get_image_id", lambda image: "sha256:1")
        listing = tmp_path / "listing.json"
        argv = ["scan", "--image", "x:1", "--task_dir", str(task_dir)]
        monkeypatch.setattr(sys, "argv", argv + ["--listing_json", str(listing)])
        # Run test.
        actual = fitascim._main(fitascim._parse())
        # Check outputs.
        assert actual == 1
        with open(listing) as file:
            report = json.load(file)
        rel_path = os.path.relpath(path, fitascim._PROJECT_DIR)
        assert [m["source"] for m in report["matches"]] == [rel_path]
        assert report["forbidden_files"] == [
            "data/manifest.json",
            "data/verification_manifest.json",
        ]
