import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
hd = pytest.importorskip("hf_delete")

REV = "0123456789abcdef0123456789abcdef01234567"
SHARED = "cc" + "3" * 38
OLD = time.time() - 3 * 3600
MODELS = {
    "org/a": {"config.json": ("aa" + "1" * 38, "a config"),
              "model.safetensors": ("ab" + "2" * 38, "a" * 3000),
              "tokenizer.json": (SHARED, "shared tokenizer")},
    "org/b": {"config.json": ("bb" + "4" * 38, "b config"),
              "model.safetensors": ("bc" + "5" * 38, "b" * 2000),
              "tokenizer.json": (SHARED, "shared tokenizer")},
}


def blob_path(hub, blob):
    return hub / "blobs" / blob[:2] / blob


def make_hub(home):
    hub = home / "hub"
    for repo, files in MODELS.items():
        base = hub / ("models--" + repo.replace("/", "--"))
        (base / "refs").mkdir(parents=True)
        (base / "refs" / "main").write_text(REV)
        snap = base / "snapshots" / REV
        snap.mkdir(parents=True)
        for name, (blob, data) in files.items():
            b = blob_path(hub, blob)
            b.parent.mkdir(parents=True, exist_ok=True)
            b.write_text(data)
            os.utime(b, (OLD, OLD))
            (snap / name).symlink_to(os.path.relpath(b, snap))
    (hub / "blobs" / "aa" / ".lock").write_text("")
    (home / "xet" / "chunks").mkdir(parents=True)
    (home / "xet" / "chunks" / "x").write_text("x")
    return hub


def test_delete_one_model_keeps_the_other(tmp_path):
    from huggingface_hub import try_to_load_from_cache

    hub = make_hub(tmp_path)
    env = {**os.environ, "HF_HOME": str(tmp_path)}
    env.pop("HF_HUB_CACHE", None)
    res = subprocess.run([sys.executable, str(ROOT / "cluster" /
                                              "hf_delete.py"), "org/a"],
                         env=env, capture_output=True, text=True,
                         check=False)
    assert res.returncode == 0, res.stderr[-3000:]
    print(res.stdout)
    assert not (hub / "models--org--a").exists()
    for name, (blob, _) in MODELS["org/a"].items():
        assert blob_path(hub, blob).exists() == (blob == SHARED), name
    for name, (_, data) in MODELS["org/b"].items():
        path = try_to_load_from_cache("org/b", name, cache_dir=hub)
        assert isinstance(path, str), name
        assert Path(path).read_text() == data
    assert (hub / "blobs" / "aa" / ".lock").exists()
    assert not (tmp_path / "xet").exists()
    assert "freeing 3.0K from org/a" in res.stdout
    assert "org/b" not in res.stdout
    assert "removed 2 orphaned blob files, 0.00 GB" in res.stdout
    assert ("skipped 0 orphaned blob files modified in the last 2 hours"
            in res.stdout)
    assert "removed xet cache" in res.stdout


def test_remove_orphans_counts_and_skips(tmp_path):
    hub = make_hub(tmp_path)
    extra = blob_path(hub, "dd" + "6" * 38)
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"z" * 5000)
    os.utime(extra, (OLD, OLD))
    (hub / "blobs" / "dd" / ".hidden").write_text("keep")
    assert hd.remove_orphans(hub) == (1, 5000, 0)
    assert not extra.exists()
    assert (hub / "blobs" / "dd" / ".hidden").exists()
    assert hd.remove_orphans(hub) == (0, 0, 0)
    for files in MODELS.values():
        for blob, data in files.values():
            assert blob_path(hub, blob).read_text() == data


def test_remove_orphans_skips_recent(tmp_path, capsys):
    hub = make_hub(tmp_path)
    ages = {"ee" + "7" * 38: 60, "ef" + "8" * 38: 3600,
            "f0" + "9" * 38: hd.MIN_AGE_SECONDS - 60,
            "f1" + "0" * 38: hd.MIN_AGE_SECONDS + 60}
    for blob, age in ages.items():
        path = blob_path(hub, blob)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"r" * 100)
        mtime = time.time() - age
        os.utime(path, (mtime, mtime))
    assert hd.remove_orphans(hub) == (1, 100, 3)
    for blob, age in ages.items():
        assert blob_path(hub, blob).exists() == (age < hd.MIN_AGE_SECONDS)
    out = capsys.readouterr().out
    assert "removed 1 orphaned blob files" in out
    assert ("skipped 3 orphaned blob files modified in the last 2 hours"
            in out)
    for files in MODELS.values():
        for blob, data in files.values():
            assert blob_path(hub, blob).read_text() == data


def test_remove_orphans_without_blobs(tmp_path):
    assert hd.remove_orphans(tmp_path) == (0, 0, 0)
