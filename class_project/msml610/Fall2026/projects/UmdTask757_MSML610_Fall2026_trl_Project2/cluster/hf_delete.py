import dataclasses
import os
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import constants, scan_cache_dir

MIN_AGE_SECONDS = 2 * 3600


def delete_models(hub, targets):
    """
    Delete every cached revision of the target repos.

    `HFCacheInfo.delete_revisions` matches bare commit hashes against all
    cached repos and stops at the first hit, so a hash shared by two repos
    (for example a duplicated Hub repo) can delete the wrong one. Each target
    repo is therefore deleted through a cache view that holds only that repo.

    :param hub: path of the Hugging Face hub cache
    :param targets: repo ids to delete, e.g. `{"org/a"}`
    """
    info = scan_cache_dir(hub)
    repos = sorted((repo for repo in info.repos if repo.repo_id in targets),
                   key=lambda repo: (repo.repo_id, repo.repo_type))
    if not repos:
        print("no cached revisions found for", sorted(targets), flush=True)
    for repo in repos:
        view = dataclasses.replace(info, repos=frozenset([repo]))
        hashes = [rev.commit_hash for rev in repo.revisions]
        strategy = view.delete_revisions(*hashes)
        print("freeing", strategy.expected_freed_size_str, "from",
              repo.repo_id, flush=True)
        strategy.execute()


def linked_paths(hub):
    out = set()
    for root, dirs, files in os.walk(hub):
        for name in dirs + files:
            path = os.path.join(root, name)
            if os.path.islink(path):
                out.add(os.path.realpath(path))
    return out


def remove_orphans(hub):
    blobs = Path(hub) / "blobs"
    if not blobs.is_dir():
        print("no blobs folder in", hub, flush=True)
        return 0, 0, 0
    linked = linked_paths(hub)
    now = time.time()
    count, size, skipped = 0, 0, 0
    for root, _, files in os.walk(blobs):
        for name in files:
            path = os.path.join(root, name)
            if name.startswith(".") or os.path.islink(path):
                continue
            if not os.path.isfile(path) or os.path.realpath(path) in linked:
                continue
            if now - os.path.getmtime(path) < MIN_AGE_SECONDS:
                skipped += 1
                continue
            size += os.path.getsize(path)
            os.remove(path)
            count += 1
    print(f"removed {count} orphaned blob files, {size / 1e9:.2f} GB",
          flush=True)
    print(f"skipped {skipped} orphaned blob files modified in the last "
          f"{MIN_AGE_SECONDS / 3600:g} hours", flush=True)
    return count, size, skipped


def remove_xet(home):
    xet = Path(home) / "xet"
    if xet.exists():
        shutil.rmtree(xet, ignore_errors=True)
        print("removed xet cache", flush=True)


def main(targets):
    hub = Path(constants.HF_HUB_CACHE)
    delete_models(hub, set(targets))
    remove_orphans(hub)
    remove_xet(constants.HF_HOME)


if __name__ == "__main__":
    main(sys.argv[1:])
