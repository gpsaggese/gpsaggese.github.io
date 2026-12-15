# Milestone 1: Checkpoint and Resume (chess)

**The code for this milestone is not in this folder.** It is at the project
root, one level up. This file is a pointer, so that the folder a reader looks
in first says where to go.

Milestone 1 was built in the project root because that is where the class
template puts a project's code. Milestones 2 to 4 each took a subdirectory
once there was more than one milestone. That layout is now load-bearing, so it
is kept rather than tidied:

- `../milestone2/vendor/pr917` and `../milestone3/vendor/pr917` are symlinks to
  the project root, and they are how those milestones resolve
  `import caaf_store`. `../milestone4/m4_runtime/offline.py` puts the project
  root on `sys.path` for the same reason
- `../milestone2/source_provenance.json` is this milestone's provenance record:
  50 files with their sha256, pinned to source commit
  `8799acfc484febd0c9156ccca0bfa00fb0724aeb` and to the evidence archive
  `d63ef2d94a695280cffa1896bbe201e0f2d3f79def9b90751801c6f09e3a7172`. It
  records those files at the paths below, and `../milestone2/PUBLICATION.md`
  cites it

## Description of Files

| File | Description |
| :--- | :---------- |
| [`../caaf_store.py`](../caaf_store.py) | The checkpoint store: content-addressed blobs, an SQLite manifest, append-only tapes |
| [`../caaf_chess.py`](../caaf_chess.py) | The chess task: King and Rook vs. King endgames, judged by the Syzygy tablebase |
| [`../caaf_agent.py`](../caaf_agent.py) | The recording agent and its four operations: `record_run`, `fork`, `run_to_end` and the store's `snapshots` |
| [`../caaf_utils.py`](../caaf_utils.py) | Experiment helpers: parallel forks, checkpoint lookups and statistics |
| [`../caaf_m1.py`](../caaf_m1.py) | The entry point, with one subcommand per stage: `tasks`, `pilot`, `replay`, `screen`, `aa`, `report` |
| [`../config/`](../config) | The two model configurations M1 ran, `chess_haiku.yaml` and `chess_haiku_think.yaml` |
| [`../data/`](../data) | The 20 seeded tasks and 4 reserves, and the script that fetches the Syzygy tablebases |
| [`../results/`](../results) | The M1 results: `m1/` for the first configuration, `m1_think/` for the one the later milestones build on |
| [`../test/test_caaf.py`](../test/test_caaf.py) | The M1 test suite, 11 tests |

## How to Run

Milestone 1 runs through the entry points in the
[project README](../README.md): `../fetch_artifacts.sh` for the tablebases and
the restored store, then `../docker_run.sh ./run_all_tests.sh` for every
milestone's tests, M1's 11 included. The write-up, the numbers and the
reproduction steps are in [`../docs/milestone1.md`](../docs/milestone1.md).
