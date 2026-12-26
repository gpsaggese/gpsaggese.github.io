# Rebuild of the 3 Frozen Task Bundles

- On 2026-12-11, the committed sources of `d89d623` rebuilt the 3 task bundles in
  a fresh temporary dir, in the pinned benchmark image, with no network; no model
  call, Harbor trial, or grading ran
- Details of that run: `results.json`

## Requirements

- A clone of this repo that has commit `d89d623`
  - Today only the local clone of the project has it: see the dependencies below
- Docker, with the image `fin_ts_agents_bench:0.1.0`
  - The verified rebuild used the image with ID
    `sha256:483ca8c11d8122e90f88d813b52af0909ac573e19efeb6cb44fac6e6a1eb9456`
- `python3` on the host, only for the hash check of the last step

## Commands

- Run them in one shell, starting from the root of the clone:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents
  # Check that the benchmark image exists and print its ID.
  > docker image inspect --format '{{.Id}}' fin_ts_agents_bench:0.1.0
  # Create fresh, empty temporary dirs outside the repo.
  > TMP=$(mktemp -d)
  > mkdir "$TMP/src" "$TMP/out"
  # Export the committed project dir at d89d623: it has no tasks/ and no jobs/.
  > git archive --format=tar d89d623 | tar -x -C "$TMP/src"
  # Build the tasks in the image, with no network and read-only sources.
  > docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$TMP/src":/src:ro -v "$TMP/out":/out -w /src fin_ts_agents_bench:0.1.0 \
      python harbor/fin_ts_agents_build_tasks.py --output_dir /out
  # Print tree_sha256 and the task hash of each task, by the method of the
  # frozen protocol.
  > python3 -c 'import hashlib, json, sys; t = json.load(open(sys.argv[1])); print("tree_sha256", t["tree_sha256"]); [print(n, hashlib.sha256(json.dumps({p: h for p, h in t["files"].items() if p.startswith(n + "/")}, sort_keys=True).encode()).hexdigest()) for n in t["tasks"]]' "$TMP/out/tree_hash.json"
  ```
- The build warns that it cannot read the image ID: the image has no `docker` CLI,
  so `base_image.id` of the generated `tree_hash.json` is null; the ID is not part
  of the task hashes or of `tree_sha256`
- Expected `tree_sha256`:
  `f1b469ec32025aa724a66923a4cca4e5571098a19ca9e3af740ada0acf006d19`

## Results of the Verified Rebuild

| Task | Expected (frozen protocol) | Generated | Match |
| :-- | :-- | :-- | :-- |
| `fts-01a` | `dd6ba16d57bb974b471e2e3ef9643ecfd438801e36912b5b6124558ec80ae32d` | `dd6ba16d57bb974b471e2e3ef9643ecfd438801e36912b5b6124558ec80ae32d` | Yes |
| `fts-01b` | `46c384eb20105b8c8751fa8a32ff1c1d68f71b855b7353a119a653995d07ff20` | `46c384eb20105b8c8751fa8a32ff1c1d68f71b855b7353a119a653995d07ff20` | Yes |
| `fts-02a` | `173a9fdadc4118035de7be1b01f1b0ea99a0aab03fb7449cb9dcb283392e1eb7` | `173a9fdadc4118035de7be1b01f1b0ea99a0aab03fb7449cb9dcb283392e1eb7` | Yes |

- `tree_sha256` matches too, and every file has the hash of the frozen
  `tasks/tree_hash.json`

## Verified and Not Verified

- Verified: the task rebuild above, on the project's Mac, with its local image
  `fin_ts_agents_bench:0.1.0`
  - The commands above were also run as written on 2026-12-11, from the root of
    the local clone, and printed the same `tree_sha256` and task hashes
- Not verified: building the image on a clean machine
  - `bash bench/build.sh` builds it from `bench/Dockerfile` (`python:3.12-slim`
    pinned by digest) and `bench/requirements.txt` (`pip --require-hashes`); it
    needs those downloads, and the new image may get another ID
- Dependencies that exist only on the project's Mac:
  - The inputs of the builder are only in local commits: `origin` (`22e055b`) has
    none of them, since `D35` holds the grading material back
  - The image `fin_ts_agents_bench:0.1.0` is only in the local Docker
