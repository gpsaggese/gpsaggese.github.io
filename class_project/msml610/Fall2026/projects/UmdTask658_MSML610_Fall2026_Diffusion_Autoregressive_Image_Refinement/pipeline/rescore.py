"""Build a GenEval-readable copy of an image run with replacement metadata, without copying images.

GenEval reads each prompt's requirements from <run>/<prompt>/metadata.jsonl. To re-score
existing images under corrected metadata (e.g. from fix_pilot_metadata.py), this script makes
a NEW tree: fresh metadata.jsonl per prompt folder, and symlinks to the original sample images.
Folders are matched to new records by exact prompt text, which must be unique on both sides.
The source run is never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Existing run folder: <prompt>/metadata.jsonl + samples/*.png")
    p.add_argument("--metadata", type=Path, required=True, help="Corrected metadata JSONL (one record per prompt)")
    p.add_argument("--out", type=Path, required=True, help="New folder to create")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to reuse {a.out}; choose a new folder")

    records = {}
    for line in a.metadata.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record["prompt"] in records:
                raise SystemExit(f"Duplicate prompt in metadata: {record['prompt']!r}")
            records[record["prompt"]] = record

    folders = sorted(f for f in a.run.iterdir() if f.is_dir() and (f / "metadata.jsonl").exists())
    if not folders:
        raise SystemExit(f"No prompt folders with metadata.jsonl under {a.run}")
    used, plan = set(), []
    for folder in folders:
        old = json.loads((folder / "metadata.jsonl").read_text().splitlines()[0])
        prompt = old["prompt"]
        if prompt not in records:
            raise SystemExit(f"No corrected record for {folder.name}: {prompt!r}")
        if prompt in used:
            raise SystemExit(f"Two folders share prompt {prompt!r}")
        used.add(prompt)
        samples = sorted((folder / "samples").glob("*.png"))
        if not samples:
            raise SystemExit(f"No samples in {folder}")
        plan.append((folder, records[prompt], samples))
    missing = set(records) - used
    if missing:
        raise SystemExit(f"{len(missing)} corrected prompts have no image folder, e.g. {sorted(missing)[:3]}")

    changed = 0
    for folder, record, samples in plan:
        target = a.out / folder.name / "samples"
        target.mkdir(parents=True)
        (a.out / folder.name / "metadata.jsonl").write_text(json.dumps(record) + "\n")
        for sample in samples:
            (target / sample.name).symlink_to(sample.resolve())
        old = json.loads((folder / "metadata.jsonl").read_text().splitlines()[0])
        changed += old != record
    (a.out / "rescore_provenance.json").write_text(json.dumps(dict(
        source_run=str(a.run.resolve()), metadata=str(a.metadata.resolve()),
        metadata_sha256=hashlib.sha256(a.metadata.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        prompts=len(plan), images=sum(len(s) for _, _, s in plan), metadata_changed=changed), indent=2) + "\n")
    print(f"{len(plan)} prompts, {sum(len(s) for _, _, s in plan)} images linked, "
          f"{changed} metadata records changed -> {a.out}")


if __name__ == "__main__":
    main()